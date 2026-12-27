#pragma once

#include "CartesianSolid.hpp"
#include "CartesianSpaceBatch.hpp"
#include "Geom/IO/ArchiveProtocol.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    struct SolidFaceZoneRecord
    {
        uint8_t boxSide = 0, subface = 0;
        int32_t zone = 0;
    };

    /// Detached static geometry snapshot. Capture completes classification,
    /// topology/halo and balance validation on the controller. No callbacks or
    /// live mesh queries survive into archive writes. Owned keys may share the
    /// immutable tree allocation; records and resolved physical face zones are
    /// captured values. Runtime schemas serialize members, never raw POD bytes.
    template <int dim>
    class CartesianSolidSnapshot
    {
        friend class CartesianSolidSnapshotBatch;
        struct Data
        {
            std::shared_ptr<Runtime::CommunicationContext> context;
            CartesianRoot<dim> root;
            unsigned height = 0, periodicMask = 0;
            std::array<int32_t, 2 * dim> zones{};
            uint64_t generation = 0;
            std::string treeMetadata;
            Runtime::Array<uint32_t> keys;
            Runtime::Array<SolidCellRecord> records;
            Runtime::Array<SolidFaceZoneRecord> faceZones;
            Runtime::Array<uint8_t> holes;
            void ValidateRows() const;
            void ValidateTarget(const CartesianCellSpace<dim> &space) const;
            void ValidateIO(const std::shared_ptr<Runtime::CommunicationContext> &io) const;
        };
        static std::shared_ptr<const Data> CaptureRows(const CartesianCellSpace<dim> &,
                                                       const CartesianSolidMask<dim> &, DyadicTree::BalanceMode);
        std::shared_ptr<const Data> _data;
        explicit CartesianSolidSnapshot(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        CartesianSolidSnapshot() = default;
        static CartesianSolidSnapshot Capture(const CartesianCellSpace<dim> &space,
                                              const CartesianSolidMask<dim> &mask,
                                              DyadicTree::BalanceMode balance = DyadicTree::BalanceMode::Face);
        /// Local checkpoint preparation on the immutable published mesh.
        /// Its face balance includes periodic pairs. The caller must agree
        /// the returned inventory across members before releasing the image
        /// to a writer. Stronger balance claims require collective Capture.
        static CartesianSolidSnapshot CaptureFaceLocal(const CartesianCellSpace<dim> &space,
                                                       const CartesianSolidMask<dim> &mask, std::string &inventory);
        /// Rebuilds ordinary record/activity halos and active-face projection.
        /// The caller aligns all owned snapshot rows to the target exact keys.
        /// Pure ownership/order changes are permitted; no AMR projection is
        /// inferred. SFC/generation are construction metadata, not geometry.
        CartesianSolidMask<dim> Replay(const CartesianCellSpace<dim> &space) const;
        /// Pure ownership/order transfer using an already prepared route.
        /// Exact target keys reject missing, duplicated or AMR-projected rows.
        CartesianSolidSnapshot Routed(const Runtime::RowTransferPlan &route,
                                      const CartesianCellSpace<dim> &target) const;
        void WriteArchive(std::shared_ptr<Runtime::CommunicationContext> io,
                          Serializer::SerializerBaseSSP serializer, const std::string &name) const;
        /// Emits the unchanged native tree archive v2 layout from captured
        /// rows. This is safe on a congruent dedicated I/O context; unlike the
        /// live tree writer it does no balance discovery or mesh communication.
        void WriteTreeArchive(std::shared_ptr<Runtime::CommunicationContext> io,
                              Serializer::SerializerBaseSSP serializer, const std::string &name) const;
        static CartesianSolidSnapshot ReadArchive(std::shared_ptr<Runtime::CommunicationContext> context,
                                                  Serializer::SerializerBaseSSP serializer, const std::string &name,
                                                  Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown);
        /// Read the standard pair of Cartesian tree and solid archive groups.
        static std::pair<CartesianCellSpace<dim>, CartesianSolidMask<dim>> ReadMesh(
            const std::shared_ptr<Runtime::CommunicationContext> &context, const Serializer::SerializerBaseSSP &serializer,
            Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_EvenSplit,
            DyadicTree::BalanceMode *balance = nullptr);
        index NumOwned() const;
        uint64_t Generation() const;
        const Runtime::Array<uint32_t> &Keys() const;
        const Runtime::Array<SolidCellRecord> &Records() const;
        const Runtime::Array<SolidFaceZoneRecord> &FaceZones() const;
    };
    extern template class CartesianSolidSnapshot<2>;
    extern template class CartesianSolidSnapshot<3>;

    /// One placement-wide round for independent, face-balanced Cartesian
    /// recuts. Slots have the same order on every control rank. A nonmember
    /// supplies nullopt, even if it owns a different mesh in the same round.
    class CartesianSolidSnapshotBatch
    {
        template <int>
        friend class CartesianSolidSnapshot;
        struct Batch;

    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &source;
            const CartesianSolidMask<dim> &mask;
            const Runtime::RowTransferPlan &route;
            const CartesianCellSpace<dim> &target;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        using Snapshot = std::optional<std::variant<CartesianSolidSnapshot<2>, CartesianSolidSnapshot<3>>>;
        using Mask = std::optional<std::variant<CartesianSolidMask<2>, CartesianSolidMask<3>>>;

        template <int dim>
        struct Source
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &space;
            const CartesianSolidMask<dim> &mask;
            DyadicTree::BalanceMode balance;
        };
        using SourceSlot = std::optional<std::variant<Source<2>, Source<3>>>;

        /// Prepare independent partition images before opening files. Face
        /// balance follows from the publication. Check stronger claims in
        /// one contact scan across all requesting memberships.
        static std::vector<Snapshot> Capture(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                             const std::vector<SourceSlot> &sources);

        /// Archive images already have the destination row order. Borrow
        /// both tables through one collective exact-key and record halo pass.
        static std::vector<Mask> ReplayTargets(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                               const std::vector<CartesianSpaceBatch::Result> &spaces,
                                               const std::vector<Snapshot> &images);

        /// Capture the admitted source and transfer all records by exact leaf key.
        /// Reuse the admitted control context when available.
        static std::vector<Snapshot> Routed(const MPIInfo &control, const std::vector<Slot> &slots,
                                            std::shared_ptr<Runtime::CommunicationContext> context = {});
        /// Publish on the same destinations. Only the routed images and target
        /// spaces are read. One typed record halo also supplies ghost activity.
        static std::vector<Mask> Replay(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                        const std::vector<Slot> &slots, const std::vector<Snapshot> &routed);
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Cartesian::SolidFaceZoneRecord>
    {
        static ElementSchema Get()
        {
            using T = Geom::Cartesian::SolidFaceZoneRecord;
            return ElementSchema::Record("Geom.Cartesian.SolidFaceZoneRecord.v1", sizeof(T),
                                         {{"boxSide", offsetof(T, boxSide), ElementScalar::U8},
                                          {"subface", offsetof(T, subface), ElementScalar::U8},
                                          {"zone", offsetof(T, zone), ElementScalar::I32}},
                                         "DNDS::Geom::Cartesian::SolidFaceZoneRecord", alignof(T));
        }
    };
}
