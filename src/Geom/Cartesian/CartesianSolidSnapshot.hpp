#pragma once

#include "CartesianSolid.hpp"
#include "Geom/IO/ArchiveProtocol.hpp"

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
        std::shared_ptr<const Data> _data;
        explicit CartesianSolidSnapshot(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        CartesianSolidSnapshot() = default;
        static CartesianSolidSnapshot Capture(const CartesianCellSpace<dim> &space,
                                              const CartesianSolidMask<dim> &mask,
                                              DyadicTree::BalanceMode balance = DyadicTree::BalanceMode::Face);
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
        index NumOwned() const;
        uint64_t Generation() const;
        const Runtime::Array<uint32_t> &Keys() const;
        const Runtime::Array<SolidCellRecord> &Records() const;
        const Runtime::Array<SolidFaceZoneRecord> &FaceZones() const;
    };
    extern template class CartesianSolidSnapshot<2>;
    extern template class CartesianSolidSnapshot<3>;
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
