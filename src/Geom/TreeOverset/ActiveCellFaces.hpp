#pragma once

#include "Geom/Access/EntityField.hpp"
#include "Geom/Access/MeshView.hpp"
#include "ActiveCellFacesView.hpp"
#include <functional>

namespace DNDS::Geom::Cartesian
{
    class CartesianCellNumbering;
    class CartesianSolidSnapshotBatch;
    template <int dim>
    class CartesianSolidMask;
}

namespace DNDS::Geom::TreeOverset
{
    /// Shared topology projection policy for an inactive interior neighbor.
    /// The callback reads preprepared local/ghost metadata only, never MPI.
    /// Overset remains the default for existing assembly callers.
    struct InactiveBoundaryPolicy
    {
        enum class Kind : uint8_t
        {
            Overset,
            PhysicalSolid,
            Classified
        };
        Kind kind = Kind::Overset;
        uint64_t identity = 0;
        /// Classified returns zero for a fluid donor and a positive wall zone otherwise.
        std::function<int32_t(index activeCell, index face, index inactiveCell)> physicalZone;
        int32_t oversetZone = 0;
    };

    /// Immutable topology/mask projection, with a native EntitySpace and one
    /// owned-to-ghost mask exchange. PrepareBatch uses a joint coupling
    /// route. Prepare is the standalone, one-slot adapter. Face classification
    /// itself requires only local incidence and completed ghost flags.
    class ActiveCellFaces
    {
        // These builders have authoritative ghost flags, from the shared
        // activity round, the replayed records, or an all-fluid tree.
        template <int dim>
        friend class ActiveAssembly;
        template <int dim>
        friend class Cartesian::CartesianSolidMask;
        friend class Cartesian::CartesianSolidSnapshotBatch;
        struct State;
        std::shared_ptr<const State> _state;
        explicit ActiveCellFaces(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        class Read
        {
            friend class ActiveCellFaces;
            std::shared_ptr<const State> _state;
            std::unique_ptr<EntitySpace::NumberingRead> _numbering;
            Runtime::Array<uint8_t>::ReadLease _active;
            Runtime::Array<index>::ReadLease _owned;
            Runtime::Array<ActiveFaceIncidence>::ReadLease _faces;
            Runtime::Array<ActiveFaceReceiver>::ReadLease _receivers;
            Runtime::ExecutionContext _context;
            Runtime::Completion _completion;
            bool _completed = false;
            explicit Read(std::shared_ptr<const State> state, Runtime::ExecutionContext context);

        public:
            Read(const Read &) = delete;
            Read(Read &&) noexcept = default;
            ~Read();
            ActiveCellFacesView View() const;
            ActiveCellFacesView HostView() const;
            void Complete(Runtime::Completion completion);
            void Wait();
        };

        struct Input
        {
            MPI_Comm domain;
            EntitySpace cells;
            CellFaceIncidenceView incidence;
            std::vector<uint8_t> ownedActive;
            std::shared_ptr<const void> sourceGeometry, masks;
            std::function<void()> validateSource;
        };
        /// Keep incidence leases alive until return. Supply nullopt on
        /// nonmembers. All ranks agree the domain list and far-zone sets.
        static std::vector<std::optional<ActiveCellFaces>> PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &context,
            std::vector<std::optional<Input>> inputs, std::vector<std::vector<int32_t>> farZones,
            InactiveBoundaryPolicy inactiveBoundary = {});

    private:
        static ActiveCellFaces Classify(Input &, const std::vector<int32_t> &,
                                        const std::vector<uint8_t> &, const InactiveBoundaryPolicy &);

    public:
        /// incidence is borrowed only during this call. sourceGeometry and
        /// masks identify retained immutable publications. validateSource must
        /// be local and read-only. farZones names explicit absent-parent faces;
        /// a physical boundary with no configured BC remains physical here and
        /// must be rejected by a numerical BC consumer until it is configured.
        static ActiveCellFaces Prepare(
            std::shared_ptr<Runtime::CommunicationContext> context, EntitySpace cells,
            CellFaceIncidenceView incidence, std::vector<uint8_t> ownedActive,
            std::vector<int32_t> farZones, std::shared_ptr<const void> sourceGeometry,
            std::shared_ptr<const void> masks, std::function<void()> validateSource,
            InactiveBoundaryPolicy inactiveBoundary = {});

        void Validate() const;
        /// Locally reindex a prepared projection into a retained compact order.
        ActiveCellFaces Project(const Cartesian::CartesianCellNumbering &numbering) const;
        void ValidateFor(const EntitySpace &cells, const std::shared_ptr<const void> &geometry,
                         const std::shared_ptr<const void> &masks) const;
        const EntitySpace &Cells() const;
        index NumActiveOwned() const;
        index NumReceivers() const;
        Runtime::Device GetDevice() const;
        ActiveCellFaces Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
        Read AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const;
        std::shared_ptr<const void> Publication() const;
    };
}
