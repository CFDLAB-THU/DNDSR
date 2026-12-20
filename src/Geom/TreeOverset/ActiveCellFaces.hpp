#pragma once

#include "Geom/Access/EntityField.hpp"
#include "Geom/Access/MeshView.hpp"
#include "ActiveCellFacesView.hpp"
#include <functional>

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
    /// ordinary owned-to-ghost mask exchange. Construction is collective on
    /// the DOMAIN context; a coupling coordinator must separately arrange absent
    /// domains and error propagation. No global entity list is constructed.
    class ActiveCellFaces
    {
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
