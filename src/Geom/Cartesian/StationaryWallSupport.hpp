#pragma once

#include "ImmersedSurface.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    struct WallFootprint;
    struct WallOverlap;

    struct StationaryWallCounters
    {
        uint64_t ownedFacets = 0, retainedFacets = 0, bandCenters = 0;
        uint64_t rounds = 0, peakReceived = 0, sentBytes = 0;
    };

    struct StationaryWallRefinement
    {
        std::vector<uint8_t> owned;
        index failedFaces = 0;
        index atMaximumLevel = 0;
        std::string firstFailure;
    };

    /// Immutable support on the final stationary tree. Local geometry covers
    /// owner boxes plus seven cell sides, including 2h projection and 4h donors.
    /// Setup retains the whole-box certificates through face validation.
    class StationaryWallSupport
    {
        friend class StationarySupportBatch;
        struct Data;
        struct SetupData;
        std::shared_ptr<const Data> _data;
        std::shared_ptr<const SetupData> _setup;
        std::shared_ptr<const std::vector<SolidCellKind>> _certificateKinds;
        StationaryWallSupport(std::shared_ptr<const Data> data, std::shared_ptr<const SetupData> setup,
                              std::shared_ptr<const std::vector<SolidCellKind>> certificateKinds)
            : _data(std::move(data)), _setup(std::move(setup)), _certificateKinds(std::move(certificateKinds)) {}

        template <int dim, class OnFailure>
        DNDS_LOCAL_OPERATOR void CheckFaces(const CartesianCellSpace<dim> &space, const CartesianSolidMask<dim> &numerical,
                                            int fluxOrder, int reconstructionOrder, bool requireInteriorFaceVisibility, OnFailure onFailure) const;

    public:
        enum class Purpose
        {
            Solver,
            FaceRefinement
        };

        template <int dim>
        static StationaryWallSupport Prepare(const CartesianCellSpace<dim> &space,
                                             CartesianSolidMask<dim> certified,
                                             const PreparedBoundaryQueries &boundary,
                                             index body, int zone, size_t budget);
        template <int dim>
        static StationaryWallSupport Prepare(const CartesianCellSpace<dim> &space,
                                             CartesianSolidMask<dim> certified,
                                             const PreparedBoundaryQueries &boundary,
                                             index body, int zone, size_t budget, Purpose purpose);
        const StationaryWallCounters &Counters() const;
        const std::vector<SolidCellRecord> &Centers() const;
        /// Whether the original whole-box certificate requires local side tests.
        bool IsAmbiguousLeaf(index ownedLeaf) const;
        SolidCellKind CertificateKind(index ownedLeaf) const;
        /// Release setup-only certificates and classified centers after the
        /// final mask is published. Wall-distance sampling still needs the
        /// one-byte certificate kind per owned leaf when requested.
        void ReleaseSetup(bool retainCertificateKinds = false) noexcept
        {
            _setup.reset();
            if (!retainCertificateKinds)
                _certificateKinds.reset();
        }
        template <int dim>
        void ValidateFaces(const CartesianCellSpace<dim> &space, const CartesianSolidMask<dim> &numerical,
                           int fluxOrder = 1, int reconstructionOrder = 1, bool requireInteriorFaceVisibility = false) const;
        /// Apply the same interior-face checks as ValidateFaces. Each rank
        /// marks its own incident leaves, including its side of shared faces.
        /// Counts include a cross-rank face once per incident rank.
        template <int dim>
        StationaryWallRefinement MarkFacesForRefinement(const CartesianCellSpace<dim> &space,
                                                        const CartesianSolidMask<dim> &numerical,
                                                        unsigned maximumLevel, int fluxOrder = 1,
                                                        int reconstructionOrder = 1,
                                                        bool requireInteriorFaceVisibility = false) const;
        /// Local variant for a control-communicator coordinated setup phase.
        template <int dim>
        DNDS_LOCAL_OPERATOR StationaryWallRefinement MarkFacesForRefinementLocal(const CartesianCellSpace<dim> &space,
                                                                                 const CartesianSolidMask<dim> &numerical,
                                                                                 unsigned maximumLevel, int fluxOrder = 1,
                                                                                 int reconstructionOrder = 1,
                                                                                 bool requireInteriorFaceVisibility = false) const;
        /// Certify a child of an owned wall-band leaf before ownership changes.
        /// The axis-aligned child box and exact child center are in the old
        /// support's physical frame. parentSide is the old band's cell width.
        RegionBoxRelation CertifyRefinedBox(const ElementsGeometry::QueryBox &box,
                                            const ElementsGeometry::GeometryPoint &center, real parentSide) const;
        /// Only call for sites on an owned leaf, with range at most 2h.
        WallIntercept Project(const tPoint &point, real range, const tPoint &owner) const;
        /// Classify an ambiguous site on an owned leaf, using retained local
        /// closest-feature pseudonormals. The caller must ensure range <= 2h
        /// for that leaf and that a wall is within range; incomplete support,
        /// tied inconsistent signs and numerically uncertain signs throw.
        /// Exact wall contact is solid. No MPI is performed.
        bool IsFluid(const tPoint &point, real range) const;
        /// Check only retained facets. The caller must route the entire
        /// segment to every intersected tree rank and combine their answers.
        /// Exclude the emitting simplex to allow a rounded centroid origin.
        bool ClearLocalSegment(const tPoint &start, const tPoint &end, index emittingPrimitive) const;
        /// Append projected areas from retained physical simplices, including
        /// ghosts. The footprint belongs to an owned face. Use the projection
        /// of that face as sheet reference. No communication or ownership change.
        void Overlaps(const WallFootprint &part, const WallIntercept &reference,
                      const tPoint &owner, real h, std::vector<WallOverlap> &out) const;
        /// One sample on the rank owning the containing leaf per primitive.
        std::vector<WallIntercept> Quadrature() const;
        std::vector<PhysicalWallCell> OutputCells() const;
    };
    /// Collect only support needed by unresolved wall boxes. Every slot
    /// participates in the same envelope, facet and quadrature rounds.
    /// The solver uses the same local geometry with its wider leaf support.
    class StationarySupportBatch
    {
        friend class StationaryWallSupport;
        struct Lane;

    public:
        template <int dim>
        struct Input
        {
            const CartesianCellSpace<dim> &space;
            const CartesianSolidMask<dim> &certified;
            const PreparedBoundaryQueries &boundary;
            index body;
            int zone;
            size_t budget;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static std::vector<std::optional<StationaryWallSupport>> Build(
            const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots);
    };
}
