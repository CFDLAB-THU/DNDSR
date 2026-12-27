#pragma once

#include "CartesianSolid.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    struct WallBodyZones
    {
        index body = -1;
        int32_t defaultZone = 0;
        /// Stable imported BC label (or section label if absent) to solver BC
        /// zone. An unmapped selected patch uses defaultZone explicitly.
        std::vector<std::pair<index, int32_t>> patches;
    };
    struct CartesianWallSettings
    {
        size_t maximumFacetsPerRound = 256;
        uint64_t generation = 1;
    };
    struct CartesianWallContact
    {
        index body = -1;
        /// Exact represented facet/closed box contact, including tangency.
        uint8_t nominal = 0;
        /// Largest source discrepancy among facets contacting the explicitly
        /// expanded box. Zero for nominal Line2/Tri3 input.
        real padding = 0;
    };
    struct CartesianWallCounters
    {
        uint64_t routedFacets = 0, servedFacets = 0, facetRounds = 0;
        uint64_t peakPendingFacets = 0, peakReceivedFacets = 0;
        /// Gathered request-directory bytes including the local rank entry.
        uint64_t rankRequestMetadataBytes = 0;
        uint64_t exactContactTests = 0, bodyLeafScans = 0, localComponents = 0;
        uint64_t contactIncidences = 0, insideIncidences = 0, preparedFaces = 0;
        uint64_t multiBodyContactCells = 0, overlappingInsideCells = 0;
        DyadicTree::TreePredicateQueryCounters tree;
        Setup::ExchangeCounters credits, facets;
        BoundaryQueryCounters parity, nearest;
    };

    struct CartesianWallBodySummary
    {
        index body = -1;
        uint64_t insideLeaves = 0, contactLeaves = 0;
        /// Diagnostic, not proof of a thin body: a merely tangent/root-exterior
        /// body can also have no certified interior leaf in this tree.
        bool HasUnresolvedInterior() const { return !insideLeaves && contactLeaves; }
    };

    /// Finite prepared-query adapter, not a mask/adaptation controller. It
    /// supplies the existing CartesianSolidMask callbacks for owned leaf boxes,
    /// declared fluid probes and contact-leaf integration faces. Unknown query
    /// support rejects; callbacks issue no MPI or geometry searches.
    ///
    /// Cell relations support overlapping bodies. Patch labels mean nearest
    /// SELECTED BODY SURFACE only: union-exposed classification is not certified
    /// for overlapping/touching bodies, and no separated-body assumption is
    /// silently imposed. A consumer requiring exposed-union patches needs a
    /// stronger profile or subsequent filtering. Representation errors remain
    /// explicit; contact/error-band cells stay active under the existing mask.
    template <int dim>
    class PreparedCartesianWall
    {
        friend class CartesianWallBatch;
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedCartesianWall(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static PreparedCartesianWall Prepare(CartesianCellSpace<dim> space, PreparedBoundaryQueries boundary,
                                             std::vector<WallBodyZones> zones, std::vector<tPoint> fluidProbes = {},
                                             CartesianWallSettings settings = {});
        /// Classifiers refer to represented closed bodies. The discrepancy
        /// band is conservative additional uncertainty, not an undeclared proof
        /// that source and represented surfaces have identical topology.
        std::vector<SolidBodyCertificate> Certificates() const;
        void ValidateFor(const CartesianCellSpace<dim> &space, const BoundaryGeometry &source) const;
        const CartesianWallCounters &Counters() const;
        const std::vector<CartesianWallBodySummary> &BodySummaries() const;
        /// Diagnostic query rows: owned leaf order first, followed by declared
        /// fluid probes in input order. Storage is frozen by this owner.
        const Runtime::Array<index> &InsideBodies() const;
        const Runtime::Array<CartesianWallContact> &Contacts() const;
        /// Current face-label contract is deliberately partial with respect to
        /// physical union walls, even when the imported body count is one.
        static constexpr bool CertifiesExposedUnionPatches() { return false; }
    };
    /// All independent trees share contact, point and summary rounds.
    /// Results use the original slot order, including gaps for nonmembers.
    class CartesianWallBatch
    {
        template <int dim>
        struct Work;
        struct Member;

    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &space;
            const PreparedBoundaryQueries &boundary;
            std::vector<WallBodyZones> zones;
            std::vector<tPoint> probes;
            CartesianWallSettings settings;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        using Result = std::optional<std::variant<PreparedCartesianWall<2>, PreparedCartesianWall<3>>>;
        static std::vector<Result> Build(const std::shared_ptr<Runtime::CommunicationContext> &control, std::vector<Slot> slots);
    };
    extern template class PreparedCartesianWall<2>;
    extern template class PreparedCartesianWall<3>;
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Cartesian::CartesianWallContact>
    {
        static ElementSchema Get()
        {
            using Record = Geom::Cartesian::CartesianWallContact;
            return ElementSchema::Record("Geom.Cartesian.WallContact.v1", sizeof(Record),
                                         {{"body", offsetof(Record, body), ElementScalar::I64},
                                          {"nominal", offsetof(Record, nominal), ElementScalar::U8},
                                          {"padding", offsetof(Record, padding), ElementScalar::F64}},
                                         "DNDS::Geom::Cartesian::CartesianWallContact", alignof(Record));
        }
    };
}
