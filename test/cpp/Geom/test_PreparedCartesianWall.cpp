#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "BoundaryWallFixture.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"
#include "Geom/Cartesian/StationaryWallSupport.hpp"
#include <boost/multiprecision/cpp_int.hpp>
#include <sstream>

namespace G = DNDS::Geom;
namespace C = G::Cartesian;
namespace D = G::DyadicTree;
namespace R = DNDS::Runtime;
namespace Q = G::ElementsGeometry;
namespace W = BoundaryWallTest;
using I = DNDS::index;
using Rational = boost::multiprecision::cpp_rational;
static DNDS::MPIInfo mpi;

namespace
{
    template <int dim>
    C::CartesianCellSpace<dim> Space(D::SfcOrdering ordering, unsigned level,
                                     C::CartesianRoot<dim> root = {}, unsigned height = 6)
    {
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, height, level, ordering);
        std::array<int32_t, 2 * dim> zones;
        zones.fill(1);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(std::move(tree), root, nullptr, zones));
    }
    template <int dim>
    G::RegionBoxRelation BoxRelation(const W::Box &body, const Q::QueryBox &query)
    {
        bool inside = true;
        for (int axis = 0; axis < dim; ++axis)
        {
            if (query.upper[axis] < body.lower[axis] || query.lower[axis] > body.upper[axis])
                return G::RegionBoxRelation::Outside;
            inside &= query.lower[axis] > body.lower[axis] && query.upper[axis] < body.upper[axis];
        }
        return inside ? G::RegionBoxRelation::Inside : G::RegionBoxRelation::Uncertain;
    }
    template <int dim>
    G::RegionBoxRelation Oracle(I body, const std::vector<W::Box> &geometry, const Q::QueryBox &query)
    {
        bool odd = false;
        for (const auto &box : geometry)
            if (box.body == body)
            {
                const auto relation = BoxRelation<dim>(box, query);
                if (relation == G::RegionBoxRelation::Uncertain)
                    return relation;
                odd ^= relation == G::RegionBoxRelation::Inside;
            }
        return odd ? G::RegionBoxRelation::Inside : G::RegionBoxRelation::Outside;
    }
    std::vector<C::WallBodyZones> Zones(const G::BoundaryGeometry &source, bool patches = false)
    {
        std::vector<C::WallBodyZones> result;
        for (const auto &body : source.Bodies())
        {
            C::WallBodyZones value{body.id, int32_t(body.id + 1), {}};
            if (patches)
                for (const auto &label : source.Labels())
                    if (label.kind == G::BoundaryLabelKind::BoundaryCondition)
                        value.patches.emplace_back(label.id, int32_t(100 + label.id));
            result.push_back(std::move(value));
        }
        return result;
    }
    template <int dim>
    void CheckMask(const C::CartesianCellSpace<dim> &space, const C::PreparedCartesianWall<dim> &prepared,
                   const std::vector<W::Box> &geometry)
    {
        const auto certificates = prepared.Certificates();
        const auto mask = C::CartesianSolidMask<dim>::Prepare(space, certificates);
        const C::RootQueryGeometry<dim> query(space.Mesh().Root(), space.Mesh().Topology().Topology().Height());
        const auto read = mask.ReadRecords();
        for (I row = 0; row < space.Cells().NumOwned(); ++row)
        {
            const auto box = query.CellBounds(space.Mesh().Topology().OwnedNode(row));
            C::SolidCellKind expected = C::SolidCellKind::Fluid;
            I expectedBody = DNDS::UnInitIndex;
            for (const auto &body : certificates)
            {
                const auto relation = Oracle<dim>(body.id, geometry, box);
                CHECK(body.classify(box) == relation);
                if (relation == G::RegionBoxRelation::Inside)
                {
                    expected = C::SolidCellKind::Hole;
                    expectedBody = body.id;
                    break;
                }
                if (relation == G::RegionBoxRelation::Uncertain && expected == C::SolidCellKind::Fluid)
                {
                    expected = C::SolidCellKind::ForcingBand;
                    expectedBody = body.id;
                }
            }
            CHECK(read.View()(row, 0).kind == expected);
            CHECK(read.View()(row, 0).body == expectedBody);
        }
        CHECK(mask.Faces().NumReceivers() == 0);
        CHECK_FALSE(C::PreparedCartesianWall<dim>::CertifiesExposedUnionPatches());
    }
    template <int dim>
    void Ordinary(D::SfcOrdering ordering, bool rotate)
    {
        G::tPoint lo = G::tPoint::Zero(), hi = G::tPoint::Zero();
        for (int axis = 0; axis < dim; ++axis)
        {
            lo[axis] = .125;
            hi[axis] = .875;
        }
        const std::vector<W::Box> boxes{{lo, hi, 23, rotate}};
        W::Fixture fixture(mpi, dim, boxes);
        C::CartesianRoot<dim> root;
        if (rotate)
        {
            root.axes[0][0] = .6;
            root.axes[0][1] = -.8;
            root.axes[1][0] = .8;
            root.axes[1][1] = .6;
            root.origin[0] = .6;
            root.origin[1] = -.2;
        }
        const auto space = Space<dim>(ordering, 2, root);
        const auto source = fixture.Read(rotate ? G::BoundaryDistribution::ReaderOwned : G::BoundaryDistribution::Even);
        G::BoundaryQuerySettings querySettings;
        querySettings.maximumRequestsPerRound = 16;
        const auto queries = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext(), querySettings);
        C::CartesianWallSettings settings;
        settings.maximumFacetsPerRound = 1;
        const auto prepared = C::PreparedCartesianWall<dim>::Prepare(space, queries, Zones(source, true), {}, settings);
        CHECK_NOTHROW(prepared.ValidateFor(space, source));
        CheckMask(space, prepared, boxes);
        const auto &counts = prepared.Counters();
        CHECK(counts.peakPendingFacets <= 1);
        CHECK(counts.peakReceivedFacets <= 1);
        CHECK(counts.nearest.peakReceivedRequests <= 16);
        CHECK(counts.nearest.peakServedWinnerRows <= 16);
        CHECK(counts.bodyLeafScans == uint64_t(space.Cells().NumOwned()));
        if (!rotate)
        {
            // Independent axis-box patch oracle at exact staircase face
            // centers, including label-ID tie ordering. No nearest primitive
            // implementation supplies these expected zones.
            const auto mask = C::CartesianSolidMask<dim>::Prepare(space, prepared.Certificates());
            const auto faces = mask.Faces().AcquireRead();
            const auto view = space.Mesh().AcquireRead();
            const C::RootQueryGeometry<dim> query(root, 6);
            for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
                for (const auto &face : faces.HostView().CellFaces(cell))
                    if (face.kind == G::TreeOverset::ActiveFaceKind::PhysicalSolid)
                    {
                        const auto point = query.ExactFacePoint(view.HostView().IntegrationFaceKey(face.face), G::tPoint::Zero());
                        std::istringstream encoded(point.CanonicalEncoding());
                        std::array<Rational, 3> coordinates;
                        for (auto &coordinate : coordinates)
                        {
                            std::string token;
                            std::getline(encoded, token);
                            coordinate = Rational(token);
                        }
                        std::optional<std::pair<Rational, I>> best;
                        for (const auto &label : source.Labels())
                            if (label.kind == G::BoundaryLabelKind::BoundaryCondition)
                            {
                                const int side = label.name.back() - '0';
                                const int axis = dim == 2 ? (side == 0 || side == 2 ? 1 : 0) : side / 2;
                                const bool upper = dim == 2 ? (side == 1 || side == 2) : side % 2;
                                const Rational distance = upper ? Rational(hi[axis]) - coordinates[axis] : coordinates[axis] - Rational(lo[axis]);
                                const std::pair<Rational, I> candidate{distance, label.id};
                                if (!best || candidate < *best)
                                    best = candidate;
                            }
                        REQUIRE(best);
                        CHECK(face.zone == 100 + best->second);
                    }
        }
    }
}

TEST_CASE("Prepared Cartesian wall publishes exact box holes and selected patch faces for both trees and dimensions")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        Ordinary<2>(order, false);
        Ordinary<3>(order, false);
        Ordinary<2>(order, true);
        Ordinary<3>(order, true);
    }
}

TEST_CASE("Prepared Cartesian wall does not seed exterior from root boundaries and preserves cavities")
{
    for (const auto &boxes : std::vector<std::vector<W::Box>>{
             {{{-1, -1, 0}, {2, 2, 0}, 23, false}},
             {{{-.25, .125, 0}, {.625, .875, 0}, 23, true}},
             {{{-.25, -.25, 0}, {1.25, 1.25, 0}, 23, false}, {{.25, .25, 0}, {.75, .75, 0}, 23, true}},
             {{{.125, .125, 0}, {.625, .875, 0}, 23, false}, {{.375, .125, 0}, {.875, .875, 0}, 42, true}}})
    {
        W::Fixture fixture(mpi, 2, boxes);
        const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
        const auto queries = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
        const auto space = Space<2>(D::SfcOrdering::Hilbert, 3);
        const auto prepared = C::PreparedCartesianWall<2>::Prepare(space, queries, Zones(source));
        CheckMask(space, prepared, boxes);
        if (boxes.size() == 1 && boxes[0].lower[0] == -1)
        {
            const auto mask = C::CartesianSolidMask<2>::Prepare(space, prepared.Certificates());
            CHECK(mask.Summary().cells[size_t(C::SolidCellKind::Hole)] == 64);
            CHECK(prepared.BodySummaries()[0].contactLeaves == 0);
        }
    }
}

TEST_CASE("Prepared Cartesian wall bounds sparse-height routing and keeps unresolved contact active")
{
    const std::vector<W::Box> boxes{{{.125, .125, 0}, {.875, .875, 0}, 23, false}};
    W::Fixture fixture(mpi, 2, boxes);
    const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
    const auto queries = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (unsigned level : {0u, 4u})
        {
            const auto space = Space<2>(order, level, {}, 31);
            C::CartesianWallSettings settings;
            settings.maximumFacetsPerRound = 1;
            const auto prepared = C::PreparedCartesianWall<2>::Prepare(space, queries, Zones(source), {}, settings);
            CheckMask(space, prepared, boxes);
            CHECK(prepared.Counters().peakReceivedFacets <= 1);
            CHECK(prepared.Counters().tree.tree.localNodeVisits < 100000);
            CHECK(prepared.Counters().tree.tree.routeNodeVisits < 100000);
            if (!level)
            {
                CHECK(prepared.BodySummaries()[0].HasUnresolvedInterior());
                const auto mask = C::CartesianSolidMask<2>::Prepare(space, prepared.Certificates());
                CHECK(mask.Summary().cells[size_t(C::SolidCellKind::Hole)] == 0);
                CHECK(mask.Summary().cells[size_t(C::SolidCellKind::ForcingBand)] == 1);
            }
        }
}

TEST_CASE("Prepared Cartesian wall supports known probes rejects stale support and retains callback owners")
{
    const std::vector<W::Box> boxes{{{.25, .25, 0}, {.75, .75, 0}, 23, false}};
    W::Fixture fixture(mpi, 2, boxes);
    const auto source = fixture.Read();
    const auto queries = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
    const auto space = Space<2>(D::SfcOrdering::Morton, 3);
    const std::vector<G::tPoint> probes{{.0625, .0625, 0}};
    const auto prepared = C::PreparedCartesianWall<2>::Prepare(space, queries, Zones(source), probes);
    auto certificates = prepared.Certificates();
    CHECK(certificates[0].classify({probes[0], probes[0]}) == G::RegionBoxRelation::Outside);
    C::SolidGuardSettings guard;
    guard.requiredFluidProbes = probes;
    CHECK_NOTHROW(C::CartesianSolidMask<2>::Prepare(space, certificates, guard));
    CHECK_THROWS(certificates[0].classify({{.0123, .0123, 0}, {.0123, .0123, 0}}));
    const auto center = Q::GeometryPoint::FromCoordinates({.0123, .0123, 0});
    CHECK_THROWS(certificates[0].faceZone(23, center.Bounds(), center));
    // An unsupported probe inside declared body support must reject rather
    // than silently classify from the absence of rank-local wall geometry.
    guard.requiredFluidProbes = {{.3, .3, 0}};
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, certificates, guard));
    const auto replacement = Space<2>(D::SfcOrdering::Morton, 3);
    CHECK_THROWS(prepared.ValidateFor(replacement, source));
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(replacement, certificates));
    const auto another = fixture.Read();
    CHECK_THROWS(prepared.ValidateFor(space, another));
    C::CartesianWallSettings invalid;
    invalid.maximumFacetsPerRound = mpi.rank == 0 ? 0 : 1;
    CHECK_THROWS(C::PreparedCartesianWall<2>::Prepare(space, queries, Zones(source), {}, invalid));
    auto retained = [&]
    {
        const auto local = C::PreparedCartesianWall<2>::Prepare(space, queries, Zones(source));
        return local.Certificates();
    }();
    CHECK_NOTHROW(C::CartesianSolidMask<2>::Prepare(space, retained));
}

TEST_CASE("Prepared Cartesian wall keeps warped representation uncertainty separate from nominal contact")
{
    const std::vector<W::Box> boxes{{{.125, .125, .125}, {.875, .875, .875}, 23, false}};
    W::Fixture fixture(mpi, 3, boxes, true, .125);
    const auto source = fixture.Read(G::BoundaryDistribution::ReaderOwned);
    REQUIRE(source.Bodies()[0].maximumRepresentationError > 0);
    const auto queries = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
    const auto space = Space<3>(D::SfcOrdering::Morton, 2);
    const auto prepared = C::PreparedCartesianWall<3>::Prepare(space, queries, Zones(source));
    const auto contacts = prepared.Contacts().Read();
    const auto certificates = prepared.Certificates();
    const C::RootQueryGeometry<3> geometry(space.Mesh().Root(), 6);
    uint64_t padded = 0;
    for (I row = 0; row < space.Cells().NumOwned(); ++row)
        for (const auto &contact : contacts.View()[row])
        {
            CHECK(certificates[0].classify(geometry.CellBounds(space.Mesh().Topology().OwnedNode(row))) == G::RegionBoxRelation::Uncertain);
            padded += contact.padding > 0;
        }
    padded = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(padded, mpi.comm);
    CHECK(padded > 0);
    CHECK_NOTHROW(C::CartesianSolidMask<3>::Prepare(space, certificates));
}

template <int dim>
static void CheckNotchedWall(D::SfcOrdering order, bool thin, bool refinementEnvelope = true)
{
    const double outer = thin ? 4.2 : 5;
    const W::Fixture fixture(mpi, dim, {{{0, 0, 0}, {outer, 5, 2}}}, false, 0, outer);
    const auto source = fixture.Read();
    REQUIRE(source.Bodies().size() == 1);
    CHECK_FALSE(source.Bodies().front().convex);
    CHECK(source.Bodies().front().componentMeasure == doctest::Approx((dim == 2 ? 1 : 2) * (5 * outer - 8)));
    C::CartesianRoot<dim> root;
    root.side = 8;
    root.origin.fill(-1);
    if (thin)
        root.origin[0] = refinementEnvelope ? -1.875 : -1.9;
    const auto space = Space<dim>(order, 3, root);
    const auto context = space.Mesh().Topology().Context();
    const auto boundary = G::PreparedBoundaryQueries::Prepare(source, context);
    const auto prepared = C::PreparedCartesianWall<dim>::Prepare(space, boundary, Zones(source));
    const auto certified = C::CartesianSolidMask<dim>::Prepare(space, prepared.Certificates());
    const auto local = C::StationaryWallSupport::Prepare(space, certified, boundary, 23, 24, 3);
    const auto mask = C::CartesianSolidMask<dim>::PrepareImmersed(space, local.Centers());
    CHECK(local.Counters().peakReceived <= 3);
    const auto &tree = space.Mesh().Topology();
    const C::RootQueryGeometry<dim> world(root, tree.Topology().Height());
    const auto before = certified.AcquireRead();
    const auto after = mask.AcquireRead();
    uint64_t band = 0;
    for (I row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto x = world.Sample(tree.OwnedNode(row), 1u << dim);
        const bool inside = x[0] >= 0 && x[0] <= outer && x[1] >= 0 && x[1] <= 5 &&
                            (x[0] <= 2 || x[0] >= 4 || x[1] <= 1) && (dim == 2 || (x[2] >= 0 && x[2] <= 2));
        const auto old = before.HostView().Record(row), now = after.HostView().Record(row);
        CHECK(local.CertificateKind(row) == old.kind);
        CHECK(local.IsAmbiguousLeaf(row) == (old.kind == C::SolidCellKind::ForcingBand));
        CHECK(now.IsActive() == !inside);
        CHECK(now.zone == (inside ? 24 : 0));
        if (old.kind == C::SolidCellKind::ForcingBand)
        {
            ++band;
            CHECK(local.IsFluid(x, 2) == now.IsActive());
        }
        else
            CHECK(old.kind == now.kind);
        if (!thin && x[0] == 2.5 && x[1] == 3.5 && (dim == 2 || x[2] == .5))
        {
            const auto z = dim == 2 ? 0. : .5;
            const auto hit = local.Project({1.9, 3, z}, 2, x);
            CHECK(hit.point.x() == 2);
            CHECK(hit.visible({3.4, 3, z}));
            CHECK_FALSE(hit.visible({5.4, 3, z}));
            CHECK(hit.primitive >= 0);
            const auto parent = tree.OwnedNode(row);
            const auto touching = tree.Topology().Child(parent, 0);
            const auto clear = tree.Topology().Child(parent, 1);
            CHECK(local.CertifyRefinedBox(world.CellBounds(touching), world.ExactSample(touching, 1u << dim), 1) ==
                  G::RegionBoxRelation::Uncertain);
            CHECK(local.CertifyRefinedBox(world.CellBounds(clear), world.ExactSample(clear, 1u << dim), 1) ==
                  G::RegionBoxRelation::Outside);
        }
        if (thin && x[0] > 4.5 && x[0] < 5 && x[1] == 3.5)
        {
            const auto owner = G::tPoint(x[0], x[1], 0);
            const auto fallback = local.Project({4.05, x[1], 0}, 1, owner);
            CHECK(fallback.point.x() == doctest::Approx(outer));
            CHECK(fallback.normal.x() > 0);
            CHECK(fallback.visible(owner));
            CHECK_THROWS(local.Project({4.05, x[1], 0}, .1, {4.25, x[1], 0}));
            const auto grazing = local.Project({std::nextafter(outer, 0.), x[1], 0}, 1, owner);
            CHECK(grazing.point.x() == doctest::Approx(outer));
            CHECK(grazing.visible(owner));
        }
    }
    CHECK(band == local.Counters().bandCenters);
    const auto refine = local.MarkFacesForRefinement(space, mask, 4);
    if (refinementEnvelope)
    {
        const auto refinementSupport = C::StationaryWallSupport::Prepare(space, certified, boundary, 23, 24, 3,
                                                                         C::StationaryWallSupport::Purpose::FaceRefinement);
        const auto compact = refinementSupport.MarkFacesForRefinement(space, mask, 4);
        CHECK(compact.owned == refine.owned);
        CHECK(compact.failedFaces == refine.failedFaces);
    }
    const auto marked = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(
        I(std::count(refine.owned.begin(), refine.owned.end(), uint8_t(1))), mpi.comm);
    if (thin)
    {
        CHECK(marked > 0);
        const auto capped = local.MarkFacesForRefinement(space, mask, 3);
        CHECK_FALSE(std::any_of(capped.owned.begin(), capped.owned.end(), [](uint8_t flag)
                                { return flag; }));
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(capped.atMaximumLevel, mpi.comm) > 0);
        CHECK_THROWS(local.ValidateFaces(space, mask));
    }
    else
    {
        CHECK(marked == 0);
        CHECK(refine.failedFaces == 0);
        CHECK_NOTHROW(local.ValidateFaces(space, mask));
        double area = 0;
        for (const auto &site : local.Quadrature())
            area += site.weight;
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(area, mpi.comm) == doctest::Approx(dim == 2 ? 28. : 90.));
    }
}

TEST_CASE("Stationary nonconvex IBM reuses certified rows and rejects hidden donors and thin walls")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckNotchedWall<2>(order, false);
        CheckNotchedWall<2>(order, true);
        CheckNotchedWall<2>(order, true, false);
        CheckNotchedWall<3>(order, false);
    }
}

template <int dim>
static void CheckFluidFaceSamples()
{
    // The body sits inside one leaf, away from all face samples and
    // center-to-center lines. It crosses a line to a Q3 face sample.
    const W::Fixture fixture(mpi, dim, {{{.4375, .40625, .40625}, {.453125, .421875, .421875}}});
    const auto source = fixture.Read();
    const auto space = Space<dim>(D::SfcOrdering::Morton, 2);
    const auto context = space.Mesh().Topology().Context();
    const auto queries = G::PreparedBoundaryQueries::Prepare(source, context);
    const auto wall = C::PreparedCartesianWall<dim>::Prepare(space, queries, Zones(source));
    const auto certified = C::CartesianSolidMask<dim>::Prepare(space, wall.Certificates());
    const auto support = C::StationaryWallSupport::Prepare(space, certified, queries, 23, 24, 3);
    const auto numerical = C::CartesianSolidMask<dim>::PrepareImmersed(space, support.Centers());
    CHECK_NOTHROW(support.ValidateFaces(space, numerical, 3, 3));
    CHECK_THROWS(support.ValidateFaces(space, numerical, 3, 3, true));
    const auto relaxed = support.MarkFacesForRefinement(space, numerical, 3, 3, 3);
    const auto strict = support.MarkFacesForRefinement(space, numerical, 3, 3, 3, true);
    CHECK(relaxed.failedFaces == 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(strict.failedFaces, mpi.comm) > 0);
}

TEST_CASE("Stationary IBM makes interior face sample visibility optional")
{
    CheckFluidFaceSamples<2>();
    CheckFluidFaceSamples<3>();
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result;
    {
        mpi = DNDS::MPIInfo(MPI_COMM_WORLD);
        doctest::Context context(argc, argv);
        result = context.run();
    }
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
