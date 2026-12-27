#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianSolidBatch.hpp"
#include "Geom/Cartesian/SizeField.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/LogicalSymmetryPlane.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace G = DNDS::Geom;
namespace C = G::Cartesian;
namespace D = G::DyadicTree;
namespace O = G::TreeOverset;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

TEST_CASE("Logical symmetry selects whole facets and honors rotated upper sides")
{
    G::CartesianInput::CartesianMeshSettings settings;
    settings.origin = {2, 3, 0};
    settings.axes = {{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    settings.side = 4;
    settings.wall.symmetrySide = 1;
    settings.wall.symmetryTolerance = .01;
    const auto plane = C::LogicalSymmetryPlane::FromSettings(settings, 2);
    CHECK(plane.rayAxis == 1);
    CHECK(plane.rayDirection == -1);
    CHECK(plane.Distance(G::tPoint(2, 6, 0)) == doctest::Approx(1));
    CHECK(plane.Reflect(G::tPoint(2, 6, 0)).y() == doctest::Approx(8));
    G::tSmallCoords nodes(3, 2);
    nodes.col(0) = G::tPoint(2, 7.005, 0);
    nodes.col(1) = G::tPoint(3, 6, 0);
    double seam = 0;
    CHECK(plane.Select(nodes, &seam) == C::LogicalSymmetryPlane::FacetSide::Inside);
    CHECK(seam == doctest::Approx(.005));
    CHECK(plane.Snap(nodes.col(0)).y() == doctest::Approx(7));
    nodes.col(0).y() = 7.02;
    CHECK(plane.Select(nodes) == C::LogicalSymmetryPlane::FacetSide::Spanning);
    nodes.col(1).y() = 7.03;
    CHECK(plane.Select(nodes) == C::LogicalSymmetryPlane::FacetSide::Outside);
    nodes.col(0).y() = nodes.col(1).y() = 7;
    CHECK(plane.Select(nodes) == C::LogicalSymmetryPlane::FacetSide::AllSeam);
}

TEST_CASE("Constant sizing and all-fluid masks reject an unrepresentable world extent")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<2> root;
    root.origin[0] = std::numeric_limits<double>::max();
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 5, 1, D::SfcOrdering::Hilbert);
    C::SizeUpdateSettings settings{.25, 2, false, true, 2};
    CHECK_THROWS(C::PrepareSizeUpdate<2>(tree, root, C::ConstantSize<2>(.5), 1, settings));
    auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, root));
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, {}));
}

TEST_CASE("Adaptive analytic size updates preserve the original Cartesian frame and ordering")
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    for (auto ordering : {"morton", "hilbert"})
    {
        G::CartesianInput::CartesianMeshSettings settings;
        settings.ordering = ordering;
        settings.balance = "full";
        settings.periodicAxes[0] = true;
        settings.baseSize = .125;
        settings.maximumLevel = 6;
        auto space = C::BuildStaticMesh<2>(settings, context).space;
        auto unchanged = C::UpdateAnalyticalSizing(space, settings);
        CHECK(space.Cells().SameOrder(unchanged.Cells()));
        auto moved = settings;
        moved.origin[1] += .125;
        CHECK_THROWS(C::UpdateAnalyticalSizing(space, moved));
        auto flipped = settings;
        flipped.ordering = settings.ordering == "morton" ? "hilbert" : "morton";
        CHECK_THROWS(C::UpdateAnalyticalSizing(space, flipped));
        auto relabeled = settings;
        relabeled.boundaryZones[3] = 7;
        CHECK_THROWS(C::UpdateAnalyticalSizing(space, relabeled));

        auto patch = settings;
        patch.sizeRegions.push_back({});
        patch.sizeRegions.front().region.center = {.04, .5, 0};
        patch.sizeRegions.front().region.radius = .18;
        patch.sizeRegions.front().size = 1. / 64;
        auto refined = C::UpdateAnalyticalSizing(space, patch);
        CHECK_FALSE(space.Cells().SameOrder(refined.Cells()));
        CHECK(refined.Mesh().Topology().Codec().Ordering() == space.Mesh().Topology().Codec().Ordering());
        CHECK(refined.Mesh().Periodic().enabled[0]);
        const auto read = refined.Mesh().AcquireRead();
        const auto view = read.HostView();
        int resolution = 0;
        for (I i = 0; i < view.ownedCells; ++i)
        {
            const auto x = view.CellCenter(i);
            if (x[0] > .98 && std::abs(x[1] - .5) < .1)
                resolution += view.CellSide(i) <= 1. / 32;
        }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(resolution, mpi.comm) > 0);
        const auto coarse = C::UpdateAnalyticalSizing(refined, settings);
        const I owned = coarse.Mesh().Topology().OwnedCount();
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(owned, mpi.comm) == 64);
    }
}

template <int dim>
static C::CartesianCellSpace<dim> MakeSpace(D::SfcOrdering ordering, unsigned level)
{
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 6, level, ordering);
    std::array<int32_t, 2 * dim> zones;
    zones.fill(1);
    auto mesh = C::CartesianTreeMesh<dim>::Build(std::move(tree), {}, nullptr, zones);
    return C::CartesianCellSpace<dim>::Build(std::move(mesh));
}

template <int dim>
static void CheckSolid(D::SfcOrdering ordering)
{
    const auto space = MakeSpace<dim>(ordering, 3);
    G::tPoint center = G::tPoint::Zero();
    for (int axis = 0; axis < dim; ++axis)
        center[axis] = .5;
    const auto sphere = G::AnalyticRegion::Sphere(dim, center, .25);
    const auto small = G::AnalyticRegion::Sphere(dim, center, .1);
    std::vector<C::SolidBodyCertificate> bodies{
        C::SolidBodyCertificate::Analytic(99, 2, sphere),
        C::SolidBodyCertificate::Analytic(3, 3, small),
        C::SolidBodyCertificate::Analytic(7, 4, sphere)};
    // Local catalog order is immaterial; canonical ID order is agreed.
    if (mpi.rank % 2)
        std::reverse(bodies.begin(), bodies.end());
    C::SolidGuardSettings guard;
    guard.maximumHoleVolumeFraction = .5;
    guard.minimumActiveVolumeFraction = .5;
    G::tPoint fluid = G::tPoint::Zero();
    for (int axis = 0; axis < dim; ++axis)
        fluid[axis] = .0625;
    guard.requiredFluidProbes.push_back(fluid);
    const auto solid = C::CartesianSolidMask<dim>::Prepare(space, bodies, guard);
    CHECK_NOTHROW(solid.ValidateFor(space));
    CHECK_NOTHROW(solid.Faces().ValidateFor(space.Cells(), space.Mesh().Publication(), solid.Publication()));
    CHECK(solid.Faces().NumReceivers() == 0);
    CHECK(solid.Summary().cells[size_t(C::SolidCellKind::Hole)] == uint64_t(1u << dim));
    CHECK(solid.Summary().cells[size_t(C::SolidCellKind::ForcingBand)] > 0);
    CHECK(solid.Summary().cells[size_t(C::SolidCellKind::Fluid)] > 0);
    CHECK(solid.Summary().Volume(C::SolidCellKind::Hole) == std::ldexp(1., -2 * dim));
    const auto meshRead = space.Mesh().AcquireRead();
    const auto view = meshRead.HostView();
    const auto records = solid.ReadRecords();
    const auto activeRead = solid.Faces().AcquireRead();
    const auto active = activeRead.HostView();
    uint64_t localSolidFaces = 0;
    for (I row = 0; row < space.Cells().NumLocal(); ++row)
    {
        const auto bounds = view.CellBounds(row);
        double nearestSquared = 0, farthestSquared = 0;
        for (int axis = 0; axis < dim; ++axis)
        {
            const double lo = bounds.lower[axis] - .5, hi = bounds.upper[axis] - .5;
            const double near = lo > 0 ? lo : hi < 0 ? hi
                                                     : 0;
            const double far = std::max(std::abs(lo), std::abs(hi));
            nearestSquared += near * near;
            farthestSquared += far * far;
        }
        // Independent dyadic sphere oracle. Every arithmetic value here is
        // exactly representable; no production certificate supplies the answer.
        const auto expected = farthestSquared <= .0625 ? C::SolidCellKind::Hole
                              : nearestSquared > .0625 ? C::SolidCellKind::Fluid
                                                       : C::SolidCellKind::ForcingBand;
        const auto &record = records.View()(row, 0);
        CHECK(record.kind == expected);
        CHECK(active.IsActive(row) == record.IsActive());
        CHECK(record.Chi() == (expected == C::SolidCellKind::ForcingBand ? 1 : 0));
        if (expected == C::SolidCellKind::Fluid)
        {
            CHECK(record.body == DNDS::UnInitIndex);
            CHECK(record.zone == 0);
        }
        else
        {
            // Small body 3 crosses central cells, but whole Inside from body 7
            // wins; duplicate covering body 99 cannot override the lower ID.
            CHECK(record.body == 7);
            CHECK(record.zone == 4);
        }
        if (row >= space.Cells().NumOwned())
            continue;
        CHECK(solid.Activity().Flags()[size_t(row)] == uint8_t(record.IsActive()));
        if (!record.IsActive())
        {
            CHECK(active.CellFaces(row).empty());
            continue;
        }
        for (const auto &face : active.CellFaces(row))
        {
            CHECK_FALSE(face.IsOverset());
            const auto other = view.OtherCell(row, face.face);
            if (face.kind == O::ActiveFaceKind::PhysicalSolid)
            {
                REQUIRE(other >= 0);
                CHECK(records.View()(other, 0).kind == C::SolidCellKind::Hole);
                CHECK(face.neighbor == DNDS::UnInitIndex);
                CHECK(face.zone == 4);
                ++localSolidFaces;
            }
            else if (other == DNDS::UnInitIndex)
                CHECK(face.kind == O::ActiveFaceKind::PhysicalBoundary);
            else
            {
                CHECK(face.kind == O::ActiveFaceKind::Neighbor);
                CHECK(face.neighbor == other);
                CHECK(records.View()(other, 0).IsActive());
            }
        }
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(localSolidFaces, mpi.comm) == uint64_t(2 * dim * (1u << (dim - 1))));
    // A failed candidate does not replace the retained publication.
    const auto identity = solid.Publication();
    auto tooBroad = guard;
    tooBroad.maximumHoleVolumeFraction = 0;
    CHECK_THROWS(C::CartesianSolidMask<dim>::Prepare(space, bodies, tooBroad));
    tooBroad = guard;
    tooBroad.minimumActiveVolumeFraction = 1;
    CHECK_THROWS(C::CartesianSolidMask<dim>::Prepare(space, bodies, tooBroad));
    tooBroad = guard;
    tooBroad.requiredFluidProbes = {center};
    CHECK_THROWS(C::CartesianSolidMask<dim>::Prepare(space, bodies, tooBroad));
    CHECK(solid.Publication() == identity);
    CHECK_NOTHROW(solid.Validate());
    auto invalidZone = bodies;
    if (mpi.rank == 0)
        invalidZone[0].zone = 0;
    CHECK_THROWS(C::CartesianSolidMask<dim>::Prepare(space, invalidZone, guard));
    const auto retry = C::CartesianSolidMask<dim>::Prepare(space, bodies, guard);
    CHECK(retry.Publication() != identity);
    CHECK(retry.Activity().Flags() == solid.Activity().Flags());
    CHECK(retry.Summary().volumeUnits == solid.Summary().volumeUnits);
}

TEST_CASE("Analytic Cartesian solid masks need no FG and have partition-independent physical walls")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckSolid<2>(order);
        CheckSolid<3>(order);
    }
}

TEST_CASE("Empty solids preserve all cells and uncertainty never removes cells on empty ranks")
{
    const auto space = MakeSpace<2>(D::SfcOrdering::Hilbert, 0);
    const auto empty = C::CartesianSolidMask<2>::Prepare(space, {});
    CHECK(empty.Summary().cells[0] == 1);
    CHECK(empty.Summary().cells[1] == 0);
    CHECK(empty.Summary().cells[2] == 0);
    CHECK(empty.Faces().NumReceivers() == 0);
    C::SolidBodyCertificate uncertain{5, 2, 1, {{0, 0, 0}, {1, 1, 0}}, "test-always-uncertain", [](const G::ElementsGeometry::QueryBox &)
                                      { return G::RegionBoxRelation::Uncertain; },
                                      [] {}};
    C::SolidGuardSettings noHole;
    noHole.maximumHoleVolumeFraction = 0;
    const auto band = C::CartesianSolidMask<2>::Prepare(space, {uncertain}, noHole);
    CHECK(band.Summary().cells[1] == 1);
    CHECK(band.Summary().cells[2] == 0);
    CHECK(band.Faces().NumReceivers() == 0);
    const auto records = band.ReadRecords();
    for (I row = 0; row < space.Cells().NumOwned(); ++row)
    {
        CHECK(band.Activity().Flags()[size_t(row)] == 1);
        CHECK(records.View()(row, 0).Chi() == 1);
    }
    if (mpi.size > 1)
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(int(space.Cells().NumOwned() == 0), mpi.comm) == mpi.size - 1);
    const auto enclosing = C::SolidBodyCertificate::Analytic(6, 2, G::AnalyticRegion::Box(2, {2, 2, 0}));
    const auto allHole = C::CartesianSolidMask<2>::Prepare(space, {enclosing});
    CHECK(allHole.Summary().cells[2] == 1);
    CHECK(allHole.Faces().NumActiveOwned() == 0);
    CHECK(allHole.Faces().NumReceivers() == 0);
    const auto holes = allHole.ReadRecords();
    const auto meshRead = space.Mesh().AcquireRead();
    const auto solidRead = allHole.AcquireRead();
    const auto meshView = meshRead.View();
    const auto solidView = solidRead.View();
    CHECK_NOTHROW(meshView.ValidateDevice(R::Device::Host()));
    CHECK_NOTHROW(solidView.ValidateDevice(R::Device::Host()));
    CHECK(solidView.records.RowCount() == space.Cells().NumLocal());
    CHECK(solidView.activity.flags.RowCount() == space.Cells().NumOwned());
    CHECK(solidView.faces.faces.RowCount() == space.Cells().NumOwned());
    CHECK(solidView.faces.owned.RowCount() == 0);
    CHECK_FALSE(solidView.faces.IsActive(space.Cells().NumLocal()));
    for (I row = 0; row < space.Cells().NumOwned(); ++row)
    {
        CHECK(holes.View()(row, 0).Chi() == 0);
        CHECK_FALSE(solidView.faces.IsActive(row));
        CHECK(solidView.faces.CellFaces(row).empty());
    }
}

TEST_CASE("Solid certificate support and collective body definitions reject inconsistent setup")
{
    const auto space = MakeSpace<2>(D::SfcOrdering::Morton, 2);
    C::SolidBodyCertificate bad{5, 2, 1, {{.4, .4, 0}, {.6, .6, 0}}, "test-bad-inside", [](const G::ElementsGeometry::QueryBox &)
                                { return G::RegionBoxRelation::Inside; },
                                [] {}};
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, {bad}));
    if (mpi.size > 1)
    {
        G::AnalyticFrame frame;
        frame.origin = {.5, .5, 0};
        const auto shape = mpi.rank == 0 ? G::AnalyticRegion::Box(2, {.25, .25, 0}, frame)
                                         : G::AnalyticRegion::Sphere(2, {.5, .5, 0}, .25);
        const auto body = C::SolidBodyCertificate::Analytic(4, 2, shape);
        // The same support AABB cannot hide different body geometry.
        CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, {body}));
    }
    CHECK_NOTHROW(C::CartesianSolidMask<2>::Prepare(space, {}));
}

TEST_CASE("A prepared solid face resolver preserves different BC patches on one body")
{
    const auto space = MakeSpace<2>(D::SfcOrdering::Morton, 3);
    auto body = C::SolidBodyCertificate::Analytic(7, 4, G::AnalyticRegion::Sphere(2, {.5, .5, 0}, .25));
    body.faceZoneDefinition = "test-body7:left-x-half=21:right=22";
    body.faceZone = [](I id, const G::ElementsGeometry::QueryBox &bounds, const G::ElementsGeometry::GeometryPoint &center)
    {
        CHECK(id == 7);
        CHECK(center.InBox(bounds));
        const auto point = center.Approximate();
        CHECK(point.errorUpper == 0);
        return int32_t(point.value[0] < .5 ? 21 : 22);
    };
    const auto solid = C::CartesianSolidMask<2>::Prepare(space, {body});
    CHECK(solid.Faces().NumReceivers() == 0);
    const auto read = solid.Faces().AcquireRead();
    const auto faces = read.HostView();
    const auto meshRead = space.Mesh().AcquireRead();
    const auto mesh = meshRead.HostView();
    unsigned localZones = 0;
    for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
        for (const auto &face : faces.CellFaces(cell))
            if (face.kind == O::ActiveFaceKind::PhysicalSolid)
            {
                const auto center = mesh.FaceGeometry(face.face).center;
                CHECK(face.zone == (center[0] < .5 ? 21 : 22));
                localZones |= face.zone == 21 ? 1u : 2u;
            }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::BitOr>(localZones, mpi.comm) == 3u);
    body.faceZone = [](I, const G::ElementsGeometry::QueryBox &, const G::ElementsGeometry::GeometryPoint &)
    { return int32_t(0); };
    body.faceZoneDefinition = "test-invalid-physical-zone";
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, {body}));
}

TEST_CASE("Solid batch matches standalone across dimensions and subcommunicator membership")
{
    auto control = R::CommunicationContext::Duplicate(mpi.comm);
    const auto space2 = MakeSpace<2>(D::SfcOrdering::Morton, 2);
    const auto space3 = MakeSpace<3>(D::SfcOrdering::Hilbert, 1);
    auto body = C::SolidBodyCertificate::Analytic(7, 4, G::AnalyticRegion::Sphere(2, {.5, .5, 0}, .3));
    auto reference = C::CartesianSolidMask<2>::Prepare(space2, {body});
    auto ref3 = C::CartesianSolidMask<3>::Prepare(space3, {});
    MPI_Comm subgroup = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, mpi.rank % 2 == 0 ? 0 : MPI_UNDEFINED, mpi.rank, &subgroup);
    std::optional<C::CartesianCellSpace<2>> subspace;
    if (subgroup != MPI_COMM_NULL)
    {
        auto ctx = R::CommunicationContext::Duplicate(subgroup);
        auto tree = D::DistributedDyadicTree<2>::Uniform(ctx, 6, 1, D::SfcOrdering::Morton);
        subspace.emplace(C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(std::move(tree), {})));
    }
    using Batch = C::CartesianSolidBatch;
    std::vector<Batch::Slot> slots(3);
    slots[0].emplace(Batch::Input<2>{space2, {body}, {}});
    slots[1].emplace(Batch::Input<3>{space3, {}, {}});
    if (subspace)
        slots[2].emplace(Batch::Input<2>{*subspace, {}, {}});
    auto result = Batch::Build(control, std::move(slots));
    REQUIRE(result[0]);
    REQUIRE(result[1]);
    CHECK(bool(result[2]) == bool(subspace));
    const auto &actual = std::get<C::CartesianSolidMask<2>>(*result[0]);
    const auto &actual3 = std::get<C::CartesianSolidMask<3>>(*result[1]);
    CHECK(actual.Summary().cells == reference.Summary().cells);
    CHECK(actual.Summary().volumeUnits == reference.Summary().volumeUnits);
    CHECK(actual3.Summary().cells == ref3.Summary().cells);
    const auto ar = actual.AcquireRead();
    const auto rr = reference.AcquireRead();
    const auto av = ar.HostView();
    const auto rv = rr.HostView();
    for (I row = 0; row < space2.Cells().NumLocal(); ++row)
    {
        CHECK(av.Record(row).kind == rv.Record(row).kind);
        CHECK(av.Record(row).body == rv.Record(row).body);
        CHECK(av.Record(row).zone == rv.Record(row).zone);
        CHECK(av.faces.IsActive(row) == rv.faces.IsActive(row));
    }
    for (I row = 0; row < space2.Cells().NumOwned(); ++row)
    {
        const auto a = av.faces.CellFaces(row);
        const auto b = rv.faces.CellFaces(row);
        REQUIRE(a.size() == b.size());
        for (size_t i = 0; i < a.size(); ++i)
        {
            CHECK(a[i].kind == b[i].kind);
            CHECK(a[i].zone == b[i].zone);
            CHECK(a[i].neighbor == b[i].neighbor);
        }
    }
    result.clear();
    subspace.reset();
    if (subgroup != MPI_COMM_NULL)
        MPI_Comm_free(&subgroup);
}

TEST_CASE("Center and certified solid rows share the batch halo with separate admission rules")
{
    using Batch = C::CartesianSolidBatch;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    const auto space = MakeSpace<2>(D::SfcOrdering::Morton, 2);
    const auto &cells = space.Cells();
    std::vector<C::SolidCellRecord> band(size_t(cells.NumOwned()), {3, 11, C::SolidCellKind::ForcingBand});
    std::vector<C::SolidCellRecord> centers(size_t(cells.NumOwned()));
    for (I i = 0; i < cells.NumOwned(); ++i)
        if (cells.LocalToGlobal(i) % 2)
            centers[i] = {7, 42, C::SolidCellKind::Hole};
    std::vector<Batch::Slot> slots(2);
    slots[0].emplace(Batch::Input<2>{space, {}, {}, std::cref(centers)});
    slots[1].emplace(Batch::Input<2>{space, {}, {}, std::cref(band), true});
    // A forcing band cannot be supplied as an immersed center decision.
    CHECK_THROWS(C::CartesianSolidMask<2>::PrepareImmersed(space, band));
    if (mpi.size > 1)
    {
        std::get<Batch::Input<2>>(*slots[0]).certifiedRows = !mpi.rank;
        CHECK_THROWS(Batch::Build(control, slots));
        std::get<Batch::Input<2>>(*slots[0]).certifiedRows = false;
    }
    const auto result = Batch::Build(control, std::move(slots));
    const auto a = std::get<C::CartesianSolidMask<2>>(*result[0]).AcquireRead();
    const auto b = std::get<C::CartesianSolidMask<2>>(*result[1]).AcquireRead();
    for (I i = 0; i < cells.NumLocal(); ++i)
    {
        const bool hole = cells.LocalToGlobal(i) % 2;
        CHECK(a.HostView().IsActive(i) == !hole);
        CHECK(a.HostView().Record(i).zone == (hole ? 42 : 0));
        CHECK(b.HostView().Record(i).kind == C::SolidCellKind::ForcingBand);
        CHECK(b.HostView().IsActive(i));
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
