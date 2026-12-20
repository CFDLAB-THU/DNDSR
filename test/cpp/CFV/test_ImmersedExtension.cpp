#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Prepare/ImmersedExtension.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "../Geom/BoundaryWallFixture.hpp"

namespace G = DNDS::Geom;
namespace C = G::Cartesian;
namespace D = G::DyadicTree;
namespace R = DNDS::Runtime;
namespace F = DNDS::CFV;
using G::tPoint;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

template <int dim>
static void CheckFits()
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const int level = dim == 2 ? 5 : 4;
    auto tree = D::DistributedDyadicTree<dim>::Uniform(context, D::DyadicTopology<dim>::MaxHeight, level, D::SfcOrdering::Hilbert);
    std::vector<uint8_t> refine(tree.OwnedCount());
    for (I i = 0; i < tree.OwnedCount(); ++i)
        refine[i] = tree.OwnedNode(i).anchor[0] >= tree.Topology().LatticeSize() / 2;
    tree = tree.RefineOwned(refine);
    C::CartesianRoot<dim> frame;
    const double angle = .35;
    frame.axes[0][0] = frame.axes[1][1] = std::cos(angle);
    frame.axes[1][0] = std::sin(angle);
    frame.axes[0][1] = -std::sin(angle);
    const auto space = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, frame));
    const C::RootQueryGeometry<dim> root(frame, tree.Topology().Height());
    const double h = std::ldexp(1., -level);
    const tPoint n(-std::sin(angle), std::cos(angle), 0);
    const tPoint b(.5 * (std::cos(angle) - std::sin(angle)), .5 * (std::sin(angle) + std::cos(angle)), dim == 2 ? 0. : .5);
    const tPoint wallSpeed(.2, .7, -.4), gradP(2, -1, dim == 2 ? 0. : .3), lap(2 * dim, 0, 0);
    const auto velocity = [&](tPoint x, double side) -> tPoint
    {
        const tPoint d = x - b;
        return wallSpeed + tPoint(d.squaredNorm() + dim * side * side / 12 + d.x() * d.y(), n.dot(d), d.x() - d.z());
    };
    std::vector<uint8_t> active(tree.OwnedCount());
    auto values = R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                            { return 4; }, [&](size_t i, auto row)
                                            {
            const auto key = tree.OwnedNode(i);
            const tPoint x = root.Sample(key, 1u << dim);
            active[i] = (x - b).dot(n) > 0;
            const tPoint u = velocity(x, std::ldexp(1., -int(key.level)));
            for (int j = 0; j < 4; ++j)
                row[j] = !active[i] ? std::numeric_limits<double>::quiet_NaN() :
                    j == 3 ? 2. + gradP.dot(x - b) : u[j]; }, 4);
    const C::CellActivity mask(space.Cells(), active);
    const double nu = .025;
    const F::ImmersedSite site{{b, n}, b - .25 * h * n, h, h, wallSpeed, nu * lap - gradP};
    auto point = site;
    point.targetSide = 0;
    std::vector<F::ImmersedSite> sites;
    auto intercept = point;
    intercept.target = b;
    if (mpi.rank == 0)
        sites = {site, point, intercept};
    const auto plan = F::ImmersedExtension::Prepare(space, mask, sites);
    // Independent Cartesian derivative of the manufactured velocity at b.
    // The rate matches no-slip along the moving trajectory, not at fixed x.
    const auto derivative = [&](tPoint x, double side) -> tPoint
    {
        const tPoint convection(0, n.dot(wallSpeed), wallSpeed.x() - (dim == 3 ? wallSpeed.z() : 0));
        return site.acceleration - convection + velocity(x, side) - wallSpeed;
    };
    const auto rate = R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                                { return 4; }, [&](size_t i, auto row)
                                                {
            const auto key = tree.OwnedNode(i);
            const auto du = derivative(root.Sample(key, 1u << dim), std::ldexp(1., -int(key.level)));
            for (int j = 0; j < 4; ++j)
                row[j] = active[i] && j < 3 ? du[j] : std::numeric_limits<double>::quiet_NaN(); }, 4);
    for (int call = 0; call < 2; ++call)
    {
        const double shift = call ? .375 : 0.;
        if (call)
        {
            // Reuse geometry and routes after the donor state changes.
            auto write = values.Write();
            for (size_t i = 0; i < active.size(); ++i)
                if (active[i])
                    write.View()(i, 3) += shift;
        }
        const auto result = plan.Apply(values, nu);
        CHECK(result.size() == sites.size());
        const auto momentum = plan.ApplyMomentumRate(rate, result);
        CHECK(momentum.size() == sites.size());
        for (size_t i = 0; i < sites.size(); ++i)
        {
            const auto &v = result[i];
            CHECK((momentum[i] - derivative(sites[i].target, sites[i].targetSide)).norm() < 1e-11);
            CHECK((v.velocity - velocity(sites[i].target, sites[i].targetSide)).norm() < 5e-13);
            CHECK((v.laplacian - lap).norm() < 1e-10);
            CHECK((v.wallGradient.row(1).transpose() - n).norm() < 1e-11);
            CHECK(std::abs(v.pressure - (2 + shift) - gradP.dot(sites[i].target - b)) < 1e-12);
            CHECK(std::abs(v.wallPressure - (2 + shift)) < 1e-12);
            const double fluid = wallSpeed.y() + .75 * h;
            if (i == 2)
                CHECK((v.velocity - wallSpeed).squaredNorm() == 0);
            else
                CHECK(std::abs(v.velocity.y() - (4 * wallSpeed.y() - fluid) / 3) < 1e-13);
            CHECK(plan.Counters().worstCondition < 100);
            if (mpi.size > 1)
                CHECK(plan.Counters().remoteDonors > 0);
        }
    }
    const C::CellActivity none(space.Cells(), std::vector<uint8_t>(active.size()));
    CHECK_THROWS(F::ImmersedExtension::Prepare(space, none, sites));
    if (!sites.empty())
        sites.front().target += n * (10 * h);
    CHECK_THROWS(F::ImmersedExtension::Prepare(space, mask, sites));
}

TEST_CASE("moment-aware point and ghost extension across a rotated 2:1 grid")
{
    CheckFits<2>();
    CheckFits<3>();
}

TEST_CASE("smooth planar wall offset study distinguishes mean, pressure and shear orders")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    // u = (exp(s)-1) cos(x), v = 0, p = 1 + x/2 + s^2 in
    // wall-relative coordinates. The imposed normal pressure slope is zero.
    std::array<double, 3> worstShear{};
    for (const double offset : {.1, .35, .65})
    {
        std::array<double, 3> previous{};
        for (int level : {4, 5, 6})
        {
            auto tree = D::DistributedDyadicTree<2>::Uniform(context, 14, level, D::SfcOrdering::Morton);
            const auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, {}));
            const C::RootQueryGeometry<2> root({}, tree.Topology().Height());
            const double h = std::ldexp(1., -level);
            const tPoint b(.5 + .17 * h, .5 + offset * h, 0);
            const auto u = [h](double x, double s)
            {
                return (std::exp(s) * std::sinh(.5 * h) / (.5 * h) - 1) * std::cos(x) * std::sin(.5 * h) / (.5 * h);
            };
            const auto p = [h](double x, double s)
            { return 1 + .5 * x + s * s + h * h / 12; };
            std::vector<uint8_t> flags(tree.OwnedCount());
            const auto means = R::BuildArrayRows<double>(flags.size(), [](size_t)
                                                         { return size_t(4); }, [&](size_t i, auto row)
                                                         {
                    const tPoint q = root.Sample(tree.OwnedNode(i), 4) - b;
                    flags[i] = q.y() > 0;
                    row[0] = u(q.x(), q.y());
                    row[1] = row[2] = 0;
                    row[3] = p(q.x(), q.y()); }, 4);
            const tPoint target = b - .4 * h * tPoint::UnitY();
            const auto plan = F::ImmersedExtension::Prepare(space, C::CellActivity(space.Cells(), flags),
                                                            {{{b, tPoint::UnitY()}, target, h, h}});
            const auto v = plan.Apply(means, .05).front();
            const std::array<double, 3> errors{std::abs(v.velocity.x() - u(0, -.4 * h)),
                                               std::abs(v.pressure - p(0, -.4 * h)), std::abs(v.wallGradient(0, 1) - 1)};
            CAPTURE(offset);
            CAPTURE(level);
            // At offset .65 the leading derivative error nearly cancels
            // and changes sign on refinement. Check the uniform bound at
            // every offset and the order of the envelope over offsets.
            CHECK(errors[2] < h * h);
            worstShear[level - 4] = std::max(worstShear[level - 4], errors[2]);
            if (level > 4)
            {
                CHECK(previous[0] > 5 * errors[0]);
                CHECK(previous[1] > 3.5 * errors[1]);
            }
            previous = errors;
        }
    }
    for (int i : {1, 2})
        CHECK(worstShear[i - 1] > 3.5 * worstShear[i]);
}

TEST_CASE("center ties are solid and a subcell displacement changes roles")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 20, 4, D::SfcOrdering::Morton);
    const auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, {}));
    G::CartesianInput::CartesianMeshSettings settings;
    settings.solids.push_back({0, 7, {}});
    settings.solids.front().region.center = {.53125, .53125, 0};
    settings.solids.front().region.radius = .25;
    const auto surface = C::ImmersedSurface::Prepare(2, context, settings);
    const auto flags = surface.Fluid({}, {{.78125, .53125, 0}, {.78126, .53125, 0}, {.53125, .53125, 0}});
    CHECK(flags == std::vector<uint8_t>{0, 1, 0});
    const auto old = surface.Classify(space, {});
    const auto mask = surface.Mask(space, old, 1);
    CHECK(mask.Activity().Flags() == old);
    CHECK(mask.Summary().cells[2] == 49);
    G::RigidPose pose;
    pose.translation.x() = .02;
    const auto next = surface.Classify(space, pose);
    int changes = 0;
    for (size_t i = 0; i < old.size(); ++i)
        changes += old[i] != next[i];
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(changes, mpi.comm) > 0);
    CHECK_THROWS(surface.Project({}, {{.53125, .53125, 0}}, {.2}));
    CHECK_THROWS(surface.Mask(space, std::vector<uint8_t>(old.size(), 1), 2));
    settings.solids[0].region.kind = "box";
    CHECK_THROWS(C::ImmersedSurface::Prepare(2, context, settings));
}

TEST_CASE("a partially submerged face between independent centers keeps its two full-box incidences")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 12, 3, D::SfcOrdering::Morton);
    const auto space = C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, {}));
    G::CartesianInput::CartesianMeshSettings settings;
    settings.solids.push_back({0, 7, {}});
    settings.solids[0].region.center = {.5, .5, 0};
    settings.solids[0].region.radius = .18;
    const auto disk = C::ImmersedSurface::Prepare(2, context, settings);
    // The shared vertical edge x=1/2 crosses the circle at y=.68.
    const auto insideOutside = disk.Fluid({}, {{.5, .625, 0}, {.5, .75, 0}});
    CHECK(insideOutside == std::vector<uint8_t>{0, 1});
    const auto mask = disk.Mask(space, disk.Classify(space, {}), 1);
    const auto read = mask.Faces().AcquireRead();
    const auto meshRead = space.Mesh().AcquireRead();
    const auto mesh = meshRead.HostView();
    const auto faces = read.HostView();
    int count = 0;
    for (I cell = 0; cell < space.Cells().NumOwned(); ++cell)
        for (const auto &face : faces.CellFaces(cell))
        {
            const auto metric = mesh.FaceGeometry(face.face);
            if (metric.center[0] != .5 || metric.center[1] != .6875)
                continue;
            CHECK(face.kind == G::TreeOverset::ActiveFaceKind::Neighbor);
            CHECK(metric.measure == .125);
            CHECK(mesh.CellVolume(cell) == .125 * .125);
            ++count;
        }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(count, mpi.comm) == 2);
}

TEST_CASE("P1 wall projection, orientation and closure, including empty ranks")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    for (int dim : {2, 3})
        for (bool reverse : {false, true})
        {
            const double z = dim == 2 ? 0 : .5;
            BoundaryWallTest::Fixture fixture(mpi, dim, {{{.25, .25, z / 2}, {.75, .75, z * 1.5}, 23, reverse}});
            G::CartesianInput::CartesianMeshSettings settings;
            settings.wall.file = fixture.path;
            settings.wall.bodies.push_back({23, 7, "body", {{-1, "Box0"}}});
            const auto surface = C::ImmersedSurface::Prepare(dim, context, settings);
            G::RigidPose pose;
            pose.translation.x() = -.125;
            std::vector<tPoint> points;
            if (!mpi.rank)
                points.emplace_back(.6, .4, z);
            const auto hits = surface.Project(pose, points, std::vector<double>(points.size(), .05));
            if (!mpi.rank)
            {
                CHECK((hits[0].point - tPoint(.625, .4, z)).norm() < 1e-13);
                CHECK((hits[0].normal - tPoint::UnitX()).norm() < 1e-13);
            }
            const auto flags = surface.Fluid(pose, {{.625, .4, z}, {.65, .4, z}, {.35, .4, z}});
            CHECK(flags == std::vector<uint8_t>{0, 1, 0});
            double measure = 0;
            for (const auto &q : surface.Quadrature(pose))
                measure += q.weight;
            CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(measure, mpi.comm) == (dim == 2 ? 2. : 1.5));
        }
    {
        // The upper-right corner is depressed. The two triangles of
        // the top face fold inward along their shared diagonal.
        BoundaryWallTest::Fixture dent(mpi, 3, {{{.25, .25, .25}, {.75, .75, .75}}}, false, -.25);
        G::CartesianInput::CartesianMeshSettings bad;
        bad.wall.file = dent.path;
        bad.wall.bodies.push_back({23, 7, "body", {{-1, "Box0"}}});
        CHECK_THROWS(C::ImmersedSurface::Prepare(3, context, bad));
    }
    BoundaryWallTest::Fixture two(mpi, 2, {{{.1, .1, 0}, {.2, .2, 0}}, {{.6, .6, 0}, {.8, .8, 0}}});
    G::CartesianInput::CartesianMeshSettings settings;
    settings.wall.file = two.path;
    settings.wall.bodies.push_back({23, 7, "body", {{-1, "Box0"}, {-1, "Box1"}}});
    CHECK_THROWS(C::ImmersedSurface::Prepare(2, context, settings));
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    mpi.setWorld();
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int result = context.run();
    MPI_Finalize();
    return result;
}
