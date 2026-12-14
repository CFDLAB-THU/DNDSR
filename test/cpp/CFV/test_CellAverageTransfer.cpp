#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Transition/CellAverageTransfer.hpp"
#include "../Geom/TreeOversetFixture.hpp"

namespace C = G::Cartesian;
using Row = DNDS::index;
using Array = R::Array<double>;
static DNDS::MPIInfo world;

static double Affine(const G::tPoint &p)
{
    return 1 + 2 * p.x() + 4 * p.y() + 6 * p.z();
}

template <int dim>
static void CheckDyadic(D::SfcOrdering order)
{
    using Plan = DNDS::CFV::CellAverageTransferPlan<dim>;
    using Tree = D::DistributedDyadicTree<dim>;
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto space = [&](int level)
    {
        const auto tree = Tree::Uniform(context, D::DyadicTopology<dim>::MaxHeight, level, order);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}));
    };
    const auto a = space(0), b = space(2);
    const auto values = [&](const auto &mesh)
    {
        const auto &tree = mesh.Mesh().Topology();
        const C::RootQueryGeometry<dim> root(mesh.Mesh().Root(), tree.Topology().Height());
        return R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = Affine(root.Sample(tree.OwnedNode(i), 1u << dim)); }, 1);
    };
    const auto compare = [&](const auto &actual, const auto &expected)
    {
        const auto got = actual.Read(), want = expected.Read();
        for (Row i = 0; i < actual.RowCount(); ++i)
            CHECK(got.View()(i, 0) == doctest::Approx(want.View()(i, 0)).epsilon(2e-13));
    };
    const auto parent = values(a), children = values(b);
    const auto split = Plan::Prepare(C::CartesianTransition<dim>(a, b));
    const auto sample = [](size_t, const G::DistributedDonorPointRoute &route)
    {
        return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                         { return 1; }, [&](size_t i, auto out)
                                         { out[0] = Affine(route.Get(i).donorPoint); }, 1);
    };
    const auto fine = split.Apply({parent}, 1, sample);
    compare(fine.front(), children);
    const auto merge = Plan::Prepare(C::CartesianTransition<dim>(b, a));
    compare(merge.Apply({fine.front()}, 1).front(), parent);
    // Independent box average of sum_j (j+1) x_j^3. A point at the
    // child center misses the x_j h^2/4 term and breaks sibling closure.
    const auto cubic = [](const G::tPoint &p, double h)
    {
        double mean = 1;
        for (int j = 0; j < dim; ++j)
            mean += (j + 1) * p[j] * (p[j] * p[j] + h * h / 4);
        return mean;
    };
    const auto cellMeans = [&](const auto &mesh, double h)
    {
        const auto &tree = mesh.Mesh().Topology();
        const C::RootQueryGeometry<dim> root(mesh.Mesh().Root(), tree.Topology().Height());
        return R::BuildArrayRows<double>(tree.OwnedCount(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = cubic(root.Sample(tree.OwnedNode(i), 1u << dim), h); }, 1);
    };
    const auto coarseCubic = cellMeans(a, 1.);
    const auto fineCubic = split.Apply({coarseCubic}, 1, [&](size_t, const auto &route)
                                       { return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                                                          { return 1; }, [&](size_t i, auto row)
                                                                          { row[0] = cubic(route.Get(i).donorPoint, 0); }, 1); });
    compare(fineCubic.front(), cellMeans(b, .25));
    compare(merge.Apply({fineCubic.front()}, 1).front(), coarseCubic);

    // A rejected individual site is invisible to a check of the mean.
    // Only one rank injects it, and every rank must discard the trial.
    const auto badPoint = [](size_t, const auto &route)
    {
        return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                         { return 1; }, [&](size_t i, auto row)
                                         { row[0] = world.rank == 0 && i == 0 ? -1. : 4.; }, 1);
    };
    const auto positive = [](size_t, const double *v)
    { return v[0] > 0; };
    CHECK_FALSE(split.TryApply({parent}, 1, badPoint, {}, positive));
    CHECK(split.TryApply({parent}, 1, {}, {}, positive).has_value());
    const auto labels = R::BuildArrayRows<Row>(b.Cells().NumOwned(), [](size_t)
                                               { return 1; }, [&](size_t i, auto row)
                                               { row[0] = (Row(1) << 57) + (world.rank == 0 && i == 0); }, 1);
    CHECK_THROWS(merge.TransferLabels({labels}, 1));
    const auto identity = Plan::Prepare(C::CartesianTransition<dim>(b, b));
    CHECK(identity.SameSupports());
    CHECK_FALSE(split.SameSupports());
    CHECK_THROWS(split.CopyCompatible(0, parent, 1));
    compare(identity.CopyCompatible(0, children, 1), children);
    compare(identity.Apply({children}, 1).front(), children);
    CHECK_THROWS(identity.Apply({children}, 2));
    std::vector<uint8_t> bits(b.Cells().NumOwned(), 1);
    if (!bits.empty() && world.rank == 0)
        bits[0] = 0;
    const C::CellActivity old(b.Cells(), bits);
    CHECK_THROWS(Plan::Prepare(C::CartesianTransition<dim>(b, a, &old)));
}

TEST_CASE("Cartesian averages reproduce affine fields across remote multi-level refinement and restriction")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckDyadic<2>(order);
        CheckDyadic<3>(order);
    }
}

TEST_CASE("Stationary AMR and separating foregrounds sample the retiring assembly without reading holes")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 5, D::SfcOrdering::Morton);
    G::Cartesian::CartesianRoot<2> root;
    root.origin.fill(-.5);
    root.side = 2;
    auto left = Fixture(world), right = Fixture(world);
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.margins = {{.125, .125}, 1. / 128, 1. / 128, 4096};
    settings.margins.handoff.mode = O::CompetitionMode::Observe;
    settings.margins.handoff.additionalSites = [](const auto &cell)
    { return DNDS::CFV::TransferQuadrature{2, 2}.Sites(cell); };
    settings.margins.handoff.nextGapError = .125;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    std::vector<O::BodyMotion> motion(2);
    std::vector<G::ElementsGeometry::RigidPose> poses;
    for (int i = 0; i < 2; ++i)
    {
        const double sign = i ? 1. : -1.;
        auto &body = motion[i];
        body.referenceRadius = .8;
        body.path.dimension = 2;
        body.path.translation = {sign * .25, 0, 0};
        poses.push_back(G::ElementsGeometry::RigidPose::At(body.path, 1));
        body.path.center = {.5 + sign * .25, .5, 0};
        body.path.translation = {sign * .109375, 0, 0};
        body.path.q1[2] = sign / 256;
    }
    auto first = manager.PrepareInitial(tree, root, {{left.mesh, left.fields}, {right.mesh, right.fields}}, {},
                                        settings, motion, 0, 1, poses);
    const std::vector<std::vector<int32_t>> zones(2, {G::BC_ID_DEFAULT_FAR});
    const auto source = O::ActiveAssembly<2>::Build(first.Commit(false), zones);
    O::BackgroundSizeUpdate size;
    size.backgroundCap = .125;
    size.version = 2;
    size.settings.maximumLevel = 7;
    size.settings.minimumSide = 1. / 64;
    size.settings.balanceRoundLimit = 7;
    size.settings.redistributeRefinement = true;
    auto pending = manager.PrepareNext(motion, 2, size);
    const auto destination = O::ActiveAssembly<2>::Build(pending.Candidate(), zones);
    const O::OversetTransition<2> transition(pending, source, destination, false);
    const auto plan = DNDS::CFV::CellAverageTransferPlan<2>::Prepare(transition);
    const auto &count = plan.Counters();
    const auto total = [&](Row value)
    { return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(value), world.comm); };
    CHECK(total(count.foregroundGains) > 0);
    CHECK(total(count.backgroundGainPieces) > 0);
    CHECK(total(count.restrictions) > 0);
    CHECK(count.closureError < 1.e-12);
    CHECK(plan.MaterialVolumes(0).size() + plan.MaterialVolumes(1).size() == size_t(count.foregroundGains));
    std::vector<std::optional<Array>> state;
    for (const auto *faces : {&*source.Foreground()[0], &*source.Foreground()[1], &source.Background()})
    {
        const auto read = faces->AcquireRead();
        const auto view = read.HostView();
        state.emplace_back(R::BuildArrayRows<double>(view.ownedCells, [](size_t)
                                                     { return 2; }, [&](size_t i, auto row)
                                                     {
            row[0] = view.IsActive(i) ? 4.5 : NAN;
            row[1] = view.IsActive(i) ? -2. : NAN; }, 2));
    }
    const auto out = plan.Apply(state, 2);
    for (size_t d = 0; d < out.size(); ++d)
    {
        const auto read = out[d].Read();
        for (Row row = 0; row < out[d].RowCount(); ++row)
        {
            CHECK(read.View()(row, 0) == doctest::Approx(plan.Active(d)[row] ? 4.5 : 0.));
            CHECK(read.View()(row, 1) == doctest::Approx(plan.Active(d)[row] ? -2. : 0.));
        }
    }
    // Evaluate an affine polynomial in the old donor's *material*
    // coordinates and check every target independently in the shared
    // world frame. Old hole means are still poisoned. Mixed parents
    // combine direct active pieces with samples from a retiring FG.
    const auto &old = source.AssemblyEpoch(), &next = destination.AssemblyEpoch();
    const auto from = old.Motion().Poses(1.), to = next.Motion().Poses(0.);
    const auto mean = [&](const auto &epoch, const auto &frames, size_t d, Row i)
    {
        if (d == 2)
        {
            const auto &mesh = epoch.BackgroundCells().Mesh();
            const C::RootQueryGeometry<2> geometry(mesh.Root(), mesh.Topology().Topology().Height());
            return Affine(geometry.Sample(mesh.Topology().OwnedNode(i), 4));
        }
        const auto xyz = epoch.Snapshots()[d]->cells.at(i).Geometry().Coordinates();
        const G::tPoint centroid = xyz.rowwise().mean();
        return Affine(frames[d].Apply(G::ElementsGeometry::GeometryPoint::FromCoordinates(centroid)).Approximate().value);
    };
    for (size_t d = 0; d < state.size(); ++d)
    {
        auto write = state[d]->Write();
        for (Row i = 0; i < state[d]->RowCount(); ++i)
            if (std::isfinite(write.View()(i, 0)))
                write.View()(i, 0) = mean(old, from, d, i);
    }
    const auto result = plan.Apply(state, 2, [&](size_t d, const auto &route)
                                   { return R::BuildArrayRows<double>(route.Size(), [](size_t)
                                                                      { return 2; }, [&](size_t i, auto row)
                                                                      {
            const auto material = route.Get(i).donorPoint;
            const auto point = d == 2 ? material : from[d].Apply(G::ElementsGeometry::GeometryPoint::FromCoordinates(material)).Approximate().value;
            row[0] = Affine(point);
            row[1] = -2.; }, 2); });
    for (size_t d = 0; d < result.size(); ++d)
    {
        const auto read = result[d].Read();
        for (Row row = 0; row < result[d].RowCount(); ++row)
            CHECK(read.View()(row, 0) == doctest::Approx(plan.Active(d)[row] ? mean(next, to, d, row) : 0.).epsilon(1.e-12));
    }
    CHECK(total(count.mixedParents) > 0);
    pending.Discard();
    CHECK(manager.Current()->Publication() == source.AssemblyEpoch().Publication());
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    world.setWorld();
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int result = context.run();
    MPI_Finalize();
    return result;
}
