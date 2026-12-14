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
