#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/TreeOverset/UnifiedPartition.hpp"
#include "Geom/TreeOverset/NativeMigration.hpp"
#include "Geom/TreeOverset/TreeOversetManager.hpp"
#include "Geom/TreeOverset/ActiveAssembly.hpp"
#include "Geom/TreeOverset/ActiveMeshRead.hpp"
#include "Geom/TreeOverset/OversetTransition.hpp"
#include "Geom/TreeOverset/OversetFaceGeometryPlan.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Interface/BoundaryCondition.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace G = DNDS::Geom;
namespace O = G::TreeOverset;
namespace D = G::DyadicTree;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo world;

struct NativeFixture
{
    DNDS::ssp<G::UnstructuredMesh> mesh;
    O::NativeFieldBundle fields;
};

static NativeFixture WithFields(DNDS::ssp<G::UnstructuredMesh> mesh)
{
    NativeFixture result;
    result.mesh = std::move(mesh);
    const auto ns = result.mesh->Entities(G::EntityKind::Node), cs = result.mesh->Entities(G::EntityKind::Cell);
    R::Array<double> nodal(R::RowLayout::Dense(size_t(ns.NumOwned()), 2, 5));
    R::Array<double> error(R::RowLayout::Dense(size_t(cs.NumOwned()), 1));
    R::Array<double> values(R::RowLayout::Dense(size_t(cs.NumOwned()), 3, 7));
    {
        auto n = nodal.Write(), e = error.Write(), v = values.Write();
        for (DNDS::index row = 0; row < ns.NumOwned(); ++row)
        {
            n.View()(size_t(row), 0) = double(result.mesh->OriginalEntityId(G::EntityKind::Node, row)) / 128;
            n.View()(size_t(row), 1) = .125;
        }
        for (DNDS::index row = 0; row < cs.NumOwned(); ++row)
        {
            const auto id = result.mesh->OriginalEntityId(G::EntityKind::Cell, row);
            e.View()(size_t(row), 0) = .25;
            v.View()(size_t(row), 0) = double(uint64_t(id) >> 32);
            v.View()(size_t(row), 1) = 0x1p32 + double(uint32_t(id));
            v.View()(size_t(row), 2) = 0x1p33;
        }
    }
    result.fields.Add(*result.mesh, "distance", G::EntityKind::Node, std::make_shared<G::EntityField<double>>(ns, nodal));
    result.fields.Add(*result.mesh, "error", G::EntityKind::Cell, std::make_shared<G::EntityField<double>>(cs, error));
    result.fields.Add(*result.mesh, "state", G::EntityKind::Cell, std::make_shared<G::EntityField<double>>(cs, values));
    return result;
}

static NativeFixture Fixture(const DNDS::MPIInfo &mpi, const std::shared_ptr<R::CommunicationContext> &context = {})
{
    // Nodes and exterior faces are independently block distributed. Initial
    // cells all reside on domain rank zero, including with reversed rank order.
    constexpr DNDS::index width = 4, totalNodes = 25, totalCells = 32;
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, totalNodes);
    const auto br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 4 * width);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, mpi.rank == 0 ? totalCells : 0);
    const auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    auto node = [](DNDS::index x, DNDS::index y)
    { return 5 * y + x; };
    auto cones = R::BuildArrayRows<DNDS::index>(size_t(cells.NumOwned()), [](size_t)
                                                { return size_t(3); }, [&](size_t row, auto out)
                                                {
            const auto square = DNDS::index(row)/2, x = square%width, y = square/width;
            out[0] = node(x,y); out[1] = row%2 ? node(x+1,y+1) : node(x+1,y);
            out[2] = row%2 ? node(x,y+1) : node(x+1,y+1); }, 3);
    auto bcones = R::BuildArrayRows<DNDS::index>(size_t(boundaries.NumOwned()), [](size_t)
                                                 { return size_t(2); }, [&](size_t row, auto out)
                                                 {
            const auto global = br.first + DNDS::index(row), side = global/width, k = global%width;
            if (side == 0) { out[0] = node(k,0); out[1] = node(k+1,0); }
            if (side == 1) { out[0] = node(width,k); out[1] = node(width,k+1); }
            if (side == 2) { out[0] = node(width-k,width); out[1] = node(width-k-1,width); }
            if (side == 3) { out[0] = node(0,width-k); out[1] = node(0,width-k-1); } }, 2);
    auto coordinates = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                                 { return size_t(3); }, [&](size_t row, auto out)
                                                 {
            const auto global = nr.first + DNDS::index(row);
            out[0] = .125 + .75*(global%5)/width; out[1] = .125 + .75*(global/5)/width; out[2] = 0; }, 3);
    auto cellInfo = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                                   { return size_t(1); }, [](size_t, auto out)
                                                   { out[0] = G::ElemInfo{G::Elem::Tri3, G::INTERNAL_ZONE}; }, 1);
    auto bndInfo = R::BuildArrayRows<G::ElemInfo>(size_t(boundaries.NumOwned()), [](size_t)
                                                  { return size_t(1); }, [](size_t, auto out)
                                                  { out[0] = G::ElemInfo{G::Elem::Line2, G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 2, cells, nodes, boundaries, cones, bcones, coordinates, cellInfo, bndInfo, {}};
    for (const auto &space : {nodes, cells, boundaries})
        input.ids.emplace(space.Kind(), R::BuildArrayRows<DNDS::index>(size_t(space.NumOwned()), [](size_t)
                                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                                       { out[0] = 100 + space.LocalToGlobal(DNDS::index(row)); }, 1));
    G::NativeMeshBuildOptions options;
    options.communication = context;
    auto state = G::ConstructNativeMesh(std::move(input), options);
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    return WithFields(G::UnstructuredMesh::FromNative(mpi, std::move(state)));
}

static NativeFixture MappedFixture(const DNDS::MPIInfo &mpi)
{
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, 8), br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 6);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, mpi.rank == 0 ? 1 : 0);
    const auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    auto cones = R::BuildArrayRows<DNDS::index>(size_t(cells.NumOwned()), [](size_t)
                                                { return size_t(8); }, [](size_t, auto row)
                                                {for (size_t i=0;i<8;++i) row[i]=DNDS::index(i); }, 8);
    auto bcones = R::BuildArrayRows<DNDS::index>(size_t(boundaries.NumOwned()), [](size_t)
                                                 { return size_t(4); }, [&](size_t row, auto out)
                                                 {
            G::Elem::Element cell{G::Elem::Hex8};
            const std::array<DNDS::index,8> ids{0,1,2,3,4,5,6,7};
            std::array<DNDS::index,4> face{};cell.ExtractFaceNodes(int(br.first+DNDS::index(row)),ids,face);
            std::copy(face.begin(),face.end(),out.begin()); }, 4);
    const auto reference = G::Elem::GetStandardCoord(G::Elem::Hex8);
    auto coordinates = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                                 { return size_t(3); }, [&](size_t row, auto out)
                                                 {
            const auto node=nr.first+DNDS::index(row);
            for (int axis=0;axis<3;++axis) out[size_t(axis)]=.5+.25*reference(axis,node);
            out[0]+=(out[1]-.5)*(out[2]-.5)/8; }, 3);
    auto cellInfo = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                                   { return size_t(1); }, [](size_t, auto out)
                                                   { out[0] = G::ElemInfo{G::Elem::Hex8, G::INTERNAL_ZONE}; }, 1);
    auto bndInfo = R::BuildArrayRows<G::ElemInfo>(size_t(boundaries.NumOwned()), [](size_t)
                                                  { return size_t(1); }, [](size_t, auto out)
                                                  { out[0] = G::ElemInfo{G::Elem::Quad4, G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 3, cells, nodes, boundaries, cones, bcones, coordinates, cellInfo, bndInfo, {}};
    for (const auto &space : {nodes, cells, boundaries})
        input.ids.emplace(space.Kind(), R::BuildArrayRows<DNDS::index>(size_t(space.NumOwned()), [](size_t)
                                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                                       { out[0] = 100 + space.LocalToGlobal(DNDS::index(row)); }, 1));
    auto state = G::ConstructNativeMesh(std::move(input));
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    return WithFields(G::UnstructuredMesh::FromNative(mpi, std::move(state)));
}

static O::ForegroundSnapshot Capture(const NativeFixture &fixture)
{
    return O::ForegroundSnapshot::Capture(*fixture.mesh, 0, *fixture.fields.Get<double>(*fixture.mesh, "distance"),
                                          *fixture.fields.Get<double>(*fixture.mesh, "error"), 1);
}

static void CheckFields(const NativeFixture &fixture)
{
    const auto cells = fixture.mesh->Entities(G::EntityKind::Cell), nodes = fixture.mesh->Entities(G::EntityKind::Node);
    const auto field = fixture.fields.Get<double>(*fixture.mesh, "state"), nodal = fixture.fields.Get<double>(*fixture.mesh, "distance");
    CHECK(field->UntypedValues(cells).Layout().Stride() == 7);
    CHECK(nodal->UntypedValues(nodes).Layout().Stride() == 5);
    const auto values = field->Read(cells), distance = nodal->Read(nodes);
    for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
    {
        const auto id = fixture.mesh->OriginalEntityId(G::EntityKind::Cell, row);
        CHECK(values.View()(size_t(row), 0) == double(id / 4294967296LL));
        CHECK(values.View()(size_t(row), 1) == 4294967296. + double(id % 4294967296LL));
        CHECK(values.View()(size_t(row), 2) == 8589934592.);
    }
    for (DNDS::index row = 0; row < nodes.NumOwned(); ++row)
    {
        CHECK(distance.View()(size_t(row), 0) == double(fixture.mesh->OriginalEntityId(G::EntityKind::Node, row)) / 128);
        CHECK(distance.View()(size_t(row), 1) == .125);
    }
}

TEST_CASE("Partition policy never hides a hard violation behind cadence or a migration budget")
{
    O::PartitionPolicy policy;
    policy.cadence = 10;
    policy.cooldown = 5;
    O::PlacementMetrics current, candidate;
    current.imbalance = .3;
    current.rho = .4;
    candidate.imbalance = .04;
    candidate.rho = .08;
    CHECK(policy.Decide(current, candidate, {1, 2, 3}, 3, 2).action == O::PartitionAction::Repartition);
    policy.maximumMovedEntities = 5;
    CHECK(policy.Decide(current, candidate, {1, 2, 3}, 3, 2).action == O::PartitionAction::Reject);
    policy.hardLoad = policy.hardLocality = false;
    const auto soft = policy.Decide(current, candidate, {1, 2, 3}, 3, 2);
    CHECK(soft.action == O::PartitionAction::Retain);
    CHECK(soft.degraded);
    CHECK(soft.reason == O::PartitionReason::DeferredSoftTarget);
    policy = {};
    candidate.imbalance = .2;
    CHECK(policy.Decide(current, candidate, {}, 1).reason == O::PartitionReason::CandidateMissesHardTarget);
    CHECK_THROWS(policy.Decide(current, candidate, {}, 1, 2));
    policy.cadence = 0;
    CHECK_THROWS(policy.Validate());
}

static O::MaterialCell AnchorQuad(DNDS::index id, double x, double y)
{
    constexpr double r = 1. / 16;
    O::MaterialCell cell;
    cell.persistentId = id;
    cell.type = G::Elem::Quad4;
    cell.coordinates = {x - r, y - r, 0, x + r, y - r, 0, x + r, y + r, 0, x - r, y + r, 0};
    return cell;
}

TEST_CASE("Unified partition anchors use continuous node means and only true SFC ties")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    auto corner = AnchorQuad(1, .5, .75), solid = AnchorQuad(4, .875, .875);
    corner.role = solid.role = O::MaterialRole::Solid;
    auto nearFace = AnchorQuad(2, .5, .125);
    // The exact mean lies 1/4 ulp above .5 even though rounding it to double gives .5.
    nearFace.coordinates[3] = std::nextafter(nearFace.coordinates[3], 1.);
    std::vector<O::MaterialCell> cells;
    for (const auto &cell : {AnchorQuad(0, .375, .375), corner, nearFace, AnchorQuad(3, .75, .375), solid})
        if (cell.persistentId % world.size == world.rank)
            cells.push_back(cell);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (unsigned height : {2u, 8u})
        {
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, height, 2, order);
            const auto assembly = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(tree, {}, cells, {0}, 1), {{0}});
            const auto proposal = O::UnifiedPartition<2>::Prepare(assembly);
            const D::SfcPartition directory(proposal.Cuts(), tree.Topology().RootEnd());
            // Enumerate the geometrically incident level-two leaves independently of overlay hits.
            const auto code = [&](unsigned x, unsigned y)
            {
                const unsigned side = 1u << (height - 2);
                return tree.Codec().Interval({{x * side, y * side}, 2}).begin;
            };
            const std::array<uint64_t, 5> expected{code(1, 1), std::min({code(1, 2), code(2, 2), code(1, 3), code(2, 3)}),
                                                   code(2, 0), std::min(code(2, 1), code(3, 1)), code(3, 3)};
            for (size_t row = 0; row < cells.size(); ++row)
            {
                const auto anchor = expected.at(size_t(cells[row].persistentId));
                CHECK(proposal.OwnedAnchorCodes().at(row) == anchor);
                CHECK(proposal.OwnedTargetRanks().at(row) == directory.Owner(anchor));
            }
        }
}

TEST_CASE("Unified partition resolves a posed hanging-node tie in a rotated Cartesian root")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    G::Cartesian::CartesianRoot<2> root;
    root.origin = {2, 0};
    root.axes = {{{0, -1}, {1, 0}}};
    root.side = 2;
    G::ElementsGeometry::RigidCayleyPath path;
    path.dimension = 2;
    path.translation[1] = -.5;
    const auto pose = G::ElementsGeometry::RigidPose::At(path, 1);
    std::vector<O::MaterialCell> cells;
    if (world.rank == world.size - 1)
        cells.push_back(AnchorQuad(0, 1.5, 1.5));
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 1, order);
        const auto lowerLeft = tree.Topology().Child(tree.Topology().Root(), 0);
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            refine[size_t(row)] = tree.OwnedNode(row) == lowerLeft;
        tree = tree.RefineOwned(refine);
        const auto overlay = O::SpatialOverlay<2>::Build(tree, root, cells, {0}, 1, {pose});
        const auto proposal = O::UnifiedPartition<2>::Prepare(O::Assembly<2>::Prepare(overlay, {{0}}));
        // Posed world mean (1.5, 1) maps to (.5, .25), touching two fine leaves and one coarse leaf.
        const auto &topology = tree.Topology();
        const auto code = [&](const auto &key)
        { return tree.Codec().Interval(key).begin; };
        const auto expected = std::min({code(topology.Child(lowerLeft, 1)), code(topology.Child(lowerLeft, 3)),
                                        code(topology.Child(topology.Root(), 1))});
        if (!cells.empty())
            CHECK(proposal.OwnedAnchorCodes().at(0) == expected);
    }
}

TEST_CASE("Unified partition anchors a tetrahedron by node mean across an octree corner")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 2, 2, D::SfcOrdering::Hilbert);
    std::vector<O::MaterialCell> cells;
    if (world.rank == 0)
    {
        // Each component of the mean is 31/64, while the AABB center is at 34/64.
        constexpr double lo = 7. / 16, hi = 10. / 16;
        O::MaterialCell tet;
        tet.type = G::Elem::Tet4;
        tet.persistentId = 0;
        tet.coordinates = {lo, lo, lo, hi, lo, lo, lo, hi, lo, lo, lo, hi};
        cells.push_back(tet);
    }
    const auto assembly = O::Assembly<3>::Prepare(O::SpatialOverlay<3>::Build(tree, {}, cells, {0}, 1), {{0}});
    const auto proposal = O::UnifiedPartition<3>::Prepare(assembly);
    if (!cells.empty())
        CHECK(proposal.OwnedAnchorCodes().at(0) == tree.Codec().Interval({{1, 1, 1}, 2}).begin);
}

TEST_CASE("Unified curve proposal predicts actual native mesh and field redistribution")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto fixture = Fixture(world);
        const auto snapshot = Capture(fixture);
        const auto context = R::CommunicationContext::Duplicate(world.comm);
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 4, order);
        const O::AssemblyMargins margins{{1. / 256, 1. / 256}, 1. / 512, 1. / 256, 4096};
        auto material = snapshot.cells;
        if (world.rank == world.size - 1)
            for (int part = 0; part < 2; ++part)
            {
                O::MaterialCell solid;
                solid.body = 1;
                solid.role = O::MaterialRole::Solid;
                solid.type = G::Elem::Tri3;
                solid.persistentId = 999 + part;
                const G::tPoint a{.90625, .40625, 0}, b{.953125, .40625, 0}, c{.953125, .453125, 0}, d{.90625, .453125, 0};
                const std::array<G::tPoint, 3> points{a, part ? c : b, part ? d : c};
                for (size_t j = 0; j < 3; ++j)
                    for (size_t k = 0; k < 3; ++k)
                        solid.coordinates[3 * j + k] = points[j][k];
                material.push_back(solid);
            }
        const std::vector<double> padding{margins.SupportRadius(0), margins.SupportRadius(1)};
        const auto initial = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(tree, {}, material, padding, 1), margins);
        // Independent small test oracle only. Nearby foreign solid reservation
        // can legitimately remove FG cells; repartition must preserve each ID's
        // decision, rather than make every FG cell active.
        std::array<int, 32> initialActivity{};
        {
            const auto read = initial.ReadForegroundActive();
            for (size_t row = 0; row < snapshot.cells.size(); ++row)
                initialActivity[size_t(snapshot.cells[row].persistentId - 100)] = read.View()(row, 0);
        }
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(initialActivity, world.comm);
        const auto proposal = O::UnifiedPartition<2>::Prepare(initial);
        const O::PartitionWeights weights;
        const auto activeFG = weights.foregroundBase + weights.foregroundActive;
        const auto activeBG = weights.backgroundBase + weights.backgroundActive;
        CHECK(activeBG == .75 * activeFG);
        CHECK(weights.backgroundBase / activeBG == weights.foregroundBase / activeFG);
        int nActiveBG = 0;
        {
            const auto bg = initial.ReadBackgroundActive();
            for (size_t row = 0; row < size_t(tree.OwnedCount()); ++row)
                nActiveBG += bg.View()(row, 0);
        }
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(DNDS::MPI::ContiguousView<int>{&nActiveBG, 1}, world.comm);
        const auto nActiveFG = std::accumulate(initialActivity.begin(), initialActivity.end(), 0);
        const auto &placement = proposal.Current();
        const auto measuredOnly = O::UnifiedPartition<2>::Prepare(proposal.Source(), weights, true, D::CutRule::NearestPrefix,
                                                                  [](const auto &)
                                                                  { return false; });
        CHECK_FALSE(measuredOnly.HasCandidate());
        CHECK_THROWS(measuredOnly.Candidate());
        CHECK_THROWS(measuredOnly.Migration());
        CHECK_THROWS(measuredOnly.LeafWeights());
        CHECK_THROWS(O::NativeForegroundTargets(measuredOnly, snapshot));
        CHECK(measuredOnly.Current().rankWork == placement.rankWork);
        CHECK(measuredOnly.Current().rho == placement.rho);
        CHECK(measuredOnly.Current().rhoAnchor == placement.rhoAnchor);
        CHECK(measuredOnly.Counters().anchorWeights.issuedRows == 0);
        CHECK(measuredOnly.Counters().candidateSeconds == 0);
        CHECK(measuredOnly.Cuts().empty());
        const auto expected = nActiveFG * activeFG + (32 - nActiveFG) * weights.foregroundBase +
                              nActiveBG * activeBG + (256 - nActiveBG) * weights.backgroundBase +
                              2 * weights.solidBase + placement.foregroundIncidences * weights.foregroundIncidence +
                              placement.solidIncidences * weights.solidIncidence;
        CHECK(std::accumulate(placement.rankWork.begin(), placement.rankWork.end(), 0.) == expected);
        const auto uniform = O::UnifiedPartition<2>::Prepare(initial, {1, 0, 1, 0, 1, 0, 0}, false);
        const auto &counts = uniform.Current().rankWork;
        CHECK(std::accumulate(counts.begin(), counts.end(), 0.) == 256 + 32 + 2);
        O::PartitionPolicy policy;
        policy.hardLoad = policy.hardLocality = false;
        CHECK(proposal.Decide(policy, 0, {}, true).action == O::PartitionAction::Repartition);
        const auto targets = O::NativeForegroundTargets(proposal, snapshot);
        const auto sourcePublication = fixture.mesh->CurrentNativeState();
        auto migrated = O::PrepareNativeMigration(context, 0, fixture.mesh, fixture.fields, targets);
        CHECK(fixture.mesh->CurrentNativeState() == sourcePublication);
        CHECK(migrated.movedCells == proposal.Migration().foreground);
        CheckFields(fixture);
        NativeFixture next{migrated.mesh, std::move(migrated.fields)};
        CheckFields(next);
        const auto nextSnapshot = Capture(next);
        auto nextMaterial = nextSnapshot.cells;
        const auto nextSolid = proposal.MigrateSolid();
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(nextSolid.size()), world.comm) == 2);
        for (const auto &cell : nextSolid)
        {
            CHECK(cell.body == 1);
            CHECK(cell.persistentId >= 999);
            CHECK(cell.persistentId <= 1000);
        }
        nextMaterial.insert(nextMaterial.end(), nextSolid.begin(), nextSolid.end());
        std::optional<R::RowTransferPlan> route;
        const auto nextTree = tree.Repartition(proposal.Cuts(), &route);
        const auto rebuilt = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(nextTree, {}, nextMaterial, padding, 2), margins);
        const auto measured = O::UnifiedPartition<2>::Prepare(rebuilt, {}, false);
        CHECK(measured.Current().rankWork == proposal.Candidate().rankWork);
        CHECK(measured.Current().foregroundIncidences == proposal.Current().foregroundIncidences);
        CHECK(measured.Current().remoteForegroundIncidences == proposal.Candidate().remoteForegroundIncidences);
        CHECK(measured.Current().rho == measured.Current().rhoAnchor);
        CHECK(measured.Current().solidIncidences > 0);
        CHECK(measured.Current().solidIncidences == proposal.Current().solidIncidences);
        CHECK_THROWS(proposal.ValidateFor(rebuilt));
        const auto fg = rebuilt.ReadForegroundActive();
        for (size_t row = 0; row < nextSnapshot.cells.size(); ++row)
            CHECK(fg.View()(row, 0) == initialActivity[size_t(nextSnapshot.cells[row].persistentId - 100)]);
        if (route)
        {
            R::Array<uint8_t> old = R::BuildArrayRows<uint8_t>(size_t(tree.OwnedCount()), [](size_t)
                                                               { return size_t(1); }, [&](size_t row, auto out)
                                                               {const auto r = initial.ReadBackgroundActive();out[0]=r.View()(row,0); }, 1);
            R::PayloadPlan payload(*route, old.Layout(), R::ElementSchema::Arithmetic<uint8_t>());
            R::Array<uint8_t> moved(payload.DestinationLayout());
            auto binding = payload.Bind(old, moved);
            auto op = binding.Begin();
            op.Wait();
            const auto a = moved.Read(), b = rebuilt.ReadBackgroundActive();
            for (size_t row = 0; row < size_t(nextTree.OwnedCount()); ++row)
                CHECK(a.View()(row, 0) == b.View()(row, 0));
        }
    }
}

TEST_CASE("Native FG migration handles reversed subcommunicators and coherent rejection without source publication")
{
    const bool member = world.size == 1 || world.rank < world.size - 1;
    MPI_Comm domain = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, world.size - world.rank, &domain);
    {
        const auto coupling = R::CommunicationContext::Duplicate(world.comm);
        NativeFixture fixture;
        if (member)
            fixture = Fixture(DNDS::MPIInfo(domain));
        std::vector<int> targets;
        if (member)
            targets.assign(size_t(fixture.mesh->NumCell()), 0);
        const auto source = member ? fixture.mesh->CurrentNativeState() : nullptr;
        const auto moved = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
        if (member)
        {
            CHECK(moved.domainToCoupling.front() == (world.size == 1 ? 0 : world.size - 2));
            CheckFields({moved.mesh, moved.fields});
            CheckFields(fixture);
            CHECK(fixture.mesh->CurrentNativeState() == source);
        }
        else
            CHECK_FALSE(moved.mesh);
        CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets,
                                               [&](const char *phase)
                                               { if(member && fixture.mesh->mpi.rank==0 && std::string(phase)=="reordered")
                DNDS_check_throw_info(false,"injected failure after private reorder"); }));
        if (member)
        {
            CHECK(fixture.mesh->CurrentNativeState() == source);
            CheckFields(fixture);
        }
        const auto retry = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
        if (member)
            CheckFields({retry.mesh, retry.fields});
        if (world.size > 1)
        {
            for (auto &rank : targets)
                rank = world.size - 1;
            CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets));
        }
    }
    if (domain != MPI_COMM_NULL)
        MPI_Comm_free(&domain);
}

TEST_CASE("Singleton FG failure reaches absent coupling ranks for any exception type")
{
    MPI_Comm domain = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, world.rank == 0 ? 0 : MPI_UNDEFINED, world.rank, &domain);
    {
        const auto coupling = R::CommunicationContext::Duplicate(world.comm);
        NativeFixture fixture;
        std::vector<int> targets;
        if (world.rank == 0)
        {
            fixture = Fixture(DNDS::MPIInfo(domain));
            targets.assign(size_t(fixture.mesh->NumCell()), 0);
        }
        const auto source = fixture.mesh ? fixture.mesh->CurrentNativeState() : nullptr;
        for (bool standard : {true, false})
        {
            bool injected = false;
            const auto checkpoint = [&](const char *phase)
            {
                if (std::string(phase) == "reordered")
                {
                    injected = true;
                    if (standard)
                        throw std::runtime_error("");
                    struct NonstandardFailure
                    {
                    };
                    throw NonstandardFailure{};
                }
            };
            CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets, checkpoint));
            CHECK(injected == (world.rank == 0));
            const auto retry = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
            if (fixture.mesh)
            {
                CHECK(fixture.mesh->CurrentNativeState() == source);
                CheckFields(fixture);
                CheckFields({retry.mesh, retry.fields});
            }
            else
                CHECK_FALSE(retry.mesh);
        }
    }
    if (domain != MPI_COMM_NULL)
        MPI_Comm_free(&domain);
}

TEST_CASE("Pending publication agrees on manager, preparation, operation and consumer mode")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    O::TreeOversetManager<2> manager(context), other(context);
    // NativeMeshTransition starts concurrent payloads at tag one. A
    // coupling context may also own the foreground mesh's row transfers.
    CHECK_NOTHROW(context->Reserve(1));
    CHECK_NOTHROW(context->Reserve(2));
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    const auto source = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1).Commit(false);
    const auto otherSource = other.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1).Commit(false);
    auto first = manager.PrepareNext({}, 2);
    auto second = manager.PrepareNext({}, 2);
    auto later = manager.PrepareNext({}, 3);
    auto independent = other.PrepareNext({}, 2);
    const auto token = std::make_shared<const int>(42);
    int reads = 0;
    const auto validate = [&]
    {
        const auto current = manager.Current();
        DNDS_check_throw_info(current && current->Publication() == source.Publication(), "invalid source during consumer validation");
        ++reads;
    };
    if (world.size > 1)
    {
        CHECK_THROWS((world.rank ? later : first).Commit(false));
        CHECK_THROWS((world.rank ? second : first).Commit(false));
        CHECK_THROWS((world.rank ? independent : first).Commit(false));
        CHECK_THROWS(O::ActiveAssembly<2>::Build((world.rank ? second : first).Candidate(), {}));
        CHECK_THROWS(O::ActiveAssembly<2>::Build((world.rank ? independent : first).Candidate(), {}));
        if (world.rank)
            CHECK_THROWS(first.Commit(false));
        else
            CHECK_THROWS(O::ActiveAssembly<2>::Build(first.Candidate(), {}));
        CHECK_THROWS((world.rank ? second : first).AttachConsumer(token, validate));
        CHECK_THROWS((world.rank ? second : first).Discard());
        if (world.rank)
            CHECK_THROWS(first.Discard());
        else
            CHECK_THROWS(first.AttachConsumer(token, validate));
        if (world.rank)
            CHECK_THROWS(first.Commit(false));
        else
            CHECK_THROWS(first.Discard());
        CHECK(reads == 0);
    }
    CHECK(manager.Current()->Publication() == source.Publication());
    CHECK(other.Current()->Publication() == otherSource.Publication());
    CHECK_NOTHROW(O::ActiveAssembly<2>::Build(first.Candidate(), {}));
    first.AttachConsumer(token, validate);
    if (world.size > 1)
        CHECK_THROWS(first.Commit(world.rank == 0));
    CHECK(reads == 1);
    const auto committed = first.Commit();
    CHECK(reads == 2);
    CHECK(committed.Motion().EndTimeId() == 2);
    CHECK(committed.Consumer() == token);
    CHECK_THROWS(second.Commit(false));
    second.Discard();
    later.Discard();
    CHECK(independent.Commit(false).Id() == 1);
}

TEST_CASE("Epoch publication always votes even with optional transport preflight disabled")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm, false);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    auto pending = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1);
    bool ready = true;
    pending.AttachConsumer(std::make_shared<const int>(1), [&]
                           { DNDS_check_throw_info(ready, "consumer rejected publication"); });
    ready = world.rank != 0;
    CHECK_THROWS(pending.Commit());
    CHECK_FALSE(manager.Current());
    ready = true;
    CHECK(pending.Commit().Id() == 0);
}

TEST_CASE("Overset manager commits one complete epoch and rejects stale or failed prepared state")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 4, D::SfcOrdering::Hilbert);
    auto fixture = Fixture(world, context);
    {
        const auto access = G::MeshFacade(fixture.mesh).AcquireRead();
        const auto view = access.HostView();
        CHECK(view.Dimension() == 2);
        for (DNDS::index row = 0; row < view.NumOwned(); ++row)
        {
            CHECK(view.CellType(row) == G::Elem::Tri3);
            CHECK(view.CellMap(row, {.25, .25, 0}).measure > 0);
            for (auto face : view.CellFaces(row))
            {
                CHECK(view.FaceType(face) == G::Elem::Line2);
                CHECK(view.FaceMap(face, G::tPoint::Zero()).normal.norm() == doctest::Approx(1.));
            }
        }
    }
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.backgroundZones = {11, 12, 13, 14};
    settings.margins = {{1. / 64}, 1. / 512, 1. / 256, 4096};
    // Small indivisible fixture bundles need a looser load target than the
    // large-demo preset. The policy's exact 10%/20% logic is tested separately.
    settings.partition.loadTolerance = .5;
    settings.partition.localityTolerance = 1;
    O::BodyMotion motion;
    motion.path.dimension = 2;
    motion.path.center = {.5, .5, 0};
    motion.referenceRadius = .6;
    motion.path.translation = {1. / 512, 0, 0};
    auto initial = manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1);
    CHECK_FALSE(manager.Current());
    CHECK_THROWS(initial.Commit()); // explicit consumer contract
    auto token = std::make_shared<const int>(42);
    initial.AttachConsumer(token, [] {});
    const auto epoch = initial.Commit();
    REQUIRE(manager.Current());
    CHECK(manager.Current()->Publication() == epoch.Publication());
    CHECK(epoch.Consumer() == token);
    CheckFields({epoch.Foreground()[0].mesh, epoch.Foreground()[0].fields});
    CheckFields(fixture);
    CHECK(epoch.Placement().imbalance <= .5);
    CHECK_FALSE(epoch.Counters().partitionPasses.back().candidateBuilt);
    CHECK(epoch.Counters().partitionPasses.back().anchorWeights.issuedRows == 0);
    CHECK(epoch.Masks().Margins().displacement[0] == 1. / 64);
    {
        const auto active = O::ActiveAssembly<2>::Build(epoch, {{G::BC_ID_DEFAULT_FAR}});
        CHECK_NOTHROW(active.Validate());
        const O::ActiveMeshRead<2> start(active, 0, 0, 1), end(active, 0, 1, 2), bg(active, 1, .5, 3);
        CHECK_THROWS(start.ValidateFor(active, 0, 1, 1));
        const auto a = start.HostView(), b = end.HostView(), background = bg.HostView();
        for (DNDS::index i = 0; i < a.active.owned.RowCount(); ++i)
        {
            const auto row = a.active.owned(i, 0);
            const G::tPoint xi{.25, .25, 0};
            const auto before = a.CellMap(row, xi), after = b.CellMap(row, xi);
            CHECK(after.point[0] - before.point[0] == doctest::Approx(1. / 512));
            CHECK(before.measure == after.measure);
        }
        for (DNDS::index i = 0; i < background.material.NumOwned(); ++i)
            if (background.active.IsActive(i))
                for (auto incidence : background.active.CellFaces(i))
                {
                    const auto point = background.FaceMap(i, incidence.slot, G::tPoint::Zero());
                    const auto center = background.CellMap(i, G::tPoint::Zero());
                    CHECK(point.normal.dot(point.point - center.point) > 0);
                }
        REQUIRE(active.Foreground()[0]);
        const auto &fg = *active.Foreground()[0];
        const auto count = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(fg.NumActiveOwned()), world.comm);
        const auto receivers = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(fg.NumReceivers()), world.comm);
        CHECK(count == 32);     // isolated FG remains intact, including its far ring
        CHECK(receivers == 16); // one receiver per original exterior edge
        const auto read = fg.AcquireRead();
        const auto view = read.HostView();
        for (DNDS::index row = 0; row < fg.NumReceivers(); ++row)
            CHECK(view.receivers(row, 0).incidence.kind == O::ActiveFaceKind::OversetFar);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(active.Background().NumReceivers()), world.comm) > 0);
        const auto layout = O::FaceSamplingLayout<2>::Build(active, 17);
        const auto sampleCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(layout.Samples().size()), world.comm);
        CHECK(sampleCount == 56); // 16 FG edges and 40 BG edges around the padded hole
        for (const double lambda : {0., .5, 1.})
        {
            const auto geometry = O::OversetFaceGeometryPlan<2>::Prepare(layout, lambda, 100 + uint64_t(2 * lambda));
            CHECK_NOTHROW(geometry.ValidateFor(layout, lambda, 100 + uint64_t(2 * lambda)));
            CHECK_THROWS(geometry.ValidateFor(layout, lambda, 999));
            const auto &donors = geometry.Donors();
            CHECK(donors.Locations().size() == layout.Samples().size());
            CHECK(donors.Counters().solidQueries == 0);
            CHECK(donors.Counters().fluidQueries == layout.Samples().size());
            for (size_t row = 0; row < layout.Samples().size(); ++row)
            {
                const auto &sample = layout.Samples()[row];
                const auto &match = donors.Locations()[row];
                CHECK_FALSE(match.solid);
                CHECK(match.donorDomain == 1 - sample.domain);
                CHECK(match.match.coordinateError.value() >= 0);
                CHECK(match.match.coordinateError.value() < 1e-14);
                CHECK(match.match.queryId == DNDS::index(row));
            }
            CHECK(donors.Routes().size() == 2);
            const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(donors.Counters().sentBytes, world.comm);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(donors.Counters().receivedBytes, world.comm);
            CHECK(sent == received);
        }
        CHECK_THROWS(O::FaceSamplingLayout<2>::Build(active, 18, [](auto, const auto &, auto)
                                                     { return std::vector<O::FacialSamplePoint>{}; }));
        std::vector<O::VolumeQuery> missing;
        if (world.rank == 0)
            missing.push_back({0, 1, G::ElementsGeometry::GeometryPoint::FromCoordinates({0, 0, 0})});
        CHECK_THROWS(O::VolumeDonorPlan<2>::Prepare(active, std::move(missing), 0, 100, 19));
    }
    CHECK_THROWS(initial.Commit(false));
    CHECK_THROWS(manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1));

    CHECK_THROWS(manager.PrepareNext({motion}, 2, {}, {}, [&](const char *phase)
                                     {
        if (world.rank == 0 && std::string(phase) == "migrated")
            DNDS_check_throw_info(false,"injected failure after private overset preparation"); }));
    CHECK(manager.Current()->Publication() == epoch.Publication());
    auto first = manager.PrepareNext({motion}, 2);
    auto stale = manager.PrepareNext({motion}, 2);
    const auto next = first.Commit(false);
    CHECK(next.Id() == 1);
    CHECK(next.Motion().BeginTimeId() == 1);
    CHECK(next.Motion().EndTimeId() == 2);
    CHECK(next.BackgroundCells().Cells().SameOrder(epoch.BackgroundCells().Cells()));
    CHECK(next.Masks().Overlay().Poses()[0].CanonicalEncoding() == epoch.Motion().Poses(1)[0].CanonicalEncoding());
    CHECK_THROWS(stale.Commit(false));
    stale.Discard();
    epoch.Validate(); // retained old epoch remains usable
    CHECK(epoch.Motion().EndTimeId() == 1);
    CheckFields({next.Foreground()[0].mesh, next.Foreground()[0].fields});

    auto changed = manager.PrepareNext({motion}, 3);
    const auto &fg = next.Foreground()[0];
    const auto cells = fg.mesh->Entities(G::EntityKind::Cell);
    auto state = fg.fields.Get<double>(*fg.mesh, "state");
    if (cells.NumOwned())
    {
        auto write = state->Write(cells);
        write.View()(0, 0) += 1;
    }
    CHECK_THROWS(changed.Commit(false));
    changed.Discard();
    CHECK(manager.Current()->Publication() == next.Publication());
    if (cells.NumOwned())
    {
        auto write = state->Write(cells);
        write.View()(0, 0) -= 1;
    }
    // A same-layout replacement can leave the registered slot and all of
    // its versions intact. The live field wrapper must still be checked.
    const auto original = *state;
    for (bool moveOut : {false, true})
    {
        auto rebound = manager.PrepareNext({motion}, 3);
        if (world.rank == 0)
        {
            if (moveOut)
            {
                auto detached = std::move(*state);
                detached.Validate(cells);
            }
            else
                *state = G::EntityField<double>(cells, R::Array<double>(R::RowLayout::Dense(size_t(cells.NumOwned()), 3, 7)));
        }
        CHECK_THROWS(rebound.Commit(false));
        CHECK(manager.Current()->Publication() == next.Publication());
        if (world.rank == 0)
            *state = original;
        rebound.Discard();
    }
    auto mutated = manager.PrepareNext({motion}, 3);
    bool alter = false;
    mutated.AttachConsumer(token, [&]
                           {
        if (alter && world.rank == 0)
            *state = state->ForkHostSlot(cells); });
    alter = true;
    CHECK_THROWS(mutated.Commit());
    CHECK(manager.Current()->Publication() == next.Publication());
    if (world.rank == 0)
        *state = original;
    mutated.Discard();
    auto badConsumer = manager.PrepareNext({motion}, 3);
    bool allowed = true;
    badConsumer.AttachConsumer(token, [&]
                               { DNDS_check_throw_info(allowed || world.rank != 0, "consumer changed before commit"); });
    allowed = false;
    CHECK_THROWS(badConsumer.Commit());
    badConsumer.Discard();
    CHECK(manager.Current()->Publication() == next.Publication());

    O::BackgroundSizeUpdate size;
    size.backgroundCap = 1. / 32;
    size.version = 2;
    size.settings.maximumLevel = 7;
    size.settings.minimumSide = 1. / 128;
    size.settings.balanceRoundLimit = 7;
    size.settings.redistributeRefinement = true;
    const auto requests = std::vector<G::Cartesian::LeafRequest>(next.BackgroundCells().Cells().NumOwned(), {5});
    size.requests.emplace(epoch.BackgroundCells(), size.version, requests, epoch.Publication());
    CHECK_THROWS(manager.PrepareNext({motion}, 3, size));
    size.requests.emplace(next.BackgroundCells(), size.version, requests, next.Publication());
    size.backgroundCap = 1;
    auto adapted = manager.PrepareNext({motion}, 3, size);
    const auto previous = O::ActiveAssembly<2>::Build(next, {{G::BC_ID_DEFAULT_FAR}});
    const auto candidate = O::ActiveAssembly<2>::Build(adapted.Candidate(), {{G::BC_ID_DEFAULT_FAR}});
    const O::OversetTransition<2> transition(adapted, previous, candidate);
    transition.ValidateFor(adapted);
    CHECK(transition.Foreground()[0].gained.empty());
    CHECK(transition.Foreground()[0].lost.empty());
    CHECK(transition.CenterSupport().Queries().size() == transition.Background().Forward().GainedSlots().size());
    CHECK_FALSE(transition.Background().Forward().Route().HasCollisions());
    const auto final = adapted.Commit(false);
    CHECK_THROWS(transition.ValidateFor(adapted));
    CHECK(final.Background().BoundaryZones() == epoch.Background().BoundaryZones());
    CHECK(final.Background().BoundaryZones()[3] == 14);
    CHECK(final.Counters().size.tree.refinementRounds > 0);
    const auto oldCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(next.Background().Topology().OwnedCount()), world.comm);
    const auto newCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(final.Background().Topology().OwnedCount()), world.comm);
    CHECK(newCount > oldCount);
    CHECK_FALSE(final.BackgroundCells().Cells().SameOrder(next.BackgroundCells().Cells()));
    CHECK_NOTHROW(next.BackgroundCells().ValidateFor(next.Background()));
    CheckFields({final.Foreground()[0].mesh, final.Foreground()[0].fields});

    // Coarsening creates previously inactive overlaps on the destination.
    // Resolve their exact centers through the source, before committing.
    size.requests.reset();
    size.backgroundCap = .5;
    ++size.version;
    auto policy = settings.partition;
    policy.loadEnabled = policy.localityEnabled = false;
    auto coarse = manager.PrepareNext({motion}, 4, size, policy);
    const auto target = O::ActiveAssembly<2>::Build(coarse.Candidate(), {{G::BC_ID_DEFAULT_FAR}});
    const O::OversetTransition<2> merge(coarse, candidate, target);
    const auto &support = merge.CenterSupport();
    const auto gainCount = uint64_t(merge.Background().Forward().GainedSlots().size());
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(gainCount, world.comm) > 0);
    CHECK(support.Counters().fluidQueries == gainCount);
    for (const auto &location : support.Locations())
        CHECK(location.donorDomain == 0);
    coarse.Discard();
    CHECK(manager.Current()->Publication() == final.Publication());
}

static void CheckSeparatingForegrounds(O::CompetitionMode mode)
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
    settings.margins.handoff.mode = mode;
    if (mode != O::CompetitionMode::Disabled)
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
    auto pending = manager.PrepareNext(motion, 2);
    const auto destination = O::ActiveAssembly<2>::Build(pending.Candidate(), zones);
    const O::OversetTransition<2> transition(pending, source, destination);
    uint64_t gains = 0;
    for (size_t body = 0; body < 2; ++body)
    {
        const auto &change = transition.Foreground()[body];
        const auto before = source.Foreground()[body]->AcquireRead();
        const auto after = destination.Foreground()[body]->AcquireRead();
        const auto &snapshot = *destination.AssemblyEpoch().Snapshots()[body];
        for (size_t row = 0; row < snapshot.cells.size(); ++row)
        {
            const bool oldActive = before.HostView().IsActive(row);
            const bool newActive = after.HostView().IsActive(row);
            CHECK(std::binary_search(change.gained.begin(), change.gained.end(), DNDS::index(row)) == (newActive && !oldActive));
            CHECK(std::binary_search(change.lost.begin(), change.lost.end(), DNDS::index(row)) == (oldActive && !newActive));
        }
        gains += change.gained.size();
        const O::ActiveMeshRead<2> end(source, body, 1, 1), start(destination, body, 0, 2);
        CHECK(end.HostView().rotation.isApprox(start.HostView().rotation));
        CHECK_FALSE(end.HostView().rotation.isIdentity());
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(gains, world.comm) > 0);
    const auto &counters = pending.Candidate().Masks().Counters().handoff;
    CHECK(counters.proposedForeground == (mode == O::CompetitionMode::Disabled ? 0 : gains));
    CHECK(counters.gainSites == 4 * counters.proposedForeground);
    CHECK(counters.deferredForeground == 0);
    if (mode != O::CompetitionMode::Disabled)
    {
        // Cross-check the lightweight old-mask lookup against the full
        // distributed volume donor plan at the shared endpoint.
        std::vector<O::VolumeQuery> queries;
        const auto &epoch = destination.AssemblyEpoch();
        const auto posesAtStart = epoch.Motion().Poses(0);
        for (uint32_t body = 0; body < 2; ++body)
            for (auto row : transition.Foreground()[body].gained)
                for (const auto &point : O::GainSites(epoch.Snapshots()[body]->cells.at(row), settings.margins.handoff))
                    queries.push_back({DNDS::index(queries.size()), body, posesAtStart[body].Apply(point)});
        const auto support = transition.PrepareSupport(std::move(queries), 17);
        CHECK(support.Counters().fluidQueries == counters.gainSites);
        for (const auto &location : support.Locations())
            CHECK(location.donorDomain == 2);
    }
    const auto &locations = transition.CenterSupport().Locations();
    REQUIRE(locations.size() >= gains);
    for (size_t row = 0; row < gains; ++row)
        CHECK(locations[row].donorDomain == 2);
    pending.Commit(false);
}

TEST_CASE("Separating foregrounds recover material rows through the old background")
{
    CheckSeparatingForegrounds(O::CompetitionMode::Disabled);
    CheckSeparatingForegrounds(O::CompetitionMode::Observe);
    CheckSeparatingForegrounds(O::CompetitionMode::Suppress);
}

TEST_CASE("Shared 3D overset checks edge balance and promotes face-only adaptation before assembly")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    auto tree = D::DistributedDyadicTree<3>::Uniform(context, 4, 1, D::SfcOrdering::Morton);
    // Keep the low octant coarse. A refined descendant in the diagonally
    // opposite XY quadrant meets it along an edge, with a level jump of two.
    for (unsigned step = 0; step < 2; ++step)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            const auto &[x, y, z] = key.anchor;
            flags[size_t(row)] = step ? key.level == 2 && x == 8 && y == 8 && z == 0 : (x || y) && z == 0;
        }
        tree = tree.RefineOwned(flags);
    }
    CHECK(tree.IsBalanced(D::BalanceMode::Face));
    CHECK_FALSE(tree.IsBalanced(D::BalanceMode::FaceEdge));
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::TreeOversetManager<3> manager(context);
    CHECK_THROWS(manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1));
    CHECK_FALSE(manager.Current().has_value());
    O::BackgroundSizeUpdate sizing;
    sizing.settings.minimumSide = 1. / 8;
    sizing.settings.maximumLevel = 3;
    sizing.settings.allowCoarsening = false;
    sizing.settings.balanceRoundLimit = 4;
    auto first = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1, {}, sizing);
    const auto epoch = first.Commit(false);
    CHECK(epoch.Counters().size.tree.balance.mode == D::BalanceMode::FaceEdge);
    CHECK(epoch.Masks().Overlay().Tree().IsBalanced(D::BalanceMode::FaceEdge));
    sizing.settings.balanceMode = D::BalanceMode::Full;
    sizing.version = 1;
    const auto next = manager.PrepareNext({}, 2, sizing).Commit(false);
    CHECK(next.Counters().size.tree.balance.mode == D::BalanceMode::Full);
    CHECK(next.Masks().Overlay().Tree().IsBalanced(D::BalanceMode::Full));
}

TEST_CASE("Native mapped Hex8 epochs supply exact facial FG BG donors at multiple times")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 20, 3, D::SfcOrdering::Hilbert);
    const auto fixture = MappedFixture(world);
    {
        const auto read = G::MeshFacade(fixture.mesh).AcquireRead();
        const auto common = read.HostView();
        for (DNDS::index cell = 0; cell < common.NumOwned(); ++cell)
        {
            bool warped = false;
            for (auto face : common.CellFaces(cell))
            {
                const auto a = common.FaceMap(face, {-.5, -.5, 0});
                const auto b = common.FaceMap(face, {.5, .5, 0});
                warped |= (a.normal - b.normal).norm() > 1e-5;
            }
            CHECK(warped);
        }
    }
    O::TreeOversetManager<3> manager(context);
    O::OversetSettings settings;
    settings.margins = {{1. / 128}, 1. / 256, 1. / 64, 4096};
    settings.geometry.faces.maximumDeviation = 1. / 1024;
    // One indivisible cell deliberately tests dislocated service and empty
    // owners. Load/locality controls are exercised by the multi-cell fixtures.
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::BodyMotion motion;
    motion.path.center = {.5, .5, .5};
    motion.referenceRadius = .5;
    motion.path.translation = {1. / 256, 0, 0};
    auto sum = [](uint64_t value)
    { return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(value, world.comm); };
    for (uint64_t step = 0; step < 2; ++step)
    {
        auto update = step == 0 ? manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1) : manager.PrepareNext({motion}, step + 1);
        const auto candidate = update.Candidate();
        CheckFields({candidate.Foreground()[0].mesh, candidate.Foreground()[0].fields});
        CHECK(sum(candidate.Masks().Counters().activeForeground) == 1);
        CHECK(sum(candidate.Masks().Counters().activeBackground) == 504);
        const auto active = O::ActiveAssembly<3>::Build(candidate, {{G::BC_ID_DEFAULT_FAR}});
        const auto layout = O::FaceSamplingLayout<3>::Build(active, 200 + step);
        CHECK(sum(layout.Samples().size()) == 30); // Six FG faces plus 24 BG hole faces.
        for (const double lambda : {0., .5, 1.})
        {
            const auto plan = O::OversetFaceGeometryPlan<3>::Prepare(layout, lambda, 1000 + step * 3 + uint64_t(lambda * 2));
            const auto &donors = plan.Donors();
            CHECK(donors.Counters().fluidQueries == layout.Samples().size());
            CHECK(donors.Counters().solidQueries == 0);
            CHECK(donors.Counters().preparedPointGeometries <= candidate.Masks().Overlay().SupportGeometry().size());
            for (size_t row = 0; row < layout.Samples().size(); ++row)
            {
                const auto &located = donors.Locations()[row];
                CHECK_FALSE(located.solid);
                CHECK(located.donorDomain == 1 - layout.Samples()[row].domain);
                if (located.donorDomain == 0)
                {
                    const auto &p = located.match.donorPoint;
                    const double originalX = p[0] - (p[1] - .5) * (p[2] - .5) / 8;
                    CHECK(originalX > .25);
                    CHECK(originalX < .75);
                    CHECK(p[1] > .25);
                    CHECK(p[1] < .75);
                    CHECK(p[2] > .25);
                    CHECK(p[2] < .75);
                }
            }
            CHECK(sum(donors.Counters().sentBytes) == sum(donors.Counters().receivedBytes));
        }
        update.Commit(false); // This fixture prepares geometry, never a PDE state.
    }
    CheckFields(fixture);
}

TEST_CASE("Overset manager checks domain membership before domain capture and pins its destination slot")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 5, 3, D::SfcOrdering::Morton);
    auto fixture = Fixture(world);
    O::OversetSettings settings;
    settings.margins = {{0}, 0, 0, 4096};
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::BodyMotion motion;
    motion.path.dimension = 2;
    motion.path.center = {.5, .5, 0};
    motion.referenceRadius = .6;
    O::TreeOversetManager<2> manager(context);
    if (world.size > 1)
    {
        O::NativeForeground incomplete;
        if (world.rank != 0)
            incomplete = {fixture.mesh, fixture.fields};
        CHECK_THROWS(manager.PrepareInitial(tree, {}, {incomplete}, {}, settings, {motion}, 0, 1));
    }
    std::optional<O::TreeOversetManager<2>> temporary(std::in_place, context);
    auto pending = temporary->PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1);
    if (!world.rank)
        temporary.reset();
    CHECK_THROWS(pending.Commit(false));
    if (temporary)
        CHECK_FALSE(temporary->Current());
    pending.Discard();
    CHECK_FALSE(manager.Current());
    CHECK(manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1).Commit(false).Id() == 0);
}

TEST_CASE("Published consumers may retain active geometry without ownership cycles")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    std::weak_ptr<const void> geometry, consumer, discarded;
    {
        O::TreeOversetManager<2> manager(context);
        O::OversetSettings settings;
        settings.partition.loadEnabled = settings.partition.localityEnabled = false;
        auto update = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1);
        auto active = std::make_shared<const O::ActiveAssembly<2>>(O::ActiveAssembly<2>::Build(update.Candidate(), {}));
        geometry = update.Candidate().Publication();
        consumer = active;
        update.AttachConsumer(active, [active]
                              { active->Validate(); });
        const auto committed = update.Commit();
        CHECK(committed.Consumer() == active);
        CHECK_FALSE(committed.GeometryOnly().Consumer());
        CHECK(manager.Current()->Consumer() == active);
        {
            auto pending = manager.PrepareNext({}, 2);
            CHECK(pending.Source()->Consumer() == active);
            auto rejected = std::make_shared<const O::ActiveAssembly<2>>(O::ActiveAssembly<2>::Build(pending.Candidate(), {}));
            discarded = rejected;
            pending.AttachConsumer(rejected, [rejected]
                                   { rejected->Validate(); });
            rejected.reset();
            pending.Discard();
            CHECK(discarded.expired());
        }
        CHECK_FALSE(consumer.expired());
    }
    CHECK(consumer.expired());
    CHECK(geometry.expired());
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    world.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
