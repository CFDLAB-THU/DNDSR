#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Cartesian/CartesianTreeMesh.hpp"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Cartesian/CartesianActiveSpace.hpp"
#include "Geom/Cartesian/CartesianAdjacency.hpp"
#include "Geom/Cartesian/RootQueryGeometry.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Cartesian/SizeField.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "Geom/TreeOverset/ActiveCellFaces.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/Serializer/SerializerJSON.hpp"
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <set>

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

template <int dim>
static void CheckMesh(D::SfcOrdering order, bool adaptive)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 4, adaptive ? 2 : 0, order);
    if (adaptive)
    {
        std::vector<uint8_t> selected(size_t(tree.OwnedCount()), 0);
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            selected[size_t(row)] = key.anchor[0] == 4;
        }
        tree = tree.RefineOwned(selected).Balance(4);
        tree = tree.Repartition(tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1)));
    }
    C::CartesianRoot<dim> root;
    root.side = 2.5;
    root.origin.fill(-1.3);
    const double angle = .37;
    root.axes[0][0] = std::cos(angle);
    root.axes[0][1] = -std::sin(angle);
    root.axes[1][0] = std::sin(angle);
    root.axes[1][1] = std::cos(angle);
    if (order == D::SfcOrdering::Hilbert)
        for (auto &row : root.axes)
            row[0] = -row[0];
    std::array<int32_t, 2 * dim> zones;
    for (unsigned side = 0; side < zones.size(); ++side)
        zones[side] = int32_t(10 + side);
    const auto mesh = C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones);
    const auto scope = mesh.AcquireRead();
    const auto view = scope.HostView();
    const auto cellSpace = C::CartesianCellSpace<dim>::Build(mesh);
    CHECK_NOTHROW(cellSpace.ValidateFor(mesh));
    CHECK(cellSpace.Cells().NumOwned() == view.ownedCells);
    CHECK(cellSpace.Cells().NumLocal() == view.localCells);
    {
        namespace O = DNDS::Geom::TreeOverset;
        std::vector<uint8_t> mask(size_t(view.ownedCells));
        for (DNDS::index row = 0; row < view.ownedCells; ++row)
            mask[size_t(row)] = !adaptive || view.CellKey(row).anchor[0] < 8;
        const auto maskIdentity = std::make_shared<const int>(9);
        bool valid = true;
        const auto active = O::ActiveCellFaces::Prepare(context, cellSpace.Cells(), view.Incidence(), mask, {},
                                                        mesh.Publication(), maskIdentity, [&]
                                                        { DNDS_check_throw_info(valid, "injected stale source"); });
        CHECK_NOTHROW(active.ValidateFor(cellSpace.Cells(), mesh.Publication(), maskIdentity));
        CHECK_THROWS(active.ValidateFor(cellSpace.Cells(), mesh.Publication(), std::make_shared<const int>(9)));
        const auto read = active.AcquireRead();
        const auto operatorView = read.HostView();
        double interfaceMeasure = 0;
        uint64_t activeCount = 0, receiverCount = 0;
        for (DNDS::index row = 0; row < view.localCells; ++row)
            CHECK(operatorView.IsActive(row) == (!adaptive || view.CellKey(row).anchor[0] < 8));
        for (DNDS::index row = 0; row < view.ownedCells; ++row)
        {
            if (!operatorView.IsActive(row))
            {
                CHECK(operatorView.CellFaces(row).empty());
                continue;
            }
            CHECK(operatorView.owned(activeCount++, 0) == row);
            CHECK(operatorView.CellFaces(row).size() == view.CellFaces(row).size());
            for (const auto &face : operatorView.CellFaces(row))
            {
                CHECK(view.CellFaces(row)[face.slot] == face.face);
                const auto key = view.IntegrationFaceKey(face.face);
                if (adaptive && key.axis == 0 && key.anchor[0] == 8)
                {
                    CHECK(face.kind == O::ActiveFaceKind::OversetHole);
                    CHECK(face.neighbor == DNDS::UnInitIndex);
                    interfaceMeasure += view.FaceGeometry(face.face).measure;
                    ++receiverCount;
                }
                else if (key.anchor[key.axis] == 0 || key.anchor[key.axis] == 16)
                {
                    CHECK(face.kind == O::ActiveFaceKind::PhysicalBoundary);
                    CHECK(face.neighbor == DNDS::UnInitIndex);
                }
                else
                {
                    CHECK(face.kind == O::ActiveFaceKind::Neighbor);
                    REQUIRE(face.neighbor >= 0);
                    CHECK(operatorView.IsActive(face.neighbor));
                }
            }
        }
        CHECK(activeCount == uint64_t(active.NumActiveOwned()));
        CHECK(receiverCount == uint64_t(active.NumReceivers()));
        for (DNDS::index row = 0; row < active.NumReceivers(); ++row)
        {
            const auto &receiver = operatorView.receivers(row, 0);
            CHECK(operatorView.IsActive(receiver.cell));
            CHECK(receiver.incidence.kind == O::ActiveFaceKind::OversetHole);
        }
        const auto area = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(interfaceMeasure, mpi.comm);
        CHECK(area == doctest::Approx(adaptive ? std::pow(root.side, dim - 1) : 0));
        valid = false;
        CHECK_THROWS(active.AcquireRead());
    }
    auto field = cellSpace.template BuildField<uint64_t>(2, 5);
    {
        auto values = field.Write(cellSpace.Cells());
        for (DNDS::index row = 0; row < view.ownedCells; ++row)
        {
            values.View()(size_t(row), 0) = uint64_t(cellSpace.OwnedRouteCellId(row));
            values.View()(size_t(row), 1) = view.CellKey(row).level;
        }
    }
    const auto halo = field.BuildHaloRoute(cellSpace.Cells());
    auto binding = halo.Bind(field, cellSpace.Cells());
    binding.Begin().Wait();
    CHECK(binding.GhostValues().Layout().Stride() == 5);
    {
        const auto values = binding.GhostValues().Read();
        for (DNDS::index row = view.ownedCells; row < view.localCells; ++row)
        {
            CHECK(values.View()(size_t(row - view.ownedCells), 0) == tree.Codec().Interval(view.CellKey(row)).begin);
            CHECK(values.View()(size_t(row - view.ownedCells), 1) == view.CellKey(row).level);
            const auto global = cellSpace.Cells().LocalToGlobal(row);
            CHECK(cellSpace.Cells().Owner(global) == view.cellOwners(row, 0));
            CHECK(cellSpace.Cells().OwnerLocalRow(global) == view.cellOwners(row, 1));
        }
    }
    // A separately published mesh cannot reuse a descriptor merely because
    // counts, keys and root coordinates happen to agree.
    const auto another = C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones);
    CHECK_THROWS(cellSpace.ValidateFor(another));
    const auto incidence = view.Incidence();
    const auto access = DNDS::Geom::MeshFacade(cellSpace).AcquireRead();
    const auto common = access.HostView();
    const C::RootQueryGeometry<dim> exact(root, view.height);
    CHECK(access.Cells().SameOrder(cellSpace.Cells()));
    CHECK(common.Dimension() == dim);
    CHECK_THROWS(common.CellFaces(view.ownedCells));
    CHECK_THROWS(common.Zone(-1));
    CHECK_THROWS(common.Zone(common.NumFaces()));
    CHECK_THROWS(common.CellType(-1));
    CHECK_THROWS(common.CellType(common.NumLocal()));
    CHECK_THROWS(common.FaceType(-1));
    CHECK_THROWS(common.FaceType(common.NumFaces()));
    CHECK_THROWS(common.FaceAt(0, -1));
    CHECK_THROWS(common.Neighbor(0, 24));
    auto truncated = view;
    truncated.cellFaces.rows = view.ownedCells + 1;
    CHECK_THROWS(DNDS::Geom::MeshFacadeView{truncated});
    auto misplaced = view;
    misplaced.faceCells.device = R::Device::CUDA(0);
    CHECK_THROWS(DNDS::Geom::MeshFacadeView{misplaced});
    misplaced = view;
    misplaced.cellKeys.device = R::Device::CUDA(0);
    CHECK_THROWS(DNDS::Geom::MeshFacadeView{misplaced});
    C::CartesianAdjacency<dim> adjacency(cellSpace, true, true);
    const auto cached = adjacency.AcquireRead();
    const auto fast = cached.Incidence();
    CHECK(adjacency.Core().size() + adjacency.HaloDependent().size() == size_t(view.ownedCells));
    CHECK(adjacency.WorkRange(false, 1, 2).second == DNDS::index(adjacency.Core().size()));
    for (const auto &[zone, patches] : adjacency.Boundaries())
        for (const auto &patch : patches)
        {
            CHECK(zone == zones[patch.map.boxSide]);
            CHECK(view.OtherCell(patch.cell, patch.face) == DNDS::UnInitIndex);
        }
    CHECK_NOTHROW(incidence.ValidateDevice(R::Device::Host()));
    CHECK(incidence.cellFaces.RowCount() == view.ownedCells);
    CHECK(incidence.faceCells.RowCount() == view.localFaces);
    CHECK(view.ownedCells == tree.OwnedCount());
    CHECK(view.localCells >= view.ownedCells);
    CHECK(view.generation == tree.Generation());
    double volume = 0, boundaryMeasure = 0;
    uint64_t splitSides = 0;
    std::set<C::FaceKey<dim>> identities;
    for (DNDS::index face = 0; face < view.localFaces; ++face)
    {
        CHECK(identities.insert(view.IntegrationFaceKey(face)).second);
        const auto parents = view.FaceCells(face);
        C::Point<dim - 1> eta;
        eta.fill(.375);
        DNDS::Geom::tPoint parameter = DNDS::Geom::tPoint::Zero();
        std::copy(eta.begin(), eta.end(), parameter.data());
        const auto sample = common.FaceMap(face, parameter);
        const auto represented = exact.ExactFacePoint(view.IntegrationFaceKey(face), parameter).Approximate();
        CHECK((represented.value - sample.point).norm() < 1e-13);
        CHECK(sample.measure == doctest::Approx(view.FaceJacobian(face)));
        for (const auto parent : parents)
        {
            if (parent == DNDS::UnInitIndex)
                continue;
            const auto xi = view.FaceReferenceInCell(parent, face, eta);
            const auto point = view.CellPoint(parent, xi);
            const auto recovered = view.CellReference(parent, point);
            for (int i = 0; i < dim; ++i)
            {
                CHECK(std::abs(point[i] - sample.point[i]) < 1e-13);
                CHECK(recovered[i] == doctest::Approx(xi[i]));
                CHECK(sample.normal[i] == doctest::Approx(view.FaceGeometry(face).normal[i]));
            }
        }
        CHECK(parents[0] >= 0);
        CHECK(parents[0] < view.localCells);
        CHECK((view.faceOwners(face, 0) == mpi.rank) == (face < view.ownedFaces));
        if (parents[1] == DNDS::UnInitIndex)
        {
            CHECK(incidence.GetFaceZone(face) == zones[view.FaceInCell(parents[0], face).boxSide]);
            CHECK(face < view.ownedFaces);
            boundaryMeasure += view.FaceGeometry(face).measure;
        }
        else
        {
            CHECK(incidence.GetFaceZone(face) == DNDS::Geom::INTERNAL_ZONE);
            CHECK(parents[1] >= 0);
            CHECK(parents[1] < view.localCells);
            CHECK(parents[0] != parents[1]);
            CHECK(view.OtherCell(parents[0], face) == parents[1]);
            CHECK(view.OtherCell(parents[1], face) == parents[0]);
            const auto a = view.FaceInCell(parents[0], face), b = view.FaceInCell(parents[1], face);
            CHECK(a.orientation == -b.orientation);
            CHECK(a.boxSide / 2 == b.boxSide / 2);
            CHECK(a.boxSide % 2 != b.boxSide % 2);
        }
    }
    for (DNDS::index cell = 0; cell < view.ownedCells; ++cell)
    {
        CHECK(view.CellKey(cell) == tree.OwnedNode(cell));
        CHECK(view.CellFaces(cell).size() <= size_t(2 * dim * (1u << (dim - 1))));
        std::array<double, dim> areaNormal{};
        double divergence = 0;
        const auto center = view.CellCenter(cell);
        const auto map = common.CellMap(cell, DNDS::Geom::tPoint::Zero());
        CHECK(map.measure == doctest::Approx(view.CellJacobian(cell)));
        double secondMoment = 0;
        for (int corner = 0; corner < (1 << dim); ++corner)
        {
            C::Point<dim> xi;
            for (int i = 0; i < dim; ++i)
                xi[i] = (corner & (1 << i) ? 1. : -1.) / std::sqrt(3.);
            const auto x = view.CellPoint(cell, xi);
            secondMoment += x[0] * x[0] * map.measure;
        }
        const auto h = view.CellSide(cell);
        CHECK(secondMoment == doctest::Approx((center[0] * center[0] + h * h / 12.) * view.CellVolume(cell)));
        bool remote = false;
        for (DNDS::rowsize slot = 0; slot < DNDS::rowsize(common.CellFaces(cell).size()); ++slot)
        {
            const auto face = common.FaceAt(cell, slot);
            const auto other = common.Neighbor(cell, slot);
            CHECK(other == fast.CellFaceOther(cell, face, slot));
            CHECK(other == view.OtherCell(cell, face));
            if (other == DNDS::UnInitIndex)
                continue;
            remote |= other >= view.ownedCells;
            const auto dx = view.CenterDisplacement(cell, other);
            const auto normal = view.OutwardNormal(cell, face);
            CHECK(std::inner_product(dx.begin(), dx.end(), normal.begin(), 0.) == doctest::Approx(view.NormalDistance(cell, face)));
        }
        const auto &work = remote ? adjacency.HaloDependent() : adjacency.Core();
        CHECK(std::binary_search(work.begin(), work.end(), cell));
        volume += view.CellVolume(cell);
        for (unsigned side = 0; side < 2u * dim; ++side)
        {
            const auto faces = view.FacesOnBoxSide(cell, side);
            CHECK((faces.size() == 1 || faces.size() == (1u << (dim - 1))));
            splitSides += faces.size() > 1;
            std::set<uint8_t> subfaces;
            double area = 0;
            C::Point<dim> moment{};
            const auto geometric = view.BoxSideGeometry(cell, side);
            for (const auto face : faces)
            {
                const auto metric = view.FaceGeometry(face);
                const auto mapping = view.FaceInCell(cell, face);
                CHECK(mapping.boxSide == side);
                CHECK(subfaces.insert(mapping.subface).second);
                if (faces.size() == 1)
                    CHECK(mapping.subface == 0);
                else
                    CHECK(mapping.subface >= 1);
                for (int axis = 0; axis < dim; ++axis)
                {
                    CHECK(metric.normal[axis] * mapping.orientation == doctest::Approx(geometric.normal[axis]));
                    moment[axis] += metric.measure * metric.center[axis];
                    areaNormal[axis] += metric.measure * metric.normal[axis] * mapping.orientation;
                    divergence += metric.measure * (metric.center[axis] - center[axis]) * metric.normal[axis] * mapping.orientation;
                }
                area += metric.measure;
                const auto neighbor = view.OtherCell(cell, face);
                CHECK(incidence.CellFaceOther(cell, face, 0) == neighbor);
                if (neighbor != DNDS::UnInitIndex)
                {
                    CHECK(std::abs(int(view.CellKey(cell).level) - int(view.CellKey(neighbor).level)) <= 1);
                    CHECK(std::isfinite(view.CellVolume(neighbor)));
                }
            }
            CHECK(area == doctest::Approx(geometric.measure).epsilon(1e-12));
            for (int axis = 0; axis < dim; ++axis)
                CHECK(moment[axis] == doctest::Approx(geometric.measure * geometric.center[axis]).epsilon(1e-11));
        }
        for (auto component : areaNormal)
            CHECK(std::abs(component) < 1e-12);
        CHECK(divergence == doctest::Approx(dim * view.CellVolume(cell)).epsilon(1e-12));
    }
    const auto totalVolume = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(volume, context->Communicator());
    const auto totalBoundary = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(boundaryMeasure, context->Communicator());
    const auto totalSplit = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(splitSides, context->Communicator());
    CHECK(totalVolume == doctest::Approx(std::pow(root.side, dim)).epsilon(1e-12));
    CHECK(totalBoundary == doctest::Approx(2 * dim * std::pow(root.side, dim - 1)).epsilon(1e-12));
    CHECK((totalSplit > 0) == adaptive);
}

TEST_CASE("Cartesian hanging faces provide complete bounded CPU FV geometry")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckMesh<2>(order, adaptive);
            CheckMesh<3>(order, adaptive);
        }
}

TEST_CASE("Cartesian publication rejects incompatible root transforms collectively")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Hilbert);
    C::CartesianRoot<2> bad;
    if (!mpi.rank)
        bad.axes[0][0] = 2;
    CHECK_THROWS(C::CartesianTreeMesh<2>::Build(tree, bad));
    if (mpi.size > 1)
    {
        C::CartesianRoot<2> different;
        different.side = 1. + mpi.rank;
        CHECK_THROWS(C::CartesianTreeMesh<2>::Build(tree, different));
    }
    CHECK_NOTHROW(C::CartesianTreeMesh<2>::Build(tree, {}));
}

TEST_CASE("Cartesian displacement and integration stay local at large world offsets")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<3>::Uniform(context, 21, 1, D::SfcOrdering::Morton);
    for (int level = 1; level < 21; ++level)
    {
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            refine[row] = tree.Codec().Interval(tree.OwnedNode(row)).begin == 0;
        tree = tree.RefineOwned(refine);
    }
    C::CartesianRoot<3> root;
    root.origin.fill(1e18);
    const auto mesh = C::CartesianTreeMesh<3>::Build(tree, root);
    const auto read = mesh.AcquireRead();
    const auto view = read.HostView();
    for (DNDS::index cell = 0; cell < view.ownedCells; ++cell)
        for (auto face : view.CellFaces(cell))
        {
            const auto other = view.OtherCell(cell, face);
            if (other == DNDS::UnInitIndex)
                continue;
            const auto delta = view.CenterDisplacement(cell, other);
            const auto normal = view.OutwardNormal(cell, face);
            const auto distance = view.NormalDistance(cell, face);
            CHECK(std::inner_product(delta.begin(), delta.end(), normal.begin(), 0.) == distance);
            CHECK(distance > 0);
            CHECK(view.CellJacobian(cell) > 0);
            CHECK(view.FaceJacobian(face) > 0);
        }
}

TEST_CASE("Repeated Cartesian face traversal agrees with the optional neighbor cache")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 21, 4, D::SfcOrdering::Hilbert);
    const auto space = C::CartesianCellSpace<3>::Build(C::CartesianTreeMesh<3>::Build(tree, {}));
    const auto count = tree.OwnedCount();
    constexpr unsigned repeats = 32;
    auto measure = [&](bool cache)
    {
        const double begin = MPI_Wtime();
        const C::CartesianAdjacency<3> adjacency(space, cache);
        const double setup = MPI_Wtime() - begin;
        const auto read = adjacency.AcquireRead();
        const auto view = read.Incidence();
        const auto bytes = adjacency.NeighborCacheBytes();
        CHECK((bytes > 0) == cache);
        uint64_t sum = 0;
        const double start = MPI_Wtime();
        for (unsigned repeat = 0; repeat < repeats; ++repeat)
            for (DNDS::index cell = 0; cell < count; ++cell)
            {
                const auto faces = view.CellFaces(cell);
                for (DNDS::rowsize slot = 0; slot < DNDS::rowsize(faces.size()); ++slot)
                    sum += uint64_t(view.CellFaceOther(cell, faces[slot], slot)) ^ uint64_t(slot + repeat);
            }
        const double elapsed = MPI_Wtime() - start;
        if (mpi.size == 1)
            MESSAGE("Cartesian cached=" << cache << " extra B/cell=" << double(bytes) / count
                                        << " setup us=" << setup * 1e6 << " ns/patch=" << elapsed * 1e9 / (count * 6 * repeats));
        return sum;
    };
    const auto direct = measure(false);
    CHECK(measure(true) == direct);
}

template <int dim>
static void CheckSizeUpdate(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Tree = D::DistributedDyadicTree<dim>;
    const auto initial = Tree::Uniform(context, 5, 2, order);
    C::CartesianRoot<dim> root;
    C::SizeUpdateSettings settings{1. / 32, 5, true, true, 5};
    C::Box<dim> region;
    region.lower.fill(.2);
    region.upper.fill(.4);
    const auto field = C::BoxSize<dim>(region, 1. / 32, .25, 1);
    C::SizeUpdateCounters first;
    const auto mesh = C::PrepareSizeUpdate<dim>(initial, root, field, 1, settings, {}, &first);
    C::SizeUpdateCounters initialization;
    // Exercise exact post-cut occupancy explicitly. Adaptive construction
    // is allowed to retain a skew below its configured threshold.
    auto uniformCuts = settings;
    uniformCuts.construction.mode = DNDS::Geom::DyadicTree::ConstructionMode::Always;
    const auto initialized = C::InitializeTree<dim>(context, 5, order, root, field, 1, uniformCuts, &initialization);
    const auto adaptive = C::InitializeTree<dim>(context, 5, order, root, field, 1, settings);
    const auto initializedCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(initialized.OwnedCount()), context->Communicator());
    const uint64_t perRankCeiling = (initializedCount + uint64_t(mpi.size) - 1) / uint64_t(mpi.size);
    CHECK(uint64_t(initialized.OwnedCount()) <= perRankCeiling);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(adaptive.OwnedCount()), context->Communicator()) == initializedCount);
    CHECK(5 * uint64_t(adaptive.OwnedCount()) <= 7 * perRankCeiling);
    CHECK(initialization.peakLocalLeaves <= (1u << dim) * std::max(uint64_t(1), perRankCeiling));
    const auto initializedBytes = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(initialization.migration.sentBytes, context->Communicator());
    if (mpi.size > 1)
        CHECK(initializedBytes > 0);
    CHECK(first.refinementRounds > 0);
    CHECK(mesh.Generation() > initial.Generation());
    uint64_t minimumLevel = 5, maximumLevel = 0;
    for (DNDS::index row = 0; row < mesh.OwnedCount(); ++row)
    {
        const auto key = mesh.OwnedNode(row);
        minimumLevel = std::min(minimumLevel, uint64_t(key.level));
        maximumLevel = std::max(maximumLevel, uint64_t(key.level));
        CHECK(std::ldexp(root.side, -int(key.level)) <= field(root.WorldBounds(key, 5)).lower);
        CHECK(std::ldexp(root.side, -int(key.level)) >= settings.minimumSide);
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(minimumLevel, context->Communicator()) < 5);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(maximumLevel, context->Communicator()) == 5);
    C::SizeUpdateCounters second;
    const auto stable = C::PrepareSizeUpdate<dim>(mesh, root, field, 1, settings, {}, &second);
    CHECK(stable.Generation() == mesh.Generation());
    CHECK(second.refinementRounds == 0);
    CHECK(second.coarseningRounds == 0);
    settings.fullScan = false;
    C::SizeUpdateCounters empty;
    const auto untouched = C::PrepareSizeUpdate<dim>(mesh, root, field, 1, settings, {}, &empty);
    CHECK(untouched.Generation() == mesh.Generation());
    CHECK(empty.localProviderCalls == 0);
    C::Box<dim> whole;
    whole.upper.fill(1);
    region.lower.fill(.6);
    region.upper.fill(.8);
    const auto movedField = C::BoxSize<dim>(region, 1. / 32, .25, 2);
    const auto moved = C::PrepareSizeUpdate<dim>(mesh, root, movedField, 2, settings, {whole});
    settings.fullScan = true;
    const auto rebuilt = C::PrepareSizeUpdate<dim>(initial, root, movedField, 2, settings);
    // Compare real leaf geometry through independently distributed finest
    // sample points, without relying on ownership or generation equality.
    std::vector<std::array<uint32_t, dim>> points;
    const uint64_t finestCount = uint64_t(1) << (5 * dim);
    for (uint64_t lex = mpi.rank; lex < finestCount; lex += mpi.size)
    {
        auto digits = lex;
        std::array<uint32_t, dim> point;
        for (int axis = 0; axis < dim; ++axis)
        {
            point[axis] = uint32_t(digits % 32);
            digits /= 32;
        }
        points.push_back(point);
    }
    const auto incrementalAnswers = moved.LocateLeaves(points), rebuiltAnswers = rebuilt.LocateLeaves(points);
    const auto a = incrementalAnswers.leaves.Read(), b = rebuiltAnswers.leaves.Read();
    for (DNDS::index row = 0; row < DNDS::index(points.size()); ++row)
        CHECK(a.View()(row, 0).key == b.View()(row, 0).key);
    const auto initAnswers = initialized.LocateLeaves(points), oldAnswers = mesh.LocateLeaves(points);
    const auto initRead = initAnswers.leaves.Read(), oldRead = oldAnswers.leaves.Read();
    for (DNDS::index row = 0; row < DNDS::index(points.size()); ++row)
        CHECK(initRead.View()(row, 0).key == oldRead.View()(row, 0).key);
    CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(moved, root));
    CHECK_THROWS(C::PrepareSizeUpdate<dim>(initial, root, C::ConstantSize<dim>(.01), 1, settings));
    CHECK_THROWS(C::PrepareSizeUpdate<dim>(initial, root, field, 999, settings));
}

TEST_CASE("Analytic sizing can coarsen an initial tree to a tighter depth limit")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::SizeUpdateSettings settings;
    settings.minimumSide = .25;
    settings.maximumLevel = 2;
    settings.balanceRoundLimit = 4;
    const auto field = C::ConstantSize<2>(.25);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto fine = D::DistributedDyadicTree<2>::Uniform(context, 4, 3, order);
        const auto coarse = C::PrepareSizeUpdate<2>(fine, {}, field, 1, settings);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(coarse.OwnedCount(), mpi.comm) == 16);
        for (DNDS::index row = 0; row < coarse.OwnedCount(); ++row)
            CHECK(coarse.OwnedNode(row).level == settings.maximumLevel);

        auto retained = settings;
        retained.allowCoarsening = false;
        CHECK_THROWS(C::PrepareSizeUpdate<2>(fine, {}, field, 1, retained));
        CHECK_THROWS(C::PrepareDistributedSizeUpdate<2>(fine, {}, {}, .25, 1, settings));
    }
}

TEST_CASE("Rank-local dirty support remains complete across refinement redistribution")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto initial = D::DistributedDyadicTree<2>::Uniform(context, 4, 0, order);
        C::SizeUpdateSettings settings;
        settings.minimumSide = 1. / 16;
        settings.maximumLevel = 4;
        settings.balanceRoundLimit = 8;
        settings.redistributeRefinement = true;
        settings.allowCoarsening = false;
        const auto field = C::ConstantSize<2>(.125);
        C::SizeUpdateCounters reference, measured;
        const auto full = C::PrepareSizeUpdate<2>(initial, {}, field, 1, settings, {}, &reference);
        std::vector<C::Box<2>> dirty;
        if (initial.OwnedCount())
            dirty.push_back({{0, 0}, {1, 1}});
        settings.fullScan = false;
        const auto updated = C::PrepareSizeUpdate<2>(initial, {}, field, 1, settings, dirty, &measured);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(updated.OwnedCount(), mpi.comm) == 64);
        CHECK(updated.IsBalanced(settings.balanceMode));
        CHECK(updated.Directory().Cuts() == full.Directory().Cuts());
        CHECK(measured.localProviderCalls == reference.localProviderCalls);
        CHECK(measured.migration.sentBytes == reference.migration.sentBytes);
        for (DNDS::index row = 0; row < updated.OwnedCount(); ++row)
            CHECK(updated.OwnedNode(row).level == 3);
    }
}

TEST_CASE("Rotated dirty refinement and split sibling coarsening match the full scan")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<2> root;
    root.origin = {.3, -.2};
    root.axes = {{{.8, -.6}, {.6, .8}}};
    const auto center = root.World({.1, .1});
    const C::Box<2> patch{{center[0] - .02, center[1] - .02}, {center[0] + .02, center[1] + .02}};
    const auto field = C::BoxSize<2>(patch, .0625, 1.);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto initial = D::DistributedDyadicTree<2>::Uniform(context, 4, 1, order);
        C::SizeUpdateSettings settings;
        settings.minimumSide = 1. / 16;
        settings.maximumLevel = 4;
        settings.balanceRoundLimit = 8;
        settings.redistributeRefinement = true;
        C::SizeUpdateCounters reference, measured;
        const auto coarse = C::PrepareSizeUpdate<2>(initial, root, C::ConstantSize<2>(1.), 1, settings, {}, &reference);
        std::vector<C::Box<2>> dirty;
        if (initial.OwnedCount())
            dirty.push_back({{-1., -1.}, {2., 2.}});
        settings.fullScan = false;
        const auto merged = C::PrepareSizeUpdate<2>(initial, root, C::ConstantSize<2>(1.), 1, settings, dirty, &measured);
        CHECK(measured.coarseningRounds == 1);
        CHECK(merged.Directory().Cuts() == coarse.Directory().Cuts());
        CHECK(measured.localProviderCalls == reference.localProviderCalls);
        CHECK(measured.coarseningExchange.sentRows == reference.coarseningExchange.sentRows);

        settings.fullScan = true;
        const auto full = C::PrepareSizeUpdate<2>(coarse, root, field, 1, settings, {}, &reference);
        settings.fullScan = false;
        dirty.clear();
        if (merged.OwnedCount())
            dirty.push_back(patch);
        const auto changed = C::PrepareSizeUpdate<2>(merged, root, field, 1, settings, dirty, &measured);
        CHECK(changed.IsBalanced(settings.balanceMode));
        CHECK(changed.Directory().Cuts() == full.Directory().Cuts());
        CHECK(measured.refinementRounds == 4);
        CHECK(measured.localProviderCalls == reference.localProviderCalls);
        CHECK(measured.migration.sentRows == reference.migration.sentRows);
        CHECK(measured.migration.receivedRows == reference.migration.receivedRows);
        CHECK(changed.OwnedCount() == full.OwnedCount());
        for (DNDS::index row = 0; row < std::min(changed.OwnedCount(), full.OwnedCount()); ++row)
        {
            const auto key = changed.OwnedNode(row);
            CHECK(key == full.OwnedNode(row));
            CHECK(key.level <= settings.maximumLevel);
            CHECK(std::ldexp(root.side, -int(key.level)) >= settings.minimumSide);
        }
    }
}

TEST_CASE("Cartesian size envelopes drive bounded adaptive initialization and stable incremental updates")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckSizeUpdate<2>(order);
        CheckSizeUpdate<3>(order);
    }
}

template <class T>
static std::vector<T> ReadHTGArray(hid_t file, const char *path, hid_t type)
{
    const auto dataset = H5Dopen2(file, path, H5P_DEFAULT);
    REQUIRE(dataset >= 0);
    const auto space = H5Dget_space(dataset);
    std::vector<T> data(static_cast<size_t>(H5Sget_simple_extent_npoints(space)));
    if (!data.empty())
        REQUIRE(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data()) >= 0);
    H5Sclose(space);
    H5Dclose(dataset);
    return data;
}

template <int dim>
static void CheckHTG(const std::string &base, const D::DistributedDyadicTree<dim> &tree, unsigned uniformLevel, bool hide)
{
    const auto file = H5Fopen((base + ".vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const auto descriptors = ReadHTGArray<uint8_t>(file, "/VTKHDF/Descriptors", H5T_NATIVE_UINT8);
    const auto holes = ReadHTGArray<uint8_t>(file, "/VTKHDF/CellData/Hole", H5T_NATIVE_UINT8);
    const auto owners = ReadHTGArray<int>(file, "/VTKHDF/CellData/OwnerRank", H5T_NATIVE_INT);
    const auto values = ReadHTGArray<double>(file, "/VTKHDF/CellData/level_and_constant", H5T_NATIVE_DOUBLE);
    const auto counts = ReadHTGArray<int64_t>(file, "/VTKHDF/NumberOfCellsPerTreeDepth", H5T_NATIVE_INT64);
    CHECK(ReadHTGArray<double>(file, "/VTKHDF/XCoordinates", H5T_NATIVE_DOUBLE) == std::vector<double>{-3, -1});
    CHECK(ReadHTGArray<double>(file, "/VTKHDF/YCoordinates", H5T_NATIVE_DOUBLE) == std::vector<double>{0, 2});
    REQUIRE(counts.size() == (uniformLevel ? uniformLevel + 2 : 1));
    REQUIRE(owners.size() == holes.size());
    REQUIRE(values.size() == 2 * holes.size());
    const auto descriptorBits = holes.size() - size_t(counts.back());
    REQUIRE(descriptors.size() == (descriptorBits + 7) / 8);
    std::vector<uint8_t> mask;
    CHECK((H5Lexists(file, "/VTKHDF/Mask", H5P_DEFAULT) > 0) == hide);
    if (hide)
        mask = ReadHTGArray<uint8_t>(file, "/VTKHDF/Mask", H5T_NATIVE_UINT8);
    const auto bit = [](const auto &packed, size_t row)
    { return (packed.at(row / 8) >> (7 - row % 8)) & 1; };
    std::vector<D::DyadicNodeKey<dim>> layer{tree.Topology().Root()};
    size_t row = 0;
    for (size_t depth = 0; depth < counts.size(); ++depth)
    {
        REQUIRE(layer.size() == size_t(counts[depth]));
        std::vector<D::DyadicNodeKey<dim>> next;
        for (const auto &node : layer)
        {
            const auto code = tree.Codec().Interval(node).begin;
            const bool refined = depth < uniformLevel || (uniformLevel && depth == uniformLevel && code == 0);
            REQUIRE(row < holes.size());
            if (row < descriptorBits)
                CHECK(bit(descriptors, row) == refined);
            const auto hole = !refined && node.anchor[0] == 0;
            CHECK(holes[row] == hole);
            if (hide)
                CHECK(bit(mask, row) == hole);
            CHECK(owners[row] == (refined ? -1 : tree.Directory().Owner(code)));
            if (refined)
            {
                CHECK(std::isnan(values[2 * row]));
                for (unsigned child = 0; child < (1u << dim); ++child)
                {
                    // This fixture rotates the native axes 90 degrees about z.
                    unsigned native = ((child >> 1) & 1) | (((child ^ 1) & 1) << 1) | (child & 4);
                    next.push_back(tree.Topology().Child(node, native));
                }
            }
            else
            {
                CHECK(values[2 * row] == depth);
                CHECK(values[2 * row + 1] == 7);
            }
            ++row;
        }
        layer = std::move(next);
    }
    CHECK(row == holes.size());
    H5Fclose(file);
}

template <int dim>
static void CheckArchive(D::SfcOrdering ordering)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    // A root leaf includes empty ranks; the finer case exercises split faces.
    for (unsigned level : {0u, 2u})
    {
        constexpr unsigned height = D::DyadicTopology<dim>::MaxHeight;
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, height, level, ordering);
        if (level)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
                refine[size_t(row)] = tree.Codec().Interval(tree.OwnedNode(row)).begin == 0;
            tree = tree.RefineOwned(refine);
        }
        C::CartesianRoot<dim> root;
        root.side = 2;
        root.origin[0] = -1;
        root.axes[0][0] = 0;
        root.axes[0][1] = -1;
        root.axes[1][0] = 1;
        root.axes[1][1] = 0;
        std::array<int32_t, 2 * dim> zones{};
        for (size_t i = 0; i < zones.size(); ++i)
            zones[i] = int32_t(100 + i);
        auto mesh = C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones);
        auto holes = R::BuildArrayRows<uint8_t>(size_t(tree.OwnedCount()), [](size_t)
                                                { return 1; }, [&](size_t row, auto out)
                                                { out[0] = tree.OwnedNode(DNDS::index(row)).anchor[0] == 0; }, 1);
        int token = mpi.rank == 0 ? int(getpid()) : 0;
        MPI_Bcast(&token, 1, MPI_INT, 0, mpi.comm);
        const auto base = (std::filesystem::temp_directory_path() /
                           ("dnds-tree-archive-" + std::to_string(token) + "-" + std::to_string(dim) + "-" +
                            std::to_string(int(ordering)) + "-" + std::to_string(level)))
                              .string();
        auto values = R::BuildArrayRows<double>(size_t(tree.OwnedCount()), [](size_t)
                                                { return 2; }, [&](size_t row, auto out)
                                                { out[0] = tree.OwnedNode(DNDS::index(row)).level; out[1] = 7; }, 2);
        DNDS::Geom::VTKHDFSettings settings;
        settings.chunkSize = 16;
        settings.deflateLevel = 1;
        const auto htg = base + "-htg";
        const bool hide = ordering == D::SfcOrdering::Hilbert;
        mesh.WriteHyperTreeGridVTKHDF(htg, "", 1, {{"level_and_constant", values}}, holes, !hide, settings);
        if (mpi.rank == 0)
        {
            CheckHTG(htg, tree, level, hide);
            std::filesystem::remove(htg + ".vtkhdf");
        }
        auto reflected = root;
        reflected.axes[1][0] = -1;
        const auto reversed = C::CartesianTreeMesh<dim>::Build(tree, reflected, nullptr, zones);
        reversed.WriteVTKHDF(base + "-visible", "", 0, {{"level_and_constant", values}}, holes, true, settings);
        auto angled = root;
        angled.axes[0][0] = angled.axes[1][1] = .6;
        angled.axes[1][0] = .8;
        angled.axes[0][1] = -.8;
        const auto oblique = C::CartesianTreeMesh<dim>::Build(tree, angled, nullptr, zones);
        CHECK_THROWS(oblique.WriteHyperTreeGridVTKHDF(htg, "", 1, {}, holes, true, settings));
        mesh.WriteVTKHDF(base + "-hidden", "", 1, {{"level_and_constant", values}}, holes, false, settings);
        if (mpi.rank == 0)
        {
            const hid_t visible = H5Fopen((base + "-visible.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            const hid_t hidden = H5Fopen((base + "-hidden.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            REQUIRE(visible >= 0);
            REQUIRE(hidden >= 0);
            const auto points = ReadHTGArray<double>(visible, "/VTKHDF/Points", H5T_NATIVE_DOUBLE);
            const auto labels = ReadHTGArray<double>(visible, "/VTKHDF/CellData/level_and_constant", H5T_NATIVE_DOUBLE);
            REQUIRE(points.size() == (labels.size() / 2) * (1u << dim) * 3);
            for (size_t i = 0; i < labels.size() / 2; ++i)
            {
                const double *p = points.data() + i * (1u << dim) * 3;
                const auto edge = [&](int corner) -> Eigen::Vector3d
                { return Eigen::Vector3d(p + 3 * corner) - Eigen::Vector3d(p); };
                const auto normal = edge(1).cross(edge(3));
                const double side = std::ldexp(root.side, -int(labels[2 * i]));
                CHECK(normal.z() == doctest::Approx(side * side));
                if constexpr (dim == 3)
                    CHECK(normal.dot(edge(4)) == doctest::Approx(side * side * side));
            }
            CHECK(H5Lexists(visible, "/VTKHDF/CellData/vtkGhostType", H5P_DEFAULT) == 0);
            CHECK(H5Lexists(hidden, "/VTKHDF/CellData/vtkGhostType", H5P_DEFAULT) > 0);
            const hid_t data = H5Dopen(hidden, "/VTKHDF/CellData/level_and_constant", H5P_DEFAULT);
            const hid_t shape = H5Dget_space(data);
            hsize_t extent[2]{};
            CHECK(H5Sget_simple_extent_dims(shape, extent, nullptr) == 2);
            CHECK(extent[1] == 2);
            H5Sclose(shape);
            H5Dclose(data);
            H5Fclose(visible);
            H5Fclose(hidden);
            std::filesystem::remove(base + "-visible.vtkhdf");
            std::filesystem::remove(base + "-hidden.vtkhdf");
        }
        MPI_Barrier(mpi.comm);
        auto writer = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        writer->OpenFile(base + ".h5", false);
        CHECK_NOTHROW(mesh.WriteArchive(writer, "tree", holes, D::BalanceMode::Full));
        writer->CloseFile();
        for (const auto partition : {DNDS::Serializer::ArrayGlobalOffset_Unknown, DNDS::Serializer::ArrayGlobalOffset_EvenSplit})
        {
            writer->OpenFile(base + ".h5", true);
            R::Array<uint8_t> restoredHoles;
            D::BalanceMode mode{};
            auto restored = C::CartesianTreeMesh<dim>::ReadArchive(context, writer, "tree", restoredHoles, partition, &mode);
            writer->CloseFile();
            CHECK(mode == D::BalanceMode::Full);
            CHECK(restored.Root().origin == root.origin);
            CHECK(restored.Root().axes == root.axes);
            CHECK(restored.Root().side == root.side);
            CHECK(restored.BoundaryZones() == zones);
            CHECK(restored.Topology().Generation() == tree.Generation());
            CHECK(restored.Topology().Topology().Height() == height);
            CHECK(restored.Topology().Codec().Ordering() == ordering);
            const auto mask = restoredHoles.Read();
            for (DNDS::index row = 0; row < restored.Topology().OwnedCount(); ++row)
                CHECK(mask.View()(row, 0) == (restored.Topology().OwnedNode(row).anchor[0] == 0));
        }
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
        {
            const DNDS::MPIInfo single(MPI_COMM_SELF);
            auto reader = std::make_shared<DNDS::Serializer::SerializerH5>(single);
            reader->OpenFile(base + ".h5", true);
            R::Array<uint8_t> restoredHoles;
            auto restored = C::CartesianTreeMesh<dim>::ReadArchive(R::CommunicationContext::Duplicate(single.comm),
                                                                   reader, "tree", restoredHoles, DNDS::Serializer::ArrayGlobalOffset_EvenSplit);
            CHECK(restored.Topology().OwnedCount() == (level ? (DNDS::index(1) << (dim * level)) + (1 << dim) - 1 : 1));
            reader->CloseFile();
            std::filesystem::remove(base + ".h5");
        }
        MPI_Barrier(mpi.comm);
        // Per-rank JSON uses exactly the same logical schema and owned flags.
        auto json = std::make_shared<DNDS::Serializer::SerializerJSON>();
        const auto local = base + "-" + std::to_string(mpi.rank) + ".json";
        json->OpenFile(local, false);
        mesh.WriteArchive(json, "tree", holes);
        json->CloseFile();
        json->OpenFile(local, true);
        R::Array<uint8_t> decoded;
        auto restored = C::CartesianTreeMesh<dim>::ReadArchive(context, json, "tree", decoded);
        CHECK(restored.Topology().OwnedCount() == tree.OwnedCount());
        CHECK(restored.Topology().Topology().Height() == height);
        CHECK(restored.BoundaryZones() == zones);
        const auto flags = decoded.Read();
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            CHECK(restored.Topology().OwnedNode(row) == tree.OwnedNode(row));
            CHECK(flags.View()(row, 0) == (tree.OwnedNode(row).anchor[0] == 0));
        }
        json->CloseFile();
        auto malformed = nlohmann::json::parse(std::ifstream(local));
        auto metadata = nlohmann::json::parse(malformed.at("tree").at("metadata_json").get<std::string>());
        metadata["height"] = height + 1;
        malformed["tree"]["metadata_json"] = metadata.dump();
        std::ofstream(local) << malformed;
        json->OpenFile(local, true);
        R::Array<uint8_t> invalid;
        CHECK_THROWS(C::CartesianTreeMesh<dim>::ReadArchive(context, json, "tree", invalid));
        json->CloseFile();
        std::filesystem::remove(local);
        if (holes.RowCount())
        {
            auto write = holes.Write();
            write.View()(0, 0) = 2;
        }
        json->OpenFile(local, false);
        CHECK_THROWS(mesh.WriteArchive(json, "tree", holes));
        json->CloseFile();
        std::filesystem::remove(local);
    }
}

TEST_CASE("Cartesian archives preserve compact keys holes roots and read partitions")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckArchive<2>(order);
        CheckArchive<3>(order);
    }
}

TEST_CASE("Cartesian compact numbering and projected periodic faces preserve leaf geometry")
{
    namespace O = DNDS::Geom::TreeOverset;
    using I = DNDS::index;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::PeriodicAxes<2> periodic;
    periodic.enabled[0] = periodic.enabled[1] = true;
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 4, 2, D::SfcOrdering::Morton);
    const auto mesh = C::CartesianTreeMesh<2>::Build(tree, {}, nullptr, {}, periodic);
    const auto leaves = C::CartesianCellSpace<2>::Build(mesh);
    const auto originalRead = mesh.AcquireRead();
    const auto original = originalRead.View();
    const auto selected = [&](I owner, I row)
    { return !(mpi.size > 1 && owner == 0) && row % 2 == 0; };
    std::vector<uint8_t> first(size_t(original.ownedCells)), second(size_t(original.ownedCells));
    for (I leaf = 0; leaf < original.ownedCells; ++leaf)
    {
        first[size_t(leaf)] = selected(mpi.rank, leaf);
        second[size_t(leaf)] = !first[size_t(leaf)];
    }
    const auto mask = std::make_shared<const int>(1);
    auto makeFaces = [&](const std::vector<uint8_t> &flags)
    {
        return O::ActiveCellFaces::Prepare(context, leaves.Cells(), original.Incidence(), flags, {}, mesh.Publication(), mask, [] {});
    };
    const auto firstFaces = makeFaces(first);
    const auto secondFaces = makeFaces(second);
    const auto numbering = C::CartesianCellNumbering::Build(firstFaces);
    const auto opposite = C::CartesianCellNumbering::Build(secondFaces);
    CHECK(numbering.Publication() != opposite.Publication());
    CHECK_FALSE(numbering.IsIdentity());
    if (mpi.size > 1 && mpi.rank == 0)
        CHECK(numbering.Cells().NumOwned() == 0);
    std::vector<uint8_t> all(size_t(original.ownedCells), 1);
    const auto unionNumbering = C::CartesianCellNumbering::Build(leaves.Cells(), all);
    CHECK(unionNumbering.IsIdentity());
    CHECK(unionNumbering.Cells().SameOrder(leaves.Cells()));

    // One round contains both filters on a shared leaf order, an unused
    // slot, the identity map and a member with no active cells anywhere.
    using Numbering = C::CartesianCellNumbering;
    std::vector<uint8_t> none(all.size());
    std::vector<std::optional<Numbering::Input>> slots(5);
    slots[0].emplace(firstFaces);
    slots[2].emplace(leaves.Cells(), second);
    slots[3].emplace(leaves.Cells(), all);
    slots[4].emplace(leaves.Cells(), none);
    auto invalid = first;
    if (mpi.rank == 0)
        invalid.push_back(1);
    slots[0].emplace(leaves.Cells(), invalid);
    CHECK_THROWS(Numbering::BuildBatch(mpi, slots, context));
    slots[0].emplace(firstFaces);
    const auto grouped = Numbering::BuildBatch(mpi, slots, context);
    REQUIRE(grouped.size() == slots.size());
    CHECK_FALSE(grouped[1]);
    REQUIRE(grouped[0]);
    REQUIRE(grouped[2]);
    REQUIRE(grouped[3]);
    REQUIRE(grouped[4]);
    CHECK(grouped[3]->Cells().SameOrder(leaves.Cells()));
    CHECK(grouped[4]->Cells().NumGlobal() == 0);
    for (const auto &[slot, expected] : {std::pair{0, numbering}, std::pair{2, opposite}})
    {
        const auto &actual = *grouped[slot];
        REQUIRE(actual.Cells().NumLocal() == expected.Cells().NumLocal());
        for (I row = 0; row < expected.Cells().NumLocal(); ++row)
        {
            CHECK(actual.CellToLeaf(row) == expected.CellToLeaf(row));
            CHECK(actual.Cells().LocalToGlobal(row) == expected.Cells().LocalToGlobal(row));
        }
        // Validate both directions against an independently discovered
        // pull of exactly the selected remote compact rows.
        const auto &cells = actual.Cells();
        std::vector<I> wanted;
        for (I row = cells.NumOwned(); row < cells.NumLocal(); ++row)
            wanted.push_back(cells.LocalToGlobal(row));
        const auto reference = cells.WithGhosts(std::move(wanted)).DescribeRowTransfer(*context);
        const auto rows = cells.DescribeRowTransfer(*context);
        CHECK(rows.send == reference.send);
        CHECK(rows.receive == reference.receive);
    }

    const auto identity = C::CartesianActiveSpace<2>::Build(leaves, unionNumbering);
    const auto identityRead = identity.AcquireRead();
    CHECK(identityRead.View().cellKeys.data == original.cellKeys.data);
    const auto unionFirst = firstFaces.Project(unionNumbering);
    const auto unionSecond = secondFaces.Project(unionNumbering);
    CHECK(unionFirst.Publication() != unionSecond.Publication());
    const auto unionFirstRead = unionFirst.AcquireRead();
    const auto unionSecondRead = unionSecond.AcquireRead();
    for (I leaf = 0; leaf < original.localCells; ++leaf)
        CHECK(unionFirstRead.View().IsActive(leaf) != unionSecondRead.View().IsActive(leaf));

    // Derive each owner's compact ordinal independently from the material
    // owner row, including an entirely inactive rank and preceding holes.
    for (I leaf = 0; leaf < original.localCells; ++leaf)
    {
        const I owner = original.cellOwners(leaf, 0), ownerLeaf = original.cellOwners(leaf, 1);
        const auto cell = numbering.LeafToCell(leaf);
        if (!selected(owner, ownerLeaf))
        {
            CHECK(cell == DNDS::UnInitIndex);
            continue;
        }
        REQUIRE(cell != DNDS::UnInitIndex);
        CHECK(numbering.CellToLeaf(cell) == leaf);
        I expectedRow = 0;
        for (I prior = 0; prior < ownerLeaf; ++prior)
            expectedRow += selected(owner, prior);
        const auto global = numbering.Cells().LocalToGlobal(cell);
        CHECK(numbering.Cells().Owner(global) == owner);
        CHECK(numbering.Cells().OwnerLocalRow(global) == expectedRow);
    }
    const auto projected = C::CartesianActiveSpace<2>::Build(leaves, numbering);
    const auto projectedRead = projected.AcquireRead();
    const auto view = projectedRead.View();
    view.ValidateDevice(R::Device::Host());
    const auto firstRead = firstFaces.AcquireRead();
    const auto rawFaces = firstRead.View();
    const auto active = firstFaces.Project(numbering);
    const auto activeRead = active.AcquireRead();
    const auto compactFaces = activeRead.View();
    I solidParents = 0, periodicIncidences = 0;
    for (I cell = 0; cell < view.ownedCells; ++cell)
    {
        const I leaf = numbering.CellToLeaf(cell);
        CHECK(view.CellKey(cell) == original.CellKey(leaf));
        const auto a = compactFaces.CellFaces(cell), b = rawFaces.CellFaces(leaf);
        REQUIRE(a.size() == b.size());
        for (I slot = 0; slot < I(a.size()); ++slot)
        {
            const auto &item = a[slot];
            CHECK(item.face == b[slot].face);
            CHECK(item.slot == b[slot].slot);
            CHECK(item.back == b[slot].back);
            CHECK(item.kind == b[slot].kind);
            CHECK(item.zone == b[slot].zone);
            CHECK(view.FaceParentSlot(cell, slot) == original.FaceParentSlot(leaf, slot));
            const auto parent = view.FaceParentSlot(cell, slot);
            const auto rawOther = original.FaceCells(item.face)[1 - parent];
            const auto other = view.FaceCells(item.face)[1 - parent];
            if (rawOther != DNDS::UnInitIndex)
            {
                CHECK(view.CellKey(other) == original.CellKey(rawOther));
                if (numbering.LeafToCell(rawOther) == DNDS::UnInitIndex)
                {
                    CHECK(other >= view.localCells);
                    CHECK_FALSE(compactFaces.IsActive(other));
                    ++solidParents;
                }
                else
                    CHECK(other == numbering.LeafToCell(rawOther));
            }
            if (view.IsPeriodicFace(item.face))
                ++periodicIncidences;
            if (item.kind == O::ActiveFaceKind::Neighbor)
                CHECK(item.neighbor == numbering.LeafToCell(b[slot].neighbor));
        }
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(solidParents, mpi.comm) > 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(periodicIncidences, mpi.comm) > 0);
    const auto allFaces = makeFaces(all);
    bool missing = false;
    for (I leaf = 0; leaf < original.localCells; ++leaf)
        missing |= numbering.LeafToCell(leaf) == DNDS::UnInitIndex;
    if (missing)
        CHECK_THROWS(allFaces.Project(numbering));
    bool firstPresent = false;
    for (I leaf = 0; leaf < original.localCells; ++leaf)
        firstPresent |= rawFaces.IsActive(leaf);
    if (firstPresent)
        CHECK_THROWS(firstFaces.Project(opposite));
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
