#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "CFV/Detail/CellSmoothScale.hpp"
#include "DNDS/Runtime/Storage/AllocationDiagnostics.hpp"
#include "ReconstructionFixture.hpp"
#include <set>

namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

namespace
{
    template <class T>
    void CheckPayload(const DNDS::CFV::ParentRangeTransfer &route, const R::RowLayout &layout, I width)
    {
        const auto &sourcePrefix = route.SourceOffsets();
        R::Array<T> values(layout);
        {
            auto write = values.Write();
            const auto data = write.View();
            for (I parent = 0; parent < route.Parents().SourceRows(); ++parent)
                for (I point = sourcePrefix[parent]; point < sourcePrefix[parent + 1]; ++point)
                    for (I j = 0; j < width; ++j)
                        data(point, j) = T(1000 * mpi.rank + 100 * parent + 10 * (point - sourcePrefix[parent]) + j);
        }
        auto result = route.Move(values, width);
        CHECK(result.Layout().Kind() == layout.Kind());
        if (!layout.IsVariable())
            CHECK(result.Layout() == layout.WithRowCount(route.DestinationOffsets().back()));
        const auto read = result.Read();
        const auto data = read.View();
        const int previous = (mpi.rank + mpi.size - 1) % mpi.size;
        // Each sender's parents [0,1,2] become [2,0,1], including the empty row.
        const I oldParent[]{2, 0, 1};
        const auto &prefix = route.DestinationOffsets();
        for (I parent = 0; parent < route.Parents().DestinationRows(); ++parent)
            for (I point = prefix[parent]; point < prefix[parent + 1]; ++point)
                for (I j = 0; j < width; ++j)
                    CHECK(data(point, j) == T(1000 * previous + 100 * oldParent[parent] + 10 * (point - prefix[parent]) + j));
    }
}

TEST_CASE("Parent range migration preserves empty children and independent physical formats")
{
    const int next = (mpi.rank + 1) % mpi.size, previous = (mpi.rank + mpi.size - 1) % mpi.size;
    // At np>1 the last rank owns no parents. Its successor receives no rows.
    const I sourceRows = mpi.size > 1 && mpi.rank == mpi.size - 1 ? 0 : 3;
    const I destinationRows = mpi.size > 1 && previous == mpi.size - 1 ? 0 : 3;
    std::vector<std::vector<I>> send(mpi.size), receive(mpi.size);
    if (sourceRows)
        send[next] = {2, 0, 1};
    if (destinationRows)
        receive[previous] = {0, 1, 2};
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm);
    auto parents = R::RowTransferPlan::Known(context, sourceRows, destinationRows, send, receive);
    const std::vector<I> prefix = sourceRows ? std::vector<I>{0, 3, 3, 5} : std::vector<I>{0};
    DNDS::CFV::ParentRangeTransfer route(parents, prefix);
    CHECK(route.DestinationOffsets() == (destinationRows ? std::vector<I>{0, 2, 5, 5} : std::vector<I>{0}));
    CheckPayload<double>(route, R::RowLayout::Dense(prefix.back(), 3), 3);
    CheckPayload<float>(route, R::RowLayout::Dense(prefix.back(), 2, 5), 2);
    CheckPayload<I>(route, R::RowLayout::ColMajor(prefix.back(), 2), 2);
    CheckPayload<I>(route, R::RowLayout::TiledColMajor(prefix.back(), 2, 4), 2);
    CheckPayload<double>(route, R::RowLayout::Padded(std::vector<size_t>(prefix.back(), 2), 4), 2);
}

TEST_CASE("Grouped parent columns retain ghost suffixes and reject an incorrect child count collectively")
{
    const int next = (mpi.rank + 1) % mpi.size, previous = (mpi.rank + mpi.size - 1) % mpi.size;
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm, true);
    std::vector<std::vector<I>> send(mpi.size), receive(mpi.size);
    send[next] = {1, 0};
    receive[previous] = {0, 1};
    auto route = R::RowTransferPlan::Known(context, 2, 2, send, receive);
    R::Array<I> owners(R::RowLayout::Dense(2, 1)), ids(R::RowLayout::Dense(2, 1));
    R::Array<float> input(R::RowLayout::TiledColMajor(3, 2, 4)), output(R::RowLayout::Dense(4, 2, 3));
    {
        auto write = input.Write();
        auto origin = owners.Write();
        auto initial = output.Write();
        for (I i = 0; i < 2; ++i)
            origin.View()(i, 0) = mpi.rank * 2 + i;
        for (I i = 0; i < 3; ++i)
            for (I j = 0; j < 2; ++j)
                write.View()(i, j) = float(10 * mpi.rank + 2 * i + j);
        initial.View()(3, 0) = -1;
    }
    const auto attempt = [&](bool corrupt)
    {
        std::vector<DNDS::CFV::Detail::ParentColumns> pending(3);
        pending[0].Assign(route);
        pending[0].Add(owners, ids, 1);
        pending[2].Assign(route);
        const std::vector<I> from{0, 0, 3}, to{0, corrupt && !mpi.rank ? 2 : 3, 3};
        pending[2].Add(input, output, 2, std::cref(from), std::cref(to));
        DNDS::CFV::Detail::ParentColumns::Exchange(mpi, pending);
    };
    CHECK_THROWS(attempt(true));
    attempt(false);
    const auto read = output.Read();
    const auto parent = ids.Read();
    for (I i = 0; i < 2; ++i)
        CHECK(parent.View()(i, 0) == previous * 2 + 1 - i);
    for (I i = 0; i < 3; ++i)
        for (I j = 0; j < 2; ++j)
            CHECK(read.View()(i, j) == float(10 * previous + 2 * i + j));
    CHECK(read.View()(3, 0) == -1);
}

TEST_CASE("Parent range migration permits rank-local destination strides with collective checks")
{
    const int next = (mpi.rank + 1) % mpi.size, previous = (mpi.rank + mpi.size - 1) % mpi.size;
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm, true);
    std::vector<std::vector<I>> send(mpi.size), receive(mpi.size);
    send[next] = {0};
    receive[previous] = {0};
    DNDS::CFV::ParentRangeTransfer route(R::RowTransferPlan::Known(context, 1, 1, send, receive), {0, 1});
    R::Array<I> source(R::RowLayout::Dense(1, 2));
    {
        auto write = source.Write();
        write.View()(0, 0) = mpi.rank;
        write.View()(0, 1) = mpi.rank + 1;
    }
    const I stride = mpi.rank % 2 ? 3 : 2;
    auto moved = route.Move(source, 2, R::TransferLayout::Table(2, stride));
    CHECK(moved.Layout().Stride() == stride);
    const auto read = moved.Read();
    CHECK(read.View()(0, 0) == previous);
    CHECK(read.View()(0, 1) == previous + 1);
}

TEST_CASE("Fixed cell migration adopts admitted parents and preserves padding and ghost suffixes")
{
    namespace G = DNDS::Geom;
    using Transition = G::PreparedMeshTransition;
    auto source = CFVTest::CartesianHexes(mpi, 2);
    G::MeshTransitionHandle handle(source);
    G::ReorderInput input;
    input.explicitMaps.push_back({G::EntityKind::Cell, std::vector<DNDS::MPI_int>(size_t(source->NumCell()), mpi.size - 1)});
    const std::vector<G::CompanionEntry> fields;
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto batch = Transition::PrepareBatch(context, {Transition::Request{handle, input, fields, 1}});
    batch.PrepareParentRows(mpi, {context});
    DNDS::CFV::DerivedDataTransfer transfer(batch, 0);
    CHECK(&transfer.Cells().SendRows() == &batch.CellRows(0).SendRows());
    const auto next = transfer.Mesh().DestinationMesh();
    const I stride = mpi.rank % 2 ? 2 : 4;
    R::Array<I> target(R::RowLayout::Dense(next->NumCell() + 1, 2, stride));
    R::Array<I> malformed(R::RowLayout::Dense(source->NumCell() + 1, mpi.rank == 0 ? 3 : 2));
    CHECK_THROWS(transfer.CopyCells(malformed, target, 2, "rejected"));
    CHECK(transfer.Records().empty());
    for (bool columns : {false, true})
    {
        R::Array<I> values(columns ? R::RowLayout::ColMajor(source->NumCell() + 1, 2)
                                   : R::RowLayout::Dense(source->NumCell() + 1, 2, 5));
        {
            auto write = values.Write();
            for (I i = 0; i < source->NumCell(); ++i)
                for (I j = 0; j < 2; ++j)
                    write.View()(i, j) = 10 * source->OriginalEntityId(G::EntityKind::Cell, i) + j + 100 * columns;
            auto raw = target.Storage().Write();
            auto flat = raw.View<I>();
            for (size_t i = 0; i < flat.size; ++i)
                flat[i] = -91;
        }
        transfer.CopyCells(values, target, 2, "test/cells");
        const auto raw = target.Storage().Read();
        const auto flat = raw.View<I>();
        for (I i = 0; i < target.RowCount(); ++i)
            for (I j = 0; j < stride; ++j)
            {
                const I expected = i < next->NumCell() && j < 2
                                       ? 10 * next->OriginalEntityId(G::EntityKind::Cell, i) + j + 100 * columns
                                       : -91;
                CHECK(flat[i * stride + j] == expected);
            }
    }
    REQUIRE(transfer.Records().size() == 2);
    for (const auto &record : transfer.Records())
    {
        CHECK(record.migrated);
        CHECK(record.ownedBytes == uint64_t(next->NumCell()) * 2 * sizeof(I));
    }
}

TEST_CASE("Parent range migration rejects a malformed prefix collectively")
{
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm);
    std::vector<std::vector<I>> rows(mpi.size);
    rows[mpi.rank] = {0, 1};
    auto route = R::RowTransferPlan::Known(context, 2, 2, rows, rows);
    CHECK_THROWS(DNDS::CFV::ParentRangeTransfer(route, mpi.rank == 0 ? std::vector<I>{0, 3, 2} : std::vector<I>{0, 1, 2}));
    CHECK_NOTHROW(DNDS::CFV::ParentRangeTransfer(route, {0, 0, 2}));
}

// The batched route uses nonblocking counts. A second single-mesh
// BuildRowTransferPlan for wall flags would issue a blocking Alltoall.
static MPI_Comm wallControl = MPI_COMM_NULL;
static int wallRounds = 0, blockingRoutes = 0, metricGroupVotes = 0;
extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    if (wallControl != MPI_COMM_NULL && comm != wallControl)
        ++metricGroupVotes;
    return PMPI_Allreduce(in, out, count, type, op, comm);
}
extern "C" int MPI_Alltoall(const void *in, int n, MPI_Datatype type, void *out, int m, MPI_Datatype result, MPI_Comm comm)
{
    if (wallControl != MPI_COMM_NULL && n == 1 && m == 1 && type == MPI_INT && result == MPI_INT)
        ++blockingRoutes;
    return PMPI_Alltoall(in, n, type, out, m, result, comm);
}
extern "C" int MPI_Iallreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
    if (comm == wallControl && count == 1 && type == MPI_INT && op == MPI_MIN && in == MPI_IN_PLACE)
        ++wallRounds;
    return PMPI_Iallreduce(in, out, count, type, op, comm, request);
}

TEST_CASE("FV migration matches cold full-local wall geometry and shares sampling prefixes")
{
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](int zone)
                            { return zone == 7; });
    for (bool center : {false, true})
        for (const auto policy : {F::DerivedDataPolicy::Rebuild, F::DerivedDataPolicy::RebuildOperators, F::DerivedDataPolicy::Migrate})
        {
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = options.faceIntegrationOrder = 3;
            options.facePenaltyDistances = true;
            options.nIterCellSmoothScale = 2;
            options.cellQuadratures.push_back({3, false, true, true});
            auto &wall = options.wallDistance.emplace();
            wall.integrationOrder = 3;
            wall.wallZones = {7};
            wall.retainFirstLayer = wall.replaceFirstLayerSamples = true;
            wall.firstLayerMethod = F::FirstLayerWallDistance::HalfMaxNodal;
            wall.centerQuadratureSamples = center;
            auto source = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
            CHECK(source.WallDistance()->CellOffsets().Identity() == source.VolumeQuadrature(3).Offsets().Identity());
            CHECK(source.WallDistance()->FaceOffsets().Identity() == source.FaceOffsets().Identity());
            G::ReorderInput input;
            // Move all owned rows to one rank to cover empty ranks
            // and cells whose formerly ghost-only faces become active.
            input.explicitMaps.push_back({G::EntityKind::Cell, std::vector<DNDS::MPI_int>(size_t(source.NumCell()), mpi.size - 1)});
            G::MeshTransitionHandle handle(mesh);
            auto transition = G::PreparedMeshTransition::Prepare(handle, input, {});
            F::DerivedDataTransfer transfer(transition);
            const auto moved = source.Redistribute(transfer, policy);
            const auto cold = F::FiniteVolumePlan::ConstructMetrics(transition.DestinationMesh(), options);
            const auto compare = [](const auto &a, const auto &b)
            {
                REQUIRE(a.RowCount() == b.RowCount());
                const auto ar = a.Read(), br = b.Read();
                const auto av = ar.View(), bv = br.View();
                for (I i = 0; i < av.RowCount(); ++i)
                    for (I j = 0; j < av.RowSize(i); ++j)
                        CHECK(av(i, j) == doctest::Approx(bv(i, j)).epsilon(3e-13).scale(1));
            };
            compare(moved.CellCenters(), cold.CellCenters());
            compare(moved.CellScales(), cold.CellScales());
            compare(moved.VolumeQuadrature(3).Points(), cold.VolumeQuadrature(3).Points());
            compare(moved.VolumeQuadrature(3).Weights(), cold.VolumeQuadrature(3).Weights());
            compare(moved.WallDistance()->CellValues(), cold.WallDistance()->CellValues());
            compare(moved.WallDistance()->FaceValues(), cold.WallDistance()->FaceValues());
            compare(moved.WallDistance()->CellMeans(), cold.WallDistance()->CellMeans());
            CHECK(moved.WallDistance()->CellOffsets().Identity() == moved.VolumeQuadrature(3).Offsets().Identity());
            CHECK(moved.WallDistance()->FaceOffsets().Identity() == moved.FaceOffsets().Identity());
            if (policy == F::DerivedDataPolicy::Rebuild)
            {
                using Preparation = F::Detail::CellSmoothScalePreparation;
                R::CommunicationContext control(mpi.comm);
                R::EagerEngine engine;
                const auto communication = engine.CreateCPUStream();
                const auto check = [&](const F::FiniteVolumePlan &actual, const F::FiniteVolumePlan &expected)
                {
                    REQUIRE(actual.WallDistance());
                    const auto &a = *actual.WallDistance(), &b = *expected.WallDistance();
                    compare(a.CellValues(), b.CellValues());
                    compare(a.FaceValues(), b.FaceValues());
                    compare(a.CellMeans(), b.CellMeans());
                    CHECK(a.CellOffsets().Identity() == actual.VolumeQuadrature(3).Offsets().Identity());
                    CHECK(a.FaceOffsets().Identity() == actual.FaceOffsets().Identity());
                    const auto x = a.FirstLayerCells().Read(), y = b.FirstLayerCells().Read();
                    REQUIRE(x.View().RowCount() == y.View().RowCount());
                    for (I i = 0; i < x.View().RowCount(); ++i)
                    {
                        CHECK(x.View()(i, 0).cell == y.View()(i, 0).cell);
                        CHECK(x.View()(i, 0).distance == y.View()(i, 0).distance);
                    }
                };
                auto flagsOnly = options;
                flagsOnly.nIterCellSmoothScale = 0;
                flagsOnly.collectivePreflight = false;
                if (mpi.size > 1 && !center)
                {
                    // The binding protocol still checks flags if mesh
                    // preflight is disabled. Failed candidates stay private.
                    auto invalid = flagsOnly;
                    invalid.wallDistance->replaceFirstLayerSamples = mpi.rank != 0;
                    std::vector<std::optional<Preparation>> bad(1);
                    bad[0].emplace(mesh, invalid);
                    CHECK_THROWS(Preparation::Finalize(control, engine, communication, bad));
                    CHECK_THROWS(std::move(*bad[0]).Release());
                }
                blockingRoutes = wallRounds = metricGroupVotes = 0;
                wallControl = control.Communicator();
                std::vector<std::optional<Preparation>> slots(4);
                slots[0].emplace(mesh, flagsOnly);
                if (center)
                {
                    slots[2].emplace(source, transfer);
                    slots[3].emplace(mesh, options);
                }
                const bool prepared = Preparation::Finalize(control, engine, communication, slots);
                wallControl = MPI_COMM_NULL;
                REQUIRE(prepared);
                CHECK(blockingRoutes == 0);
                CHECK(metricGroupVotes == 0);
                CHECK(wallRounds == (center ? 2 : 1));
                check(std::move(*slots[0]).Release(), source);
                CHECK_THROWS(Preparation::Finalize(control, engine, communication, slots));
                if (center)
                    for (int slot : {2, 3})
                    {
                        const auto actual = std::move(*slots[slot]).Release();
                        const auto &expected = slot == 2 ? cold : source;
                        check(actual, expected);
                        compare(actual.CellSmoothScaleFactors(), expected.CellSmoothScaleFactors());
                    }
            }
            uint64_t bytes = 0;
            for (const auto &record : transfer.Records())
                if (record.migrated)
                    bytes += record.ownedBytes;
            if (policy == F::DerivedDataPolicy::Rebuild)
                CHECK(bytes == 0);
            else if (moved.NumCell())
                CHECK(bytes > 0);
            if (std::getenv("DNDS_TEST_MIGRATION_REPORT") && !center && policy == F::DerivedDataPolicy::Migrate)
                std::cout << "GEOMETRY_EVIDENCE " << nlohmann::json{{"rank", mpi.rank}, {"ranks", mpi.size}, {"owned_cells", moved.NumCell()}, {"local_cells", moved.NumCellProc()}, {"owned_payload_bytes", bytes}, {"cell_prefix_bytes", moved.VolumeQuadrature(3).Offsets().Storage().Bytes()}, {"face_prefix_bytes", moved.FaceOffsets().Storage().Bytes()}, {"volume_points_bytes", moved.VolumeQuadrature(3).Points().Storage().Bytes()}, {"volume_weights_bytes", moved.VolumeQuadrature(3).Weights().Storage().Bytes()}, {"wall_cell_values_bytes", moved.WallDistance()->CellValues().Storage().Bytes()}, {"wall_face_values_bytes", moved.WallDistance()->FaceValues().Storage().Bytes()}}.dump() << '\n';
        }
}

TEST_CASE("Optional FV rule extension reuses existing immutable attributes")
{
    namespace F = DNDS::CFV;
    auto mesh = CFVTest::CartesianHexes(mpi, 1);
    F::FiniteVolumeMetricOptions options;
    const auto minimal = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
    CHECK_FALSE(minimal.WallDistance());
    CHECK(minimal.FacePenaltyDistances().RowCount() == 0);
    CHECK_THROWS_AS(minimal.VolumeQuadrature(3), std::out_of_range);
    options.cellQuadratures.push_back({3, true, false, true});
    const auto base = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
    const auto extension = base.WithCellQuadratures({{3, false, true, true}});
    CHECK(base.VolumeQuadrature(3).Points().RowCount() == 0);
    CHECK(extension.VolumeQuadrature(3).Points().RowCount() == base.VolumeQuadrature(3).Weights().RowCount());
    CHECK(base.VolumeQuadrature(3).Offsets().Identity() == extension.VolumeQuadrature(3).Offsets().Identity());
    CHECK(base.VolumeQuadrature(3).Weights().Identity() == extension.VolumeQuadrature(3).Weights().Identity());
    CHECK(base.CellCenters().Identity() == extension.CellCenters().Identity());
    const auto repeated = extension.WithCellQuadratures({{3, false, true, true}});
    CHECK(repeated.VolumeQuadrature(3).Points().Identity() == extension.VolumeQuadrature(3).Points().Identity());
    // An unchanged domain still receives new entity-space/ghost bookkeeping.
    // Geom supplies its identity parent route without a CFV-side mesh mapping.
    DNDS::Geom::MeshTransitionHandle handle(mesh);
    auto transition = DNDS::Geom::PreparedMeshTransition::Prepare(handle, {}, {});
    CHECK(transition.ParentTransfers().count(DNDS::Geom::EntityKind::Cell) == 0);
    F::DerivedDataTransfer transfer(transition);
    const auto unchanged = extension.Redistribute(transfer, F::DerivedDataPolicy::Migrate);
    CHECK(unchanged.NumCell() == extension.NumCell());
    const auto oldValues = extension.CellVolumes().Read(), newValues = unchanged.CellVolumes().Read();
    for (I row = 0; row < extension.NumCell(); ++row)
        CHECK(oldValues.View()(row, 0) == newValues.View()(row, 0));
}

TEST_CASE("Derived migration releases source owners and has one destination geometry allocation")
{
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    for (bool modal : {false, true})
    {
        R::AllocationDiagnostics::Enable(true);
        std::optional<F::FiniteVolumePlan> destination;
        std::optional<F::VariationalReconstructionPlan> reconstruction;
        std::vector<uint64_t> sourceAllocations;
        size_t sourceBytes = 0;
        uint64_t payload = 0;
        double elapsed = 0;
        {
            auto mesh = CFVTest::CartesianHexes(mpi, 2);
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = 3;
            if (modal)
                options.cellQuadratures.push_back({3, false, true, true});
            auto metrics = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
            std::optional<F::VariationalReconstructionPlan> oldRec;
            if (modal)
            {
                F::ReconstructionSettings settings;
                settings.maxOrder = 2;
                settings.intOrder = 3;
                oldRec.emplace(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings));
            }
            const auto before = R::AllocationDiagnostics::Snapshot();
            sourceBytes = before.liveBytes;
            for (const auto &allocation : before.allocations)
                for (const auto &name : allocation.names)
                    if (name.rfind("CFV/", 0) == 0 && allocation.bytes)
                    {
                        sourceAllocations.push_back(allocation.identity);
                        break;
                    }
            G::ReorderInput input;
            input.explicitMaps.push_back({G::EntityKind::Cell,
                                          std::vector<DNDS::MPI_int>(size_t(metrics.NumCell()), (mpi.rank + 1) % mpi.size)});
            G::MeshTransitionHandle handle(mesh);
            const auto start = MPI_Wtime();
            auto transition = G::PreparedMeshTransition::Prepare(handle, input, {});
            F::DerivedDataTransfer transfer(transition);
            destination.emplace(metrics.Redistribute(transfer, F::DerivedDataPolicy::Migrate));
            if (oldRec)
                reconstruction.emplace(oldRec->Redistribute(*destination, transfer, F::DerivedDataPolicy::Migrate));
            for (const auto &record : transfer.Records())
                if (record.migrated)
                    payload += record.ownedBytes;
            transition.Publish();
            elapsed = MPI_Wtime() - start;
        }
        const auto after = R::AllocationDiagnostics::Snapshot();
        std::set<std::string> names;
        for (const auto &allocation : after.allocations)
        {
            CHECK(std::find(sourceAllocations.begin(), sourceAllocations.end(), allocation.identity) == sourceAllocations.end());
            if (allocation.bytes)
                for (const auto &name : allocation.names)
                    if (name.rfind("CFV/", 0) == 0)
                        CHECK(names.insert(name).second);
        }
        if (std::getenv("DNDS_TEST_MIGRATION_REPORT"))
            std::cout << "OWNERSHIP_EVIDENCE " << nlohmann::json{{"rank", mpi.rank}, {"ranks", mpi.size}, {"modal", modal}, {"source_runtime_bytes", sourceBytes}, {"destination_runtime_bytes", after.liveBytes}, {"combined_runtime_peak_bytes", after.peakBytes}, {"owned_payload_bytes", payload}, {"mesh_and_derived_setup_seconds", elapsed}}.dump() << '\n';
        reconstruction.reset();
        destination.reset();
        R::AllocationDiagnostics::Enable(false);
    }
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
