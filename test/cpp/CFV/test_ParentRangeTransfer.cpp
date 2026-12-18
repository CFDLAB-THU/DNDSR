#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Transition/ParentRangeTransfer.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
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

TEST_CASE("Parent range migration rejects a malformed prefix collectively")
{
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm);
    std::vector<std::vector<I>> rows(mpi.size);
    rows[mpi.rank] = {0, 1};
    auto route = R::RowTransferPlan::Known(context, 2, 2, rows, rows);
    CHECK_THROWS(DNDS::CFV::ParentRangeTransfer(route, mpi.rank == 0 ? std::vector<I>{0, 3, 2} : std::vector<I>{0, 1, 2}));
    CHECK_NOTHROW(DNDS::CFV::ParentRangeTransfer(route, {0, 0, 2}));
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
