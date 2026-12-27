#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Detail/ReconstructionPreparation.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "ReconstructionFixture.hpp"
#include "DNDS/Algebra/DofAlgebra.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Communication/MPIProgress.hpp"
#include "../Geom/NativeMeshOverlapFixture.hpp"
#include <future>

namespace C = DNDS::CFV;
namespace G = DNDS::Geom;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

namespace
{
    bool checkingVRMigration = false;
    int subgroupReductions = 0;
    void CountMigrationReduction(MPI_Comm comm)
    {
        if (!checkingVRMigration)
            return;
        int relation = MPI_UNEQUAL;
        PMPI_Comm_compare(mpi.comm, comm, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
            ++subgroupReductions;
    }
}
extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    CountMigrationReduction(comm);
    return PMPI_Allreduce(in, out, count, type, op, comm);
}
extern "C" int MPI_Iallreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
    CountMigrationReduction(comm);
    return PMPI_Iallreduce(in, out, count, type, op, comm, request);
}

static void Fill(C::FVField &field, double offset)
{
    auto write = field.Owned().Write();
    for (I iRow = 0; iRow < field.Owned().RowCount(); ++iRow)
        for (I component = 0; component < field.Width(); ++component)
            write.View()(iRow, component) = offset + 0.01 * (iRow + 5 * mpi.rank + component);
}
static void Equal(const C::FVField &left, const C::FVField &right)
{
    auto a = left.Owned().Read(), b = right.Owned().Read();
    for (I iRow = 0; iRow < left.Owned().RowCount(); ++iRow)
        for (I component = 0; component < left.Width(); ++component)
            CHECK(a.View()(iRow, component) == doctest::Approx(b.View()(iRow, component)).epsilon(1e-13));
}

TEST_CASE("Grouped VR migration preserves raw and normalized tables with fallback and idle ranks")
{
    using Preparation = C::Detail::ReconstructionPreparation;
    MPI_Comm members = MPI_COMM_NULL;
    const bool active = mpi.size < 3 || mpi.rank != mpi.size - 1;
    MPI_Comm_split(mpi.comm, active ? 0 : MPI_UNDEFINED, -mpi.rank, &members);
    std::vector<std::optional<Preparation::Input>> slots(5);
    const auto build = [&]
    {
        subgroupReductions = 0;
        checkingVRMigration = true;
        auto result = Preparation::Build(mpi, slots);
        checkingVRMigration = false;
        CHECK(subgroupReductions == 0);
        for (size_t i = 0; i < slots.size(); ++i)
            CHECK(bool(result[i]) == bool(slots[i]));
        return result;
    };
    if (!active)
    {
        build();
        return;
    }
    {
        const DNDS::MPIInfo group(members);
        auto mesh = CFVTest::CartesianHexes(group, 2);
        const auto metrics = C::FiniteVolumePlan::ConstructMetrics(mesh, 3);
        C::ReconstructionSettings settings;
        settings.intOrder = 3;
        const auto full = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        auto raw = settings;
        raw.storage.representation = "raw";
        raw.storage.inverseTriangle = true;
        raw.storage.rawBPrecision = raw.storage.inversePrecision = "fp32";
        raw.storage.aosRowPadding = 8;
        const auto caps = C::ReconstructionCapabilities::ForSweeps(false);
        const auto packed = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, raw, caps, {}, true);
        auto coupled = raw;
        coupled.storage.faceCoupling = true;
        const auto fallback = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, coupled, caps, {}, true);

        G::ReorderInput order;
        if (group.size == 1)
        {
            std::vector<I> reversed(size_t(metrics.NumCell()));
            for (I i = 0; i < metrics.NumCell(); ++i)
                reversed[i] = metrics.NumCell() - i - 1;
            order.localPermutations.emplace(G::EntityKind::Cell, std::move(reversed));
        }
        else
            order.explicitMaps.push_back({G::EntityKind::Cell, std::vector<DNDS::MPI_int>(size_t(metrics.NumCell()), (group.rank + 1) % group.size)});
        G::MeshTransitionHandle handle(mesh);
        auto transition = G::PreparedMeshTransition::Prepare(handle, order, {});
        const auto next = C::FiniteVolumePlan::ConstructMetrics(transition.DestinationMesh(), 3);
        C::DerivedDataTransfer normalized(transition), matrices(transition), rebuilt(transition), requested(transition);
        const auto registerSource = [&](size_t slot, const auto &source, auto &transfer)
        {
            slots[slot].emplace(Preparation::Input{next, source.Settings(), source.Capabilities(), {}, false, std::ref(transfer), nullptr, std::cref(source)});
        };
        registerSource(0, full, normalized);
        registerSource(2, packed, matrices);
        registerSource(3, fallback, rebuilt);
        slots[4].emplace(Preparation::Input{next, settings, full.Capabilities(), {}, false, std::ref(requested)});
        auto result = build();
        const auto migrated = [](const auto &transfer, const char *field)
        {
            for (const auto &record : transfer.Records())
                if (record.field == field)
                    return record.migrated;
            return false;
        };
        CHECK(migrated(normalized, "CFV/VR/matrixAInvB"));
        CHECK(migrated(normalized, "CFV/VR/inverseConditions"));
        CHECK(migrated(matrices, "CFV/VR/rawMatrixB32"));
        CHECK(migrated(matrices, "CFV/VR/localInverse32"));
        CHECK(migrated(matrices, "CFV/VR/rawBoundaryInjection"));
        REQUIRE(rebuilt.Records().size() == 1);
        CHECK(rebuilt.Records().front().reason == "face-coupled or recreated face family");
        REQUIRE(requested.Records().size() == 1);
        CHECK(requested.Records().front().reason == "operator rebuild policy");
        const auto fresh = C::VariationalReconstructionPlan::ConstructRecCoeff(next, raw, caps, {}, true);
        auto mean = next.BuildField(1);
        Fill(mean, 1.);
        next.BindHalo(mean).Begin().Wait();
        const auto sweep = [&](const auto &plan)
        {
            auto coefficients = plan.BuildCoefficients(1);
            auto work = plan.BuildWorkspace(1);
            auto boundary = plan.BuildBoundaryValues(1);
            Fill(coefficients, .13);
            {
                auto write = boundary.values.Write();
                for (I q = 0; q < boundary.values.RowCount(); ++q)
                    write.View()(q, 0) = 1.1 + .001 * q;
            }
            plan.BindHalo(coefficients).Begin().Wait();
            plan.DoReconstructionIter(mean, coefficients, work, boundary);
            return coefficients;
        };
        const auto compare = [&](const auto &actual, const auto &reference)
        {
            const auto a = actual.GetInverseDiagnostics(), b = reference.GetInverseDiagnostics();
            CHECK(a.cells == 8);
            CHECK(a.rankCounts == b.rankCounts);
            CHECK(a.maxCondition == doctest::Approx(b.maxCondition));
            const auto values = sweep(actual), expected = sweep(reference);
            const auto x = values.Owned().Read(), y = expected.Owned().Read();
            for (I i = 0; i < x.View().RowCount(); ++i)
                for (I j = 0; j < I(values.Width()); ++j)
                    CHECK(x.View()(i, j) == doctest::Approx(y.View()(i, j)).scale(1).epsilon(1e-11));
        };
        compare(result[0].value(), result[4].value());
        compare(result[2].value(), fresh);
        slots.clear();
    }
    MPI_Comm_free(&members);
}

TEST_CASE("Jacobi and WBAP core work overlaps real direct MPI and preserves unsplit results")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics);
    auto mean = metrics.BuildField(2);
    auto reference = plan.BuildWorkspace(2), split = plan.BuildWorkspace(2);
    auto referenceCoefficients = plan.BuildCoefficients(2), splitCoefficients = plan.BuildCoefficients(2);
    Fill(mean, 1);
    Fill(referenceCoefficients, 0.2);
    Fill(splitCoefficients, 0.2);
    auto boundary = plan.BuildBoundaryValues(2);
    {
        auto write = boundary.values.Write();
        for (I row = 0; row < boundary.values.RowCount(); ++row)
            for (I component = 0; component < 2; ++component)
                write.View()(row, component) = 1 + component;
    }
    auto meanHalo = metrics.BindHalo(mean);
    auto referenceHalo = metrics.BindHalo(referenceCoefficients), splitHalo = metrics.BindHalo(splitCoefficients);
    meanHalo.Begin().Wait();
    referenceHalo.Begin().Wait();
    plan.DoReconstructionIter(mean, referenceCoefficients, reference, boundary);
    {
        auto pendingMean = meanHalo.Begin();
        auto pendingRec = splitHalo.Begin();
        // Even if MPI finishes quickly, active operation leases remain until
        // completion is observed. Core therefore proves no ghost reads/writes.
        plan.DoReconstructionIterTo(mean, splitCoefficients, split, boundary, C::ReconstructionRegion::Core);
        if (mpi.size > 1 && mean.Owned().RowCount() > 0)
            CHECK_THROWS(plan.CommitReconstruction(splitCoefficients, split)); // owned send input still pinned
        pendingMean.Wait();
        pendingRec.Wait();
    }
    plan.DoReconstructionIterTo(mean, splitCoefficients, split, boundary, C::ReconstructionRegion::HaloDependent);
    plan.CommitReconstruction(splitCoefficients, split);
    Equal(referenceCoefficients, splitCoefficients);
    for (int order = plan.Settings().maxOrder; order >= 1; --order)
    {
        referenceHalo.Begin().Wait();
        plan.DoLimiterWBAP_3Order(referenceCoefficients, reference, order);
        auto pending = splitHalo.Begin();
        plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, order, std::nullopt, C::ReconstructionRegion::Core);
        pending.Wait();
        plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, order, std::nullopt, C::ReconstructionRegion::HaloDependent);
        plan.CommitReconstruction(splitCoefficients, split);
        Equal(referenceCoefficients, splitCoefficients);
    }
    R::Array<double> indicator(R::RowLayout::Dense(metrics.NumCell(), 1));
    {
        auto write = indicator.Write();
        for (I row = 0; row < metrics.NumCell(); ++row)
            write.View()(row, 0) = -1;
    }
    plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, 1, std::nullopt, C::ReconstructionRegion::All, std::cref(indicator), 0);
    plan.CommitReconstruction(splitCoefficients, split);
    Equal(referenceCoefficients, splitCoefficients); // inactive is exact passthrough
    referenceHalo.Begin().Wait();
    splitHalo.Begin().Wait();
    plan.DoLimiterWBAP_3Order(referenceCoefficients, reference, 1);
    {
        auto write = indicator.Write();
        for (I row = 0; row < metrics.NumCell(); ++row)
            write.View()(row, 0) = 0;
    }
    plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, 1, std::nullopt, C::ReconstructionRegion::All, std::cref(indicator), 0);
    plan.CommitReconstruction(splitCoefficients, split);
    Equal(referenceCoefficients, splitCoefficients); // equality activates
    CHECK_THROWS(plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, 1, std::nullopt, C::ReconstructionRegion::All, std::nullopt,
                                             std::numeric_limits<double>::quiet_NaN()));
    if (metrics.NumCell())
    {
        {
            auto write = indicator.Write();
            write.View()(0, 0) = std::numeric_limits<double>::quiet_NaN();
        }
        CHECK_THROWS(plan.DoLimiterWBAP_3OrderTo(splitCoefficients, split, 1, std::nullopt, C::ReconstructionRegion::All, std::cref(indicator), 0));
    }
}

TEST_CASE("Core-first SOR uses a separate frozen send snapshot during split execution")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    C::ReconstructionSettings settings;
    settings.SORInstead = true;
    settings.coreFirst = true;
    auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
    auto mean = metrics.BuildField(1), snapshot = metrics.BuildField(plan.NRecDOF());
    auto reference = plan.BuildWorkspace(1), split = plan.BuildWorkspace(1);
    auto referenceCoefficients = plan.BuildCoefficients(1), splitCoefficients = plan.BuildCoefficients(1);
    Fill(mean, 1);
    Fill(snapshot, 0.2);
    Fill(referenceCoefficients, 0.2);
    Fill(splitCoefficients, 0.2);
    auto boundary = plan.BuildBoundaryValues(1);
    {
        auto write = boundary.values.Write();
        for (I row = 0; row < boundary.values.RowCount(); ++row)
            write.View()(row, 0) = 1;
    }
    metrics.BindHalo(mean).Begin().Wait();
    metrics.BindHalo(referenceCoefficients).Begin().Wait();
    plan.DoReconstructionIter(mean, referenceCoefficients, reference, boundary);
    auto snapshotHalo = metrics.BindHalo(snapshot);
    auto pending = snapshotHalo.Begin();
    plan.DoReconstructionIterTo(mean, snapshot, split, boundary, C::ReconstructionRegion::Core);
    pending.Wait();
    plan.DoReconstructionIterTo(mean, snapshot, split, boundary, C::ReconstructionRegion::HaloDependent);
    // The To operator fills update scratch. Publish only after both regions,
    // exactly as the production split path does, before observing coefficients.
    plan.CommitReconstruction(splitCoefficients, split);
    Equal(referenceCoefficients, splitCoefficients);
}

TEST_CASE("One-cell OpenMP SOR blocks reduce to Jacobi with frozen cross-block reads" *
          doctest::skip(DNDS::OMP::DistributedThreads() == 1))
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 6);
    const auto state = fixture.mesh->CurrentNativeState();
    const I owned = state->NumOwned(G::EntityKind::Cell);
    std::vector<I> starts;
    for (I iCell = 0; iCell <= owned; ++iCell)
        starts.push_back(iCell);
    if (!owned)
        starts.push_back(0);
    auto mesh = G::UnstructuredMesh::FromNative(mpi, state->WithLocalPartitions(std::move(starts)));
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(mesh);
    C::ReconstructionSettings settings;
    settings.coreFirst = true;
    const auto jacobi = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
    settings.SORInstead = true;
    const auto sor = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
    auto means = metrics.BuildField(5);
    auto input = jacobi.BuildCoefficients(5);
    auto a = jacobi.BuildCoefficients(5), b = sor.BuildCoefficients(5);
    auto workA = jacobi.BuildWorkspace(5), workB = sor.BuildWorkspace(5);
    auto boundaryA = jacobi.BuildBoundaryValues(5), boundaryB = sor.BuildBoundaryValues(5);
    Fill(means, 1);
    Fill(input, .03);
    metrics.BindHalo(means).Begin().Wait();
    metrics.BindHalo(input).Begin().Wait();
    jacobi.DoReconstructionIterTo(means, input, workA, boundaryA);
    sor.DoReconstructionIterTo(means, input, workB, boundaryB, C::ReconstructionRegion::Core);
    sor.DoReconstructionIterTo(means, input, workB, boundaryB, C::ReconstructionRegion::HaloDependent);
    jacobi.CommitReconstruction(a, workA);
    sor.CommitReconstruction(b, workB);
    Equal(a, b);
}

TEST_CASE("CPU raw VR retains only selected matrix precision across a split sweep")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    C::ReconstructionSettings settings;
    settings.storage.representation = "raw";
    settings.storage.inverseTriangle = true;
    settings.storage.faceCoupling = true;
    const auto caps = C::ReconstructionCapabilities::ForSweeps(false);
    auto reference = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, caps);
    const auto tableBytes = [](const auto &plan, const char *name)
    {
        for (const auto &table : plan.StorageReport().tables)
            if (table.name == name)
                return table.payloadBytes;
        return uint64_t(0);
    };
    auto mean = metrics.BuildField(2);
    Fill(mean, 1);
    metrics.BindHalo(mean).Begin().Wait();
    const auto sweep = [&](const auto &plan, bool queued)
    {
        auto coefficients = plan.BuildCoefficients(2);
        auto work = plan.BuildWorkspace(2);
        auto boundary = plan.BuildBoundaryValues(2);
        Fill(coefficients, 0.2);
        {
            auto write = boundary.values.Write();
            for (I row = 0; row < boundary.values.RowCount(); ++row)
                for (I component = 0; component < 2; ++component)
                    write.View()(row, component) = 1 + component;
        }
        metrics.BindHalo(coefficients).Begin().Wait();
        if (queued)
        {
            R::EagerEngine engine(0, std::make_shared<R::AccessTrackingContext>());
            auto stream = engine.CreateCPUStream();
            for (const auto region : {C::ReconstructionRegion::Core, C::ReconstructionRegion::HaloDependent})
                plan.SubmitReconstructionIterTo(engine, stream, mean, coefficients, work, boundary, region);
            plan.SubmitCommitReconstruction(engine, stream, coefficients, work);
            engine.Synchronize();
        }
        else
            plan.DoReconstructionIter(mean, coefficients, work, boundary);
        return coefficients;
    };
    auto doubleCoefficients = sweep(reference, false);
    for (const auto &choice : {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}})
    {
        settings.storage.rawBPrecision = choice.first ? "fp32" : "fp64";
        settings.storage.inversePrecision = choice.second ? "fp32" : "fp64";
        auto packed = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, caps, {}, true);
        CHECK(tableBytes(packed, "rawMatrixB32") * 2 == (choice.first ? tableBytes(reference, "rawMatrixB") : 0));
        CHECK(tableBytes(packed, "localInverse32") * 2 == (choice.second ? tableBytes(reference, "localInverse") : 0));
        CHECK(tableBytes(packed, "rawMatrixB") == (choice.first ? 0 : tableBytes(reference, "rawMatrixB")));
        CHECK(tableBytes(packed, "localInverse") == (choice.second ? 0 : tableBytes(reference, "localInverse")));
        auto immediate = sweep(packed, false);
        auto queued = sweep(packed, true);
        Equal(immediate, queued);
        auto expected = doubleCoefficients.Owned().Read(), actual = queued.Owned().Read();
        for (I row = 0; row < actual.View().RowCount(); ++row)
            for (I component = 0; component < queued.Width(); ++component)
                CHECK(actual.View()(row, component) == doctest::Approx(expected.View()(row, component)).epsilon(2e-5));
    }
}

TEST_CASE("CFV split operators share eager ordering across inline and worker CPU launchers")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics);
    auto mean = metrics.BuildField(1);
    auto reference = plan.BuildWorkspace(1);
    auto referenceCoefficients = plan.BuildCoefficients(1);
    Fill(mean, 1);
    Fill(referenceCoefficients, 0.3);
    auto boundary = plan.BuildBoundaryValues(1);
    {
        auto write = boundary.values.Write();
        for (I row = 0; row < boundary.values.RowCount(); ++row)
            write.View()(row, 0) = 1;
    }
    auto meanHalo = metrics.BindHalo(mean);
    meanHalo.Begin().Wait();
    metrics.BindHalo(referenceCoefficients).Begin().Wait();
    plan.DoReconstructionIter(mean, referenceCoefficients, reference, boundary);
    for (auto workers : {size_t(0), size_t(2)})
    {
        auto split = plan.BuildWorkspace(1);
        auto splitCoefficients = plan.BuildCoefficients(1);
        Fill(splitCoefficients, 0.3);
        auto halo = metrics.BindHalo(splitCoefficients);
        R::EagerEngine engine(workers, std::make_shared<R::AccessTrackingContext>());
        auto core = engine.CreateCPUStream(), ring = engine.CreateCPUStream();
        R::MPIProgress progress;
        // Register MPI with the same checked-access context as its consumers.
        // An immediate Begin() keeps a host-visible send lease until Drain(),
        // so queuing the later owned write before Drain() is correctly refused
        // when MPI has not already completed. The checked bridge records the
        // communication frontier imported by ring.WaitFor below.
        const auto communication = progress.Import(halo.BeginChecked(core));
        // Repeating a pure out-of-place core pass increases its work while
        // preserving the exact same numerical reference result. Each record
        // retains its operands and declares reads/writes at submission.
        for (int repeat = 0; repeat < 8; ++repeat)
            plan.SubmitReconstructionIterTo(engine, core, mean, splitCoefficients, split, boundary,
                                            C::ReconstructionRegion::Core);
        ring.WaitFor(core.Record());
        ring.WaitFor(communication);
        plan.SubmitReconstructionIterTo(engine, ring, mean, splitCoefficients, split, boundary,
                                        C::ReconstructionRegion::HaloDependent);
        plan.SubmitCommitReconstruction(engine, ring, splitCoefficients, split);
        progress.Drain();
        engine.Synchronize();
        Equal(referenceCoefficients, splitCoefficients);
        auto limitedReference = plan.BuildWorkspace(1);
        auto limitedReferenceCoefficients = plan.BuildCoefficients(1);
        DNDS::Algebra::Copy(limitedReferenceCoefficients, referenceCoefficients);
        for (int order = plan.Settings().maxOrder; order >= 1; --order)
        {
            metrics.BindHalo(limitedReferenceCoefficients).Begin().Wait();
            halo.Begin().Wait();
            plan.DoLimiterWBAP_3Order(limitedReferenceCoefficients, limitedReference, order);
            plan.SubmitLimiterWBAP_3OrderTo(engine, ring, splitCoefficients, split, order, std::nullopt,
                                            C::ReconstructionRegion::All);
            plan.SubmitCommitReconstruction(engine, ring, splitCoefficients, split);
            engine.Synchronize();
            Equal(limitedReferenceCoefficients, splitCoefficients);
        }
    }
}

TEST_CASE("Queued CPU reconstruction and WBAP retain operands through chained publications")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    for (bool sor : {false, true})
    {
        CAPTURE(sor);
        C::ReconstructionSettings settings;
        settings.SORInstead = sor;
        settings.coreFirst = true;
        auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const I components = 2, width = components * plan.NRecDOF();
        const auto shape = sor ? R::RowLayout::TiledColMajor(0, width, 8)
                               : R::RowLayout::ColMajor(0, width, {32, 1});
        auto mean = metrics.BuildField(components);
        auto reference = plan.BuildCoefficients(components, shape), queued = plan.BuildCoefficients(components, shape);
        auto target = plan.BuildCoefficients(components, shape);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1));
        auto referenceWork = plan.BuildWorkspace(components, shape), queuedWork = plan.BuildWorkspace(components, shape);
        auto boundary = plan.BuildBoundaryValues(components);
        auto transform = plan.BuildQueuedFaceTransform(0, 1);
        auto referenceTransform = plan.BuildFaceTransform(0, 1);
        Fill(mean, 1);
        Fill(reference, .03);
        Fill(queued, .03);
        Fill(target, .07);
        metrics.BindHalo(mean).Begin().Wait();
        metrics.BindHalo(reference).Begin().Wait();
        metrics.BindHalo(queued).Begin().Wait();
        {
            auto values = boundary.values.Write();
            auto penalty = alpha.Write();
            for (I iCell = 0; iCell < metrics.NumCell(); ++iCell)
                penalty.View()(iCell, 0) = .3;
            for (I iRow = 0; iRow < boundary.values.RowCount(); ++iRow)
                for (I component = 0; component < components; ++component)
                    values.View()(iRow, component) = 1 + .1 * component;
            auto left = referenceTransform.forward.Write(), right = referenceTransform.inverse.Write();
            for (I iFace = 0; iFace < metrics.NumFaceProc(); ++iFace)
            {
                left.View()(iFace, 0) = 2;
                right.View()(iFace, 0) = .5;
            }
        }
        plan.FinalizeFaceTransform(referenceTransform);
        plan.DoReconstructionIter(mean, reference, referenceWork, boundary);
        plan.DoLimiterWBAP_3Order(reference, referenceWork, 1, std::cref(referenceTransform));
        // Both paths deliberately retain the same frozen ghost snapshot: this
        // test isolates local queued publications from MPI exchange scheduling.
        plan.DoReconstructionIterLimitedTo(mean, reference, referenceWork, boundary, target, alpha);
        plan.CommitReconstruction(reference, referenceWork);
        for (I workers : {I(0), I(2)})
        {
            CAPTURE(workers);
            Fill(queued, .03);
            R::Array<double> observed(R::RowLayout::Dense(metrics.NumCell(), width));
            R::EagerEngine engine(size_t(workers), std::make_shared<R::AccessTrackingContext>());
            auto stream = engine.CreateCPUStream();
            struct QueueGate
            {
                std::promise<void> promise;
                bool released = false;
                void Release()
                {
                    if (!released)
                    {
                        released = true;
                        promise.set_value();
                    }
                }
                ~QueueGate() { Release(); }
            } gate; // releases before engine teardown even if submission fails
            if (workers)
            {
                auto ready = gate.promise.get_future().share();
                engine.Submit(stream, [ready](R::ExecutionContext)
                              { ready.wait(); });
            }
            R::SubmitArrays(engine, stream, [](R::ExecutionContext, auto left, auto right)
                            {
                for (I iFace = 0; iFace < left.RowCount(); ++iFace)
                {
                    left(iFace, 0) = 2;
                    right(iFace, 0) = .5;
                } }, R::Write(transform.forward), R::Write(transform.inverse));
            plan.SubmitReconstructionIterTo(engine, stream, mean, queued, queuedWork, boundary, C::ReconstructionRegion::Core);
            plan.SubmitReconstructionIterTo(engine, stream, mean, queued, queuedWork, boundary, C::ReconstructionRegion::HaloDependent);
            plan.SubmitCommitReconstruction(engine, stream, queued, queuedWork);
            plan.SubmitLimiterWBAP_3OrderTo(engine, stream, queued, queuedWork, 1, std::cref(transform));
            plan.SubmitCommitReconstruction(engine, stream, queued, queuedWork);
            plan.SubmitReconstructionIterLimitedTo(engine, stream, mean, queued, queuedWork, boundary, target, alpha);
            plan.SubmitCommitReconstruction(engine, stream, queued, queuedWork);
            R::SubmitArrays(engine, stream, [](R::ExecutionContext, auto source, auto output)
                            {
                for (I iRow = 0; iRow < source.RowCount(); ++iRow)
                    for (I component = 0; component < source.RowSize(iRow); ++component)
                        output(iRow, component) = source(iRow, component); }, R::Read(queued.Owned()), R::Write(observed));
            if (workers)
            {
                // Scheduled table reads must keep the same mutation exclusion
                // as the former immediate scopes while the worker is blocked.
                CHECK_THROWS(mean.Owned().Write());
                CHECK_THROWS(fixture.mesh->versions.BeginMutation(R::Change::Geometry));
            }
            gate.Release();
            engine.Synchronize();
            CHECK(mean.Owned().Storage().IsIdle());
            Equal(reference, queued);
            auto expected = reference.Owned().Read(), actual = observed.Read();
            for (I iRow = 0; iRow < observed.RowCount(); ++iRow)
                for (I component = 0; component < width; ++component)
                    CHECK(actual.View()(iRow, component) == doctest::Approx(expected.View()(iRow, component)).epsilon(1e-13));
        }
    }
}

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    MPI_Finalize();
    return result;
}

TEST_CASE("CPU FV reconstruction limiter and linear actions agree across mixed DOF physical layouts")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, false);
    auto metrics = C::FiniteVolumePlan::ConstructMetrics(fixture.mesh);
    for (bool sor : {false, true})
    {
        C::ReconstructionSettings settings;
        settings.maxOrder = 3;
        settings.SORInstead = sor;
        settings.coreFirst = true;
        auto plan = C::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const I components = 5, width = plan.NRecDOF() * components;
        auto referenceMean = metrics.BuildField(components);
        auto reference = plan.BuildWorkspace(components);
        auto referenceCoefficients = plan.BuildCoefficients(components);
        auto boundary = plan.BuildBoundaryValues(components);
        Fill(referenceMean, 1.0);
        Fill(referenceCoefficients, .02);
        {
            auto write = boundary.values.Write();
            for (I iRow = 0; iRow < boundary.values.RowCount(); ++iRow)
                for (I iComp = 0; iComp < components; ++iComp)
                    write.View()(iRow, iComp) = 1 + .1 * iComp;
        }
        for (int format = 0; format < 2; ++format)
        {
            CAPTURE(sor);
            CAPTURE(format);
            Fill(referenceCoefficients, .02);
            const auto recShape = format == 0 ? R::RowLayout::ColMajor(0, width, {32, 1}) : R::RowLayout::TiledColMajor(0, width, 8);
            auto mean = metrics.BuildField(format == 0 ? R::RowLayout::TiledColMajor(0, components, 8) : R::RowLayout::ColMajor(0, components, {32, 1}));
            auto work = plan.BuildWorkspace(components, recShape);
            auto coefficients = plan.BuildCoefficients(components, recShape);
            Fill(mean, 1.0);
            Fill(coefficients, .02);
            auto refMeanHalo = metrics.BindHalo(referenceMean), meanHalo = metrics.BindHalo(mean);
            auto refHalo = metrics.BindHalo(referenceCoefficients), halo = metrics.BindHalo(coefficients);
            refMeanHalo.Begin().Wait();
            meanHalo.Begin().Wait();
            for (int iteration = 0; iteration < 4; ++iteration)
            {
                refHalo.Begin().Wait();
                halo.Begin().Wait();
                plan.DoReconstructionIter(referenceMean, referenceCoefficients, reference, boundary);
                plan.DoReconstructionIter(mean, coefficients, work, boundary);
                Equal(referenceCoefficients, coefficients);
            }
            auto transform = plan.BuildFaceTransform(0, components);
            for (int order = settings.maxOrder; order >= 1; --order)
            {
                refHalo.Begin().Wait();
                halo.Begin().Wait();
                plan.DoLimiterWBAP_3Order(referenceCoefficients, reference, order, std::cref(transform));
                plan.DoLimiterWBAP_3Order(coefficients, work, order, std::cref(transform));
                Equal(referenceCoefficients, coefficients);
            }
            refHalo.Begin().Wait();
            halo.Begin().Wait();
            auto refResult = metrics.BuildField(width), result = metrics.BuildField(recShape);
            plan.ApplyLinearOperator(referenceCoefficients, refResult);
            plan.ApplyLinearOperator(coefficients, result);
            Equal(refResult, result);
            plan.BuildRightHandSide(referenceMean, boundary, refResult);
            plan.BuildRightHandSide(mean, boundary, result);
            Equal(refResult, result);
            plan.ApplyLocalPreconditioner(referenceCoefficients, refResult);
            plan.ApplyLocalPreconditioner(coefficients, result);
            Equal(refResult, result);
        }
    }
}
