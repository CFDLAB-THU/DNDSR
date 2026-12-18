#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianFVFixture.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "ReconstructionFixture.hpp"
#include "DNDS/MPI/MPI.hpp"

namespace
{
    namespace T = CartesianFVTest;
    namespace F = DNDS::CFV;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    template <int dim>
    void CheckPlan(T::D::SfcOrdering ordering, bool adaptive)
    {
        const auto space = T::Space<dim>(ordering, adaptive);
        const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
        CHECK(plan.IsCartesian());
        CHECK(plan.Dimension() == dim);
        CHECK(plan.Cells().SameOrder(space.Cells()));
        CHECK(plan.Communication()->SharesResource(*space.Mesh().Topology().Context()));
        CHECK(plan.Space().OwnedRows() == space.Cells().NumOwned());
        {
            using Mask = DNDS::Geom::Cartesian::CartesianSolidMask<dim>;
            const auto replacement = Mask::Prepare(space, {});
            (void)plan.CellWorkPartition();
            const auto stage = plan.WithCartesianSolid(replacement);
            CHECK(plan.Space().Same(stage.Space()));
            CHECK_FALSE(plan.SameNumericalDomain(stage));
            CHECK(stage.SameNumericalDomain(stage.WithCartesianSolid(replacement)));
            (void)stage.CellWorkPartition();
            const auto other = T::Space<dim>(ordering, adaptive);
            const auto otherMask = Mask::Prepare(other, {});
            CHECK_THROWS(plan.WithCartesianSolid(otherMask));
        }
        CHECK_THROWS(plan.MeshOwner());
        CHECK_THROWS(plan.CellVolumes());
        CHECK_THROWS(plan.CellCenters());
        CHECK_THROWS(plan.CellScales());
        CHECK_THROWS(plan.FaceQuadrature());
        CHECK_THROWS(plan.FaceOffsets());
        CHECK_THROWS(plan.CellFaceOffsets());
        CHECK_THROWS(plan.VolumeQuadrature(5));
        CHECK_THROWS(plan.BuildCellMaxLenScale());
        CHECK_THROWS(plan.AcquireMeshRead());
        CHECK_THROWS(plan.AcquireRead(R::ExecutionContext::CUDA(0)));
        CHECK_THROWS(plan.GetCellVol(-1));
        CHECK_THROWS(plan.GetCellVol(plan.NumCellProc()));
        const auto geometric = space.Mesh().AcquireRead();
        const auto expected = geometric.View();
        const auto topologyRead = plan.AcquireTopologyRead();
        const auto topology = topologyRead.View();
        for (I face = 0; face < plan.NumFaceProc(); ++face)
        {
            if (topology.FaceCells(face)[1] != DNDS::UnInitIndex)
                CHECK(topology.GetFaceZone(face) == DNDS::Geom::INTERNAL_ZONE);
            else
                CHECK_FALSE(DNDS::Geom::FaceIDIsPeriodic(topology.GetFaceZone(face)));
        }
        auto read = plan.AcquireRead();
        CHECK_THROWS(read.View());
        double ownedVolume = 0;
        read.VisitTyped([&](const auto &metric)
                        {
            using Metric = std::decay_t<decltype(metric)>;
            if constexpr (std::is_same_v<Metric, F::CartesianFiniteVolumeView<dim>>)
            {
                static_assert(std::is_trivially_copyable_v<Metric>);
                metric.ValidateDevice(R::Device::Host());
                CHECK(metric.mesh.cellKeys.data == expected.cellKeys.data);
                CHECK(metric.mesh.cellFaces.offsets == expected.cellFaces.offsets);
                // Shared rule storage is bounded independently of mesh size;
                // every legacy materialization API above rejects this backend.
                CHECK(metric.cellRule.RowCount() <= 64);
                CHECK(metric.faceRule.RowCount() <= 16);
                CHECK(metric.cellPoints.ParentCount() == plan.NumCellProc());
                CHECK(metric.facePoints.ParentCount() == plan.NumFaceProc());
                for (I cell = 0; cell < plan.NumCellProc(); ++cell)
                {
                    const double h = std::ldexp(space.Mesh().Root().side, -int(expected.CellKey(cell).level));
                    T::CheckIntegral<dim>(T::Integrate(metric, cell), h, cell < plan.NumCell());
                    CHECK(metric.GetCellScale(cell) == .5 * h);
                    CHECK(metric.GetCellMaxLenScale(cell) == h);
                    CHECK((metric.GetCellCent(cell) - metric.GetCellBary(cell)).norm() == 0);
                    if (cell < plan.NumCell())
                    {
                        ownedVolume += metric.GetCellVol(cell);
                        CHECK(topology.CellFaces(cell).size() == expected.CellFaces(cell).size());
                    }
                }
            }
            else FAIL("unexpected Cartesian FV typed alternative"); });
        double globalVolume = 0;
        MPI_Allreduce(&ownedVolume, &globalVolume, 1, MPI_DOUBLE, MPI_SUM, plan.Communicator());
        CHECK(globalVolume == doctest::Approx(std::pow(2.5, dim)).epsilon(3e-13));
        const auto split = plan.CellWorkPartition();
        CHECK(split.Core().size() + split.HaloDependent().size() == size_t(plan.NumCell()));
        for (auto row : split.Core())
            for (const auto face : expected.CellFaces(row))
            {
                const auto other = expected.OtherCell(row, face);
                CHECK((other == DNDS::UnInitIndex || other < plan.NumCell()));
            }
        auto field = plan.BuildField(2);
        {
            auto write = field.Owned().Write();
            for (I row = 0; row < plan.NumCell(); ++row)
                for (int col = 0; col < 2; ++col)
                    write.View()(row, col) = 10 * double(plan.Cells().LocalToGlobal(row)) + col;
        }
        plan.BindHalo(field).Begin().Wait();
        {
            const auto ghost = field.Ghost().Read();
            for (I row = 0; row < plan.Cells().NumGhost(); ++row)
                for (int col = 0; col < 2; ++col)
                    CHECK(ghost.View()(row, col) == 10 * double(plan.Cells().LocalToGlobal(plan.NumCell() + row)) + col);
        }
        const auto same = plan.Placed(R::Device::Host(), R::ExecutionContext::Host());
        CHECK(same.Space().Same(plan.Space()));
        CHECK_NOTHROW(same.ValidateField(field, 2));
        auto moved = std::move(read);
        CHECK_THROWS(read.VisitTyped([](const auto &) {}));
        moved.Wait();
        CHECK_THROWS(moved.VisitTyped([](const auto &) {}));
        CHECK_THROWS(moved.Complete(R::Completion::Record(R::ExecutionContext::Host())));
        auto retained = [&]
        {
            const auto temporary = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
            return temporary.AcquireRead();
        }();
        CHECK(retained.VisitTyped([](const auto &metric)
                                  { return metric.NumCellProc(); }) == plan.NumCellProc());
    }
}

TEST_CASE("Cartesian FV arithmetic rules preserve box moments and hanging-face conservation")
{
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckPlan<2>(ordering, adaptive);
            CheckPlan<3>(ordering, adaptive);
        }
}

TEST_CASE("FV facade preserves unstructured typed reads and stored metric getters")
{
    const auto mesh = CFVTest::CartesianHexes(DNDS::MPIInfo(MPI_COMM_WORLD), 2);
    const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(mesh));
    CHECK_FALSE(plan.IsCartesian());
    CHECK(plan.MeshOwner() == mesh);
    const auto read = plan.AcquireRead();
    CHECK(read.VisitTyped([](const auto &metric)
                          { return std::is_same_v<std::decay_t<decltype(metric)>, F::FiniteVolumeHostView>; }));
    const auto stored = plan.CellVolumes().Read();
    for (I cell = 0; cell < plan.NumCellProc(); ++cell)
    {
        CHECK(read.HostView().GetCellVol(cell) == stored.View()(cell, 0));
        CHECK(plan.GetCellVol(cell) == doctest::Approx(.125).epsilon(3e-13));
    }
}

TEST_CASE("Cartesian FV admits arithmetic facilities and rejects unsupported profiles collectively")
{
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, false);
    for (int request = 0; request < 7; ++request)
    {
        CAPTURE(request);
        F::FiniteVolumeMetricOptions options;
        if (request == 0)
            options.axisymmetric = true;
        if (request == 1)
            options.nIterCellSmoothScale = 1;
        if (request == 2)
            options.wbapMirrorZones = {7};
        if (request == 3)
            options.facePenaltyDistances = true;
        if (request == 4)
            options.cellQuadratures.push_back({3, true, true, true});
        if (request == 5)
            options.integrationOrder = 0;
        if (request == 6)
            options.wallDistance.emplace();
        if (request == 1)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.CellSmoothScaleIterations() == 1);
            CHECK(plan.CellSmoothScaleFactors().RowCount() == 0);
            options.nIterCellSmoothScale = -1;
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        }
        else if (request == 6)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            REQUIRE(plan.WallDistance().has_value());
            const auto wall = plan.WallDistance()->AcquireRead();
            const auto view = wall.HostView();
            REQUIRE(view.cellMean.RowCount() == plan.NumCellProc());
            for (DNDS::index cell = 0; cell < plan.NumCellProc(); ++cell)
                CHECK(view.cellMean(cell, 0) == doctest::Approx(DNDS::veryLargeReal));
            options.wallDistance->minimumDistance = -1;
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        }
        else if (request == 2)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            options.wbapMirrorZones = {7, 7};
            const auto same = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.SameBoundaryFlags(same));
            options.wbapMirrorZones = {10};
            const auto other = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK_FALSE(plan.SameBoundaryFlags(other));
        }
        else if (request == 3)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            const auto read = plan.AcquireRead();
            read.VisitTyped([](const auto &view)
                            { CHECK(view.hasFacePenaltyDistances); });
            CHECK_THROWS(plan.FacePenaltyDistances());
        }
        else if (request == 4)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.VolumeQuadrature(3).IsArithmetic());
            CHECK(plan.VolumeQuadrature(3).FullLocal());
            CHECK_THROWS(plan.VolumeQuadrature(3).Points());
        }
        else
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
    }
}

TEST_CASE("Cartesian FV rejects rank-disagreeing quadrature or mirror policy and permits a consistent retry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    if (mpi.size < 2)
    {
        MESSAGE("Cross-rank quadrature and mirror-policy disagreement is exercised by the np2/np4/np8 registrations");
        return;
    }
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, true);
    for (int mismatch = 0; mismatch < 3; ++mismatch)
    {
        F::FiniteVolumeMetricOptions options;
        if (mismatch == 0)
            options.integrationOrder = mpi.rank == 0 ? 3 : 5;
        else if (mismatch == 1)
            options.faceIntegrationOrder = mpi.rank == 0 ? 1 : 5;
        else
            options.wbapMirrorZones = mpi.rank == 0 ? std::vector<int>{7} : std::vector<int>{10};
        CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        options.integrationOrder = 5;
        // Implicit and explicit forms of the same effective rule agree.
        options.faceIntegrationOrder = mpi.rank == 0 ? 0 : 5;
        // geometryOrder has no role in exact affine Cartesian metrics.
        options.geometryOrder = mpi.rank == 0 ? 0 : 3;
        // A retry must replace the disagreeing mirror policy too. Equivalent
        // sets agree despite ordering and duplicate zone entries.
        options.wbapMirrorZones = mpi.rank == 0 ? std::vector<int>{10, 7, 7} : std::vector<int>{7, 10};
        const auto retry = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
        CHECK(retry.NumCellProc() == space.Cells().NumLocal());
        const auto read = retry.AcquireRead();
        CHECK(read.VisitTyped([](const auto &metric)
                              { return metric.NumCellProc(); }) == retry.NumCellProc());
        auto field = retry.BuildField(1);
        CHECK_NOTHROW(retry.BindHalo(field).Begin().Wait());
    }
}

TEST_CASE("Cartesian FV rejects underflowing mapped rules before publishing a plan")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const auto tree = T::D::DistributedDyadicTree<3>::Uniform(context, 2, 0, T::D::SfcOrdering::Morton);
    for (int exponent : {-358, -357})
    {
        T::C::CartesianRoot<3> root;
        root.side = std::ldexp(1., exponent);
        const auto mesh = T::C::CartesianTreeMesh<3>::Build(tree, root);
        const auto space = T::C::CartesianCellSpace<3>::Build(mesh);
        const auto geometric = mesh.AcquireRead();
        if (space.Cells().NumOwned())
        {
            CHECK(geometric.View().CellVolume(0) > 0);
            if (exponent == -358)
                CHECK(geometric.View().CellJacobian(0) == 0);
            else
                CHECK(geometric.View().CellJacobian(0) > 0);
        }
        CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space)));
    }
    const auto mesh = T::C::CartesianTreeMesh<3>::Build(tree, T::C::CartesianRoot<3>{});
    const auto retry = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(T::C::CartesianCellSpace<3>::Build(mesh)));
    CHECK(retry.NumCellProc() >= retry.NumCell());
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const int result = doctest::Context(argc, argv).run();
    DNDS::MPI::Finalize();
    return result;
}
