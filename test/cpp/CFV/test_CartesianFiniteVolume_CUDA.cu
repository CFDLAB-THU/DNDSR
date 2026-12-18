#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianFVFixture.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace T = CartesianFVTest;
    namespace F = DNDS::CFV;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    template <int dim>
    __global__ void Integrate(F::CartesianFiniteVolumeView<dim> metric, R::ArrayView<T::IntegralProbe> result)
    {
        const I row = I(blockIdx.x) * blockDim.x + threadIdx.x;
        if (row < metric.NumCellProc())
            result(row, 0) = T::Integrate(metric, row);
    }
    template <int dim>
    void CheckDevice(T::D::SfcOrdering ordering, bool adaptive, int ordinal)
    {
        const auto space = T::Space<dim>(ordering, adaptive);
        const auto host = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
        const auto geometricRead = space.Mesh().AcquireRead();
        const auto geometry = geometricRead.View();
        const auto stream = R::CreateCUDAStream(ordinal);
        const auto context = R::ExecutionContext::CUDA(ordinal, stream);
        const auto placed = host.Placed(context.device, context);
        CHECK(placed.Device() == context.device);
        CHECK(placed.Space().Same(host.Space()));
        CHECK(placed.Cells().SameOrder(host.Cells()));
        CHECK(placed.CellWorkPartition().Core() == host.CellWorkPartition().Core());
        CHECK(placed.CellWorkPartition().HaloDependent() == host.CellWorkPartition().HaloDependent());
        CHECK_THROWS(placed.AcquireRead());
        const auto same = placed.Placed(context.device, context);
        CHECK(same.Space().Same(placed.Space()));
        auto field = placed.BuildField(3);
        CHECK_NOTHROW(placed.ValidateField(field, 3));
        CHECK(field.Device() == context.device);
        R::Array<T::IntegralProbe> output(R::RowLayout::Dense(placed.NumCellProc(), 1), context.device);
        // Only the read survives this temporary placed plan. Its mesh and
        // shared reference rules must remain valid until the declared event.
        auto read = [&]
        {
            const auto temporary = host.Placed(context.device, context);
            return temporary.AcquireRead(context);
        }();
        CHECK_THROWS(read.HostView());
        CHECK_THROWS(read.Complete(R::Completion::Record(R::ExecutionContext::Host())));
        {
            auto write = output.Write(context);
            read.VisitTyped([&](const auto &metric)
                            {
                using Metric = std::decay_t<decltype(metric)>;
                if constexpr (!std::is_same_v<Metric, F::FiniteVolumeHostView>)
                {
                    metric.ValidateDevice(context.device);
                    if (metric.NumCellProc())
                        Integrate<<<unsigned((metric.NumCellProc() + 63) / 64), 64, 0, R::CUDAStream(context)>>>(metric, write.View());
                }
                else FAIL("Cartesian device plan yielded an unstructured view"); });
            REQUIRE(cudaGetLastError() == cudaSuccess);
            const auto completion = R::Completion::Record(context);
            read.Complete(completion);
            write.Complete(completion);
            read.Wait();
        }
        CHECK_THROWS(read.VisitTyped([](const auto &) {}));
        const auto downloaded = output.To(R::Device::Host(), context);
        const auto result = downloaded.Read();
        for (I cell = 0; cell < host.NumCellProc(); ++cell)
        {
            const double side = std::ldexp(2.5, -int(geometry.CellKey(cell).level));
            T::CheckIntegral<dim>(result.View()(cell, 0), side, cell < host.NumCell());
        }
        const auto restored = placed.Placed(R::Device::Host(), context);
        CHECK(restored.Space().Same(host.Space()));
        const auto restoredRead = restored.AcquireRead();
        CHECK(restoredRead.VisitTyped([](const auto &metric)
                                      { return metric.NumCellProc(); }) == host.NumCellProc());
    }
}

TEST_CASE("Cartesian FV CUDA arithmetic matches analytic moments and retained placement")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    REQUIRE(devices > 0);
    const int ordinal = devices == 1 ? 0 : mpi.rank;
    REQUIRE(ordinal < devices);
    REQUIRE(cudaSetDevice(ordinal) == cudaSuccess);
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckDevice<2>(ordering, adaptive, ordinal);
            CheckDevice<3>(ordering, adaptive, ordinal);
        }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const int result = doctest::Context(argc, argv).run();
    DNDS::MPI::Finalize();
    return result;
}
