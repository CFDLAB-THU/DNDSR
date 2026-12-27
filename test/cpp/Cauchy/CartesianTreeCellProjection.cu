#include "CartesianTreeCellFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace T = CartesianTreeCellTest;
    template <class Cells>
    __global__ void Project(Cells cells, T::R::ArrayView<double> output)
    {
        const T::I cell = T::I(blockIdx.x) * blockDim.x + threadIdx.x;
        if (cell < cells.NumCellProc())
        {
            output(cell, 0) = cells.GetCellVol(cell);
            output(cell, 1) = cells.IsActive(cell) ? 1 : 0;
            output(cell, 2) = cell < cells.NumCell() ? 1 : 0;
        }
    }
    template <int dim>
    void CheckProjection()
    {
        for (T::Solid solid : {T::Solid::Low, T::Solid::All})
        {
            T::Fixture<dim> fixture(true, solid, dim - 1, true, false);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto host = DNDS::CFV::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask);
            const auto stream = T::R::CreateCUDAStream(T::TestDevice().ordinal);
            const auto context = T::R::ExecutionContext::CUDA(T::TestDevice().ordinal, stream);
            // The numerical projection is copied by value while its enclosing
            // read pins the placed geometry/activity through asynchronous work.
            auto read = [&]
            {
                const auto temporary = host.Placed(context.device, context);
                return temporary.AcquireRead(context);
            }();
            T::R::Array<double> output(T::R::RowLayout::Dense(T::I(g.active.size()), 3), context.device);
            CHECK_THROWS(read.Complete(T::R::Completion::Record(T::R::ExecutionContext::Host())));
            {
                auto write = output.Write(context);
                read.VisitCells([&](const auto &cells)
                                {
                    cells.ValidateDevice(context.device);
                    CHECK(cells.NumCell() == g.physical.owned);
                    CHECK(cells.NumCellProc() == T::I(g.active.size()));
                    if (cells.NumCellProc())
                        Project<<<unsigned((cells.NumCellProc() + 63) / 64), 64, 0, T::R::CUDAStream(context)>>>(cells, write.View()); });
                REQUIRE(cudaGetLastError() == cudaSuccess);
                const auto complete = T::R::Completion::Record(context);
                read.Complete(complete);
                write.Complete(complete);
                read.Wait();
            }
            CHECK_THROWS(read.VisitCells([](const auto &) {}));
            const auto values = T::Read(output);
            for (T::I cell = 0; cell < values.rows(); ++cell)
            {
                CHECK(values(cell, 0) == doctest::Approx(T::Volume(g, cell)).epsilon(2e-13));
                CHECK(values(cell, 1) == g.active[size_t(cell)]);
                CHECK(values(cell, 2) == (cell < g.physical.owned));
            }
        }
    }
}

TEST_CASE("Cartesian device cell projection retains arithmetic volumes and activity through completion")
{
    CheckProjection<2>();
    CheckProjection<3>();
}
