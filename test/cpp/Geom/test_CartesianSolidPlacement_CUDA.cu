#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianSolidPlacementFixture.hpp"
#include <cuda_runtime.h>
#include <optional>
#include <type_traits>

namespace T = SolidPlacementTest;
namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace O = DNDS::Geom::TreeOverset;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static_assert(std::is_trivially_copyable_v<C::CartesianSolidMaskView>);
static_assert(std::is_trivially_copyable_v<C::CellActivityView>);
static_assert(std::is_trivially_copyable_v<O::ActiveCellFacesView>);

__global__ void ProbeSolid(C::CartesianSolidMaskView view, R::ArrayView<T::CellProbe> cells,
                           R::ArrayView<O::ActiveFaceIncidence> faces)
{
    const I row = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < view.faces.localCells)
        cells(row, 0) = T::Probe(view, row);
    if (row < view.faces.ownedCells)
    {
        const auto input = view.faces.CellFaces(row);
        DNDS_HD_assert(input.size() <= faces.Width());
        for (I slot = 0; slot < input.size(); ++slot)
            faces(row, slot) = input[slot];
    }
}

template <int dim>
static void CheckDevice(DNDS::MPIInfo mpi, T::Case kind, D::SfcOrdering order, int ordinal)
{
    const auto space = T::Space<dim>(mpi, kind, order);
    const auto mask = T::Mask(space, kind);
    const auto hostRead = mask.AcquireRead();
    const auto expected = hostRead.HostView();
    const auto stream = R::CreateCUDAStream(ordinal);
    const auto context = R::ExecutionContext::CUDA(ordinal, stream);
    std::optional<C::CartesianSolidMask<dim>> placed(mask.Placed(context.device, context));
    CHECK(placed->Publication() == mask.Publication());
    CHECK(placed->Activity().Publication() == mask.Activity().Publication());
    CHECK(placed->Faces().Publication() == mask.Faces().Publication());
    CHECK_NOTHROW(placed->ValidateFor(space));
    CHECK_NOTHROW(placed->Faces().ValidateFor(space.Cells(), space.Mesh().Publication(), mask.Publication()));
    CHECK_THROWS(placed->AcquireRead());
    CHECK_THROWS(placed->Faces().AcquireRead());
    CHECK_THROWS(placed->Activity().AcquireRead());
    CHECK_THROWS(placed->Activity().Flags());
    CHECK_THROWS(placed->Placed(context.device, R::ExecutionContext::Host()));
    auto read = placed->AcquireRead(context);
    const auto view = read.View();
    CHECK_THROWS(read.HostView());
    CHECK_THROWS(read.Complete(R::Completion::Record(R::ExecutionContext::Host())));
    CHECK(view.publicationIdentity == expected.publicationIdentity);
    CHECK(view.faces.publicationIdentity == expected.faces.publicationIdentity);
    CHECK(view.activity.publicationIdentity == expected.activity.publicationIdentity);
    CHECK(view.generation == expected.generation);
    CHECK((view.records.data != expected.records.data || !view.records.RowCount()));
    {
        const auto same = placed->Placed(context.device, context);
        const auto sameRead = same.AcquireRead(context);
        CHECK(sameRead.View().records.data == view.records.data);
        CHECK(sameRead.View().faces.faces.offsets == view.faces.faces.offsets);
        const auto restored = same.Placed(R::Device::Host(), context);
        CHECK(restored.Publication() == mask.Publication());
        CHECK(restored.Activity().Flags() == mask.Activity().Flags());
        CHECK(restored.AcquireRead().HostView().records.RowCount() == expected.records.RowCount());
    }
    R::Array<T::CellProbe> cells(R::RowLayout::Dense(view.faces.localCells, 1), context.device);
    R::Array<O::ActiveFaceIncidence> faces(R::RowLayout::Dense(view.faces.ownedCells, 2 * dim * (1u << (dim - 1))), context.device);
    {
        auto cellWrite = cells.Write(context);
        auto faceWrite = faces.Write(context);
        if (view.faces.localCells)
            ProbeSolid<<<unsigned((view.faces.localCells + 63) / 64), 64, 0, R::CUDAStream(context)>>>(view, cellWrite.View(), faceWrite.View());
        REQUIRE(cudaGetLastError() == cudaSuccess);
        const auto completion = R::Completion::Record(context);
        read.Complete(completion);
        cellWrite.Complete(completion);
        faceWrite.Complete(completion);
        placed.reset();
        CHECK_THROWS(read.View());
        read.Wait();
    }
    const auto hostCells = cells.To(R::Device::Host(), context);
    const auto hostFaces = faces.To(R::Device::Host(), context);
    const auto actualCells = hostCells.Read();
    const auto actualFaces = hostFaces.Read();
    for (I cell = 0; cell < expected.faces.localCells; ++cell)
    {
        const auto &actual = actualCells.View()(cell, 0);
        const auto wanted = T::Probe(expected, cell);
        CHECK(actual.body == wanted.body);
        CHECK(actual.zone == wanted.zone);
        CHECK(actual.kind == wanted.kind);
        CHECK(actual.active == wanted.active);
        CHECK(actual.faceActive == wanted.faceActive);
        CHECK(actual.ownedActive == wanted.ownedActive);
        CHECK(actual.chi == wanted.chi);
        CHECK(actual.incidences == wanted.incidences);
        if (cell >= expected.faces.ownedCells)
            continue;
        const auto cone = expected.faces.CellFaces(cell);
        for (I slot = 0; slot < cone.size(); ++slot)
        {
            const auto &face = actualFaces.View()(cell, slot);
            CHECK(face.face == cone[slot].face);
            CHECK(face.neighbor == cone[slot].neighbor);
            CHECK(face.slot == cone[slot].slot);
            CHECK(face.zone == cone[slot].zone);
            CHECK(face.kind == cone[slot].kind);
            CHECK(face.back == cone[slot].back);
            CHECK_FALSE(face.IsOverset());
        }
    }
    auto survivor = [&]
    {
        const auto temporary = mask.Placed(context.device, context);
        return temporary.AcquireRead(context);
    }();
    auto moved = std::move(survivor);
    CHECK_THROWS(survivor.View());
    {
        auto cellWrite = cells.Write(context);
        auto faceWrite = faces.Write(context);
        if (expected.faces.localCells)
            ProbeSolid<<<unsigned((expected.faces.localCells + 63) / 64), 64, 0, R::CUDAStream(context)>>>(moved.View(), cellWrite.View(), faceWrite.View());
        REQUIRE(cudaGetLastError() == cudaSuccess);
        const auto completion = R::Completion::Record(context);
        moved.Complete(completion);
        cellWrite.Complete(completion);
        faceWrite.Complete(completion);
        moved.Wait();
    }
}

TEST_CASE("Static Cartesian solid metadata is retained and identical on CUDA")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    REQUIRE(devices > 0);
    const int ordinal = devices == 1 ? 0 : mpi.rank;
    REQUIRE(ordinal < devices);
    REQUIRE(cudaSetDevice(ordinal) == cudaSuccess);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (const auto kind : {T::Case::Fluid, T::Case::Hole, T::Case::Band, T::Case::Mixed})
        {
            CheckDevice<2>(mpi, kind, order, ordinal);
            CheckDevice<3>(mpi, kind, order, ordinal);
        }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    const int result = doctest::Context(argc, argv).run();
    MPI_Finalize();
    return result;
}
