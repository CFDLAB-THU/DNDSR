#include "CartesianPeriodicFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace T = CartesianPeriodicTest;
    namespace R = T::R;
    using T::I;
    template <int dim>
    struct FaceProbe
    {
        T::Key<dim> other{};
        unsigned side = 0;
        double area = 0, distance = 0;
        T::C::Point<dim> point{}, mapped{}, shifted{}, normal{}, displacement{};
    };
    template <int dim>
    struct CellProbe
    {
        I count = 0;
        std::array<FaceProbe<dim>, 2 * dim * (1 << (dim - 1))> faces{};
    };
    template <int dim>
    __global__ void Probe(T::C::CartesianMeshKernelView<dim> mesh, R::ArrayView<CellProbe<dim>> output)
    {
        const I cell = I(blockIdx.x) * blockDim.x + threadIdx.x;
        if (cell >= mesh.ownedCells)
            return;
        CellProbe<dim> result;
        const auto faces = mesh.CellFaces(cell);
        result.count = I(faces.size());
        for (I slot = 0; slot < result.count; ++slot)
        {
            const I face = faces[slot], other = mesh.OtherCell(cell, face, slot);
            const unsigned parent = mesh.FaceParentSlot(cell, slot);
            auto &value = result.faces[size_t(slot)];
            value.other = mesh.CellKey(other);
            value.side = mesh.FaceInCell(cell, face, slot).boxSide;
            value.area = mesh.FaceGeometry(face).measure;
            value.distance = mesh.NormalDistance(cell, face);
            T::C::Point<dim - 1> eta;
            for (int axis = 0; axis < dim - 1; ++axis)
                eta[axis] = -.37 + .21 * axis;
            value.point = mesh.FacePointInParent(face, parent, eta);
            value.mapped = mesh.CellPoint(cell, mesh.FaceReferenceInCell(cell, face, slot, eta));
            value.shifted = mesh.MapNeighborPoint(face, parent, mesh.FacePointInParent(face, 1 - parent, eta));
            value.normal = mesh.OutwardNormal(cell, face, slot);
            value.displacement = mesh.NeighborCenterDisplacement(cell, slot);
        }
        output(cell, 0) = result;
    }
    template <int dim>
    void Check(T::D::SfcOrdering order, unsigned level, bool adaptive, int ordinal)
    {
        T::Fixture<dim> fixture(order, level, adaptive, true);
        const auto &mesh = fixture.space.Mesh();
        const auto stream = R::CreateCUDAStream(ordinal);
        const auto context = R::ExecutionContext::CUDA(ordinal, stream);
        auto retained = [&]
        { const auto temporary = mesh.Placed(context.device, context); return temporary.AcquireRead(context); }();
        R::Array<CellProbe<dim>> output(R::RowLayout::Dense(mesh.Topology().OwnedCount(), 1), context.device);
        {
            auto write = output.Write(context);
            if (output.RowCount())
                Probe<dim><<<unsigned((output.RowCount() + 63) / 64), 64, 0, R::CUDAStream(context)>>>(retained.View(), write.View());
            REQUIRE(cudaGetLastError() == cudaSuccess);
            const auto completion = R::Completion::Record(context);
            write.Complete(completion);
            retained.Complete(completion);
        }
        const auto host = output.To(R::Device::Host(), context);
        const auto read = host.Read();
        const auto axes = T::Axes(mesh.Root());
        T::Point eta = T::Point::Zero();
        for (int axis = 0; axis < dim - 1; ++axis)
            eta[axis] = -.37 + .21 * axis;
        for (I cell = 0; cell < output.RowCount(); ++cell)
        {
            const auto key = mesh.Topology().OwnedNode(cell);
            auto expected = T::Contacts(key, fixture.keys, mesh.Periodic());
            const auto &value = read.View()(cell, 0);
            REQUIRE(value.count == I(expected.size()));
            for (I slot = 0; slot < value.count; ++slot)
            {
                const auto &face = value.faces[size_t(slot)];
                const auto found = std::find_if(expected.begin(), expected.end(), [&](const auto &contact)
                                                { return contact.side == face.side && contact.other == face.other; });
                REQUIRE(found != expected.end());
                const auto contact = *found;
                expected.erase(found);
                T::Point shift = T::Point::Zero();
                for (int axis = 0; axis < dim; ++axis)
                    shift += mesh.Root().side * contact.image[axis] * axes.col(axis);
                const auto point = contact.PointAt(mesh.Root(), eta);
                const T::Point displacement = T::Center(mesh.Root(), contact.other) + shift - T::Center(mesh.Root(), key);
                const T::Point normal = (contact.side % 2 ? 1 : -1) * axes.col(contact.side / 2);
                CHECK(face.area == doctest::Approx(contact.Area(mesh.Root())).epsilon(4e-13));
                CHECK(face.distance == doctest::Approx(.5 * mesh.Root().side * (std::ldexp(1., -int(key.level)) + std::ldexp(1., -int(contact.other.level)))).epsilon(4e-13));
                for (int axis = 0; axis < dim; ++axis)
                {
                    CHECK(face.point[axis] == doctest::Approx(point[axis]).epsilon(4e-12).scale(1));
                    CHECK(face.mapped[axis] == doctest::Approx(point[axis]).epsilon(4e-12).scale(1));
                    CHECK(face.shifted[axis] == doctest::Approx(point[axis]).epsilon(4e-12).scale(1));
                    CHECK(face.normal[axis] == doctest::Approx(normal[axis]).epsilon(4e-13).scale(1));
                    CHECK(face.displacement[axis] == doctest::Approx(displacement[axis]).epsilon(4e-12).scale(1));
                }
            }
        }
        retained.Wait();
    }
}

TEST_CASE("Cartesian periodic CUDA self and split incidences preserve physical image geometry after owner release")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    REQUIRE(devices > 0);
    const int ordinal = devices == 1 ? 0 : mpi.rank;
    REQUIRE(ordinal < devices);
    REQUIRE(cudaSetDevice(ordinal) == cudaSuccess);
    for (const auto order : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
    {
        Check<2>(order, 0, false, ordinal);
        Check<3>(order, 0, false, ordinal);
        Check<2>(order, 1, true, ordinal);
        Check<3>(order, 1, true, ordinal);
    }
}
