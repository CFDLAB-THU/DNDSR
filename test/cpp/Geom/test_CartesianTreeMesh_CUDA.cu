#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Cartesian/CartesianActiveSpace.hpp"
#include <cuda_runtime.h>
#include <optional>

namespace
{
    namespace C = DNDS::Geom::Cartesian;
    namespace D = DNDS::Geom::DyadicTree;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    template <int dim>
    __global__ void ProbeDefaultConstruction(R::ArrayView<double> output)
    {
        const C::CartesianRoot<dim> direct;
        const C::CartesianMeshKernelView<dim> nested;
        for (I row = 0; row < 2; ++row)
        {
            const auto &root = row ? nested.root : direct;
            for (int axis = 0; axis < dim; ++axis)
            {
                output(row, axis) = root.origin[axis];
                for (int other = 0; other < dim; ++other)
                    output(row, dim + axis * dim + other) = root.axes[axis][other];
            }
            constexpr int metadata = dim + dim * dim;
            output(row, metadata) = root.side;
            output(row, metadata + 1) = row ? nested.height : 0;
            output(row, metadata + 2) = row ? nested.ownedCells : 0;
            output(row, metadata + 3) = row ? nested.localCells : 0;
            output(row, metadata + 4) = row ? nested.generation : 0;
            output(row, metadata + 5) = row ? nested.cellKeys.RowCount() : 0;
            output(row, metadata + 6) = 73 + row;
        }
    }

    template <int dim>
    void CheckDefaultConstruction(int ordinal)
    {
        constexpr int metadata = dim + dim * dim;
        R::Array<double> seed(R::RowLayout::Dense(2, metadata + 7));
        {
            auto write = seed.Write();
            for (I row = 0; row < 2; ++row)
                for (I column = 0; column < metadata + 7; ++column)
                    write.View()(row, column) = -97;
        }
        const auto stream = R::CreateCUDAStream(ordinal);
        const auto context = R::ExecutionContext::CUDA(ordinal, stream);
        auto output = seed.To(context.device, context);
        {
            auto write = output.Write(context);
            ProbeDefaultConstruction<dim><<<1, 1, 0, R::CUDAStream(context)>>>(write.View());
            REQUIRE(cudaGetLastError() == cudaSuccess);
            write.Complete(R::Completion::Record(context));
        }
        const auto host = output.To(R::Device::Host(), context);
        const auto read = host.Read();
        for (I row = 0; row < 2; ++row)
        {
            for (int axis = 0; axis < dim; ++axis)
            {
                CHECK(read.View()(row, axis) == 0);
                for (int other = 0; other < dim; ++other)
                    CHECK(read.View()(row, dim + axis * dim + other) == (axis == other ? 1 : 0));
            }
            CHECK(read.View()(row, metadata) == 1);
            for (I column = metadata + 1; column <= metadata + 5; ++column)
                CHECK(read.View()(row, column) == 0);
            CHECK(read.View()(row, metadata + 6) == 73 + row);
        }
    }

    template <int dim>
    struct CellProbe
    {
        std::array<uint32_t, dim> anchor{};
        unsigned level = 0;
        std::array<double, dim> center{}, point{}, reference{}, lower{}, upper{}, closedNormal{};
        double volume = 0, jacobian = 0, faceArea = 0, divergence = 0, mapError = 0;
        I incidences = 0, neighborSum = 0, subfaceSum = 0, owner = -1, ownerLocal = -1;
    };
    template <int dim>
    struct FaceProbe
    {
        std::array<uint32_t, dim> anchor{};
        std::array<double, dim> center{}, point{}, normal{};
        std::array<C::Point<dim>, dim - 1> tangents{};
        double measure = 0, jacobian = 0;
        I first = 0, second = 0;
        int zone = 0;
        unsigned level = 0, axis = 0;
    };

    template <int dim>
    DNDS_DEVICE_CALLABLE CellProbe<dim> ProbeCell(C::CartesianMeshKernelView<dim> view, I cell)
    {
        CellProbe<dim> result;
        const auto key = view.CellKey(cell);
        result.anchor = key.anchor;
        result.level = key.level;
        result.center = view.CellCenter(cell);
        C::Point<dim> reference;
        for (int axis = 0; axis < dim; ++axis)
            reference[axis] = .13 * (axis + 1);
        result.point = view.CellPoint(cell, reference);
        result.reference = view.CellReference(cell, result.point);
        const auto bounds = view.CellBounds(cell);
        result.lower = bounds.lower;
        result.upper = bounds.upper;
        result.volume = view.CellVolume(cell);
        result.jacobian = view.CellJacobian(cell);
        result.owner = view.cellOwners(cell, 0);
        result.ownerLocal = view.cellOwners(cell, 1);
        if (cell >= view.ownedCells)
            return result;
        const auto incidence = view.Incidence();
        for (unsigned side = 0; side < 2u * dim; ++side)
        {
            for (const auto face : view.FacesOnBoxSide(cell, side))
            {
                ++result.incidences;
                const auto other = view.OtherCell(cell, face);
                const auto map = view.FaceInCell(cell, face);
                result.neighborSum += other >= 0 ? other + 1 : 0;
                result.subfaceSum += map.subface;
                const auto geometry = view.FaceGeometry(face);
                const auto normal = view.OutwardNormal(cell, face);
                result.faceArea += geometry.measure;
                for (int axis = 0; axis < dim; ++axis)
                {
                    result.closedNormal[axis] += normal[axis] * geometry.measure;
                    result.divergence += geometry.center[axis] * normal[axis] * geometry.measure;
                }
                C::Point<dim - 1> eta;
                for (auto &value : eta)
                    value = -.23;
                const auto expected = view.FacePoint(face, eta);
                const auto actual = view.CellPoint(cell, view.FaceReferenceInCell(cell, face, eta));
                for (int axis = 0; axis < dim; ++axis)
                    result.mapError += std::abs(expected[axis] - actual[axis]);
            }
        }
        DNDS_HD_assert(result.incidences == incidence.CellFaces(cell).size());
        return result;
    }

    template <int dim>
    DNDS_DEVICE_CALLABLE FaceProbe<dim> ProbeFace(C::CartesianMeshKernelView<dim> view, I face)
    {
        FaceProbe<dim> result;
        const auto key = view.IntegrationFaceKey(face);
        const auto geometry = view.FaceGeometry(face);
        const auto parents = view.FaceCells(face);
        result.anchor = key.anchor;
        result.axis = key.axis;
        result.level = key.level;
        result.first = parents[0];
        result.second = parents[1];
        result.center = geometry.center;
        result.normal = geometry.normal;
        result.measure = geometry.measure;
        result.jacobian = view.FaceJacobian(face);
        result.tangents = view.FaceTangents(face);
        result.zone = view.Incidence().GetFaceZone(face);
        C::Point<dim - 1> eta;
        for (auto &value : eta)
            value = .37;
        result.point = view.FacePoint(face, eta);
        return result;
    }

    template <int dim>
    __global__ void ProbeMesh(C::CartesianMeshKernelView<dim> view,
                              R::ArrayView<CellProbe<dim>> cells, R::ArrayView<FaceProbe<dim>> faces)
    {
        const I row = I(blockIdx.x) * blockDim.x + threadIdx.x;
        if (row < view.localCells)
            cells(row, 0) = ProbeCell(view, row);
        if (row < view.localFaces)
            faces(row, 0) = ProbeFace(view, row);
    }

    template <class Array>
    void Near(const Array &actual, const Array &expected)
    {
        for (size_t i = 0; i < actual.size(); ++i)
            CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(3e-12).scale(1));
    }

    template <int dim>
    void CheckProjectedPlacement(const C::CartesianCellSpace<dim> &space, R::ExecutionContext context)
    {
        std::vector<uint8_t> flags(size_t(space.Cells().NumOwned()));
        for (size_t row = 0; row < flags.size(); ++row)
            flags[row] = row % 2 == 0;
        const auto numbering = C::CartesianCellNumbering::Build(space.Cells(), flags);
        const auto projected = C::CartesianActiveSpace<dim>::Build(space, numbering);
        const auto hostRead = projected.AcquireRead();
        const auto want = hostRead.View();
        REQUIRE(want.projectedCells);
        const bool wasTracking = R::AllocationDiagnostics::Enabled();
        if (!wasTracking)
            R::AllocationDiagnostics::Enable();
        const auto before = R::AllocationDiagnostics::Snapshot();
        const auto placed = projected.Placed(context.device, context);
        const auto after = R::AllocationDiagnostics::Snapshot();
        if (!wasTracking)
            R::AllocationDiagnostics::Enable(false);
        bool projectedKeys = false;
        for (const auto &record : after.allocations)
        {
            if (record.device != context.device || std::any_of(before.allocations.begin(), before.allocations.end(),
                                                               [&](const auto &old)
                                                               { return old.identity == record.identity; }))
                continue;
            for (const auto &name : record.names)
            {
                projectedKeys |= name == "Geom/Cartesian/ActiveSpace/cellKeys";
                for (const auto *shadow : {"cellKeys", "cellOwners", "cellFaces", "faceCells", "sideOffsets", "cellFacePeriodicBits"})
                    CHECK(name.find(std::string("Geom/Cartesian/TreeMesh/") + shadow) != 0);
            }
        }
        CHECK(projectedKeys);
        CHECK(placed.LeafSpace().Mesh().GetDevice() == R::Device::Host());
        auto read = placed.AcquireRead(context);
        CHECK(read.View().publicationIdentity == want.publicationIdentity);
        R::Array<CellProbe<dim>> cells(R::RowLayout::Dense(want.localCells, 1), context.device);
        R::Array<FaceProbe<dim>> faces(R::RowLayout::Dense(want.localFaces, 1), context.device);
        {
            auto cellWrite = cells.Write(context);
            auto faceWrite = faces.Write(context);
            const I rows = std::max(want.localCells, want.localFaces);
            if (rows)
                ProbeMesh<<<unsigned((rows + 63) / 64), 64, 0, R::CUDAStream(context)>>>(read.View(), cellWrite.View(), faceWrite.View());
            REQUIRE(cudaGetLastError() == cudaSuccess);
            const auto done = R::Completion::Record(context);
            read.Complete(done);
            cellWrite.Complete(done);
            faceWrite.Complete(done);
        }
        const auto hostCells = cells.To(R::Device::Host(), context);
        const auto hostFaces = faces.To(R::Device::Host(), context);
        const auto cr = hostCells.Read();
        const auto fr = hostFaces.Read();
        for (I cell = 0; cell < want.localCells; ++cell)
        {
            const auto expected = ProbeCell(want, cell);
            const auto got = cr.View()(cell, 0);
            CHECK(got.anchor == expected.anchor);
            CHECK(got.ownerLocal == expected.ownerLocal);
            CHECK(got.neighborSum == expected.neighborSum);
            Near(got.center, expected.center);
        }
        for (I face = 0; face < want.localFaces; ++face)
        {
            const auto expected = ProbeFace(want, face);
            const auto got = fr.View()(face, 0);
            CHECK(got.first == expected.first);
            CHECK(got.second == expected.second);
            CHECK(got.zone == expected.zone);
        }
    }

    template <int dim>
    void CheckDeviceMesh(D::SfcOrdering order, bool adaptive, int ordinal)
    {
        const auto communication = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(communication, 4, adaptive ? 1 : 0, order);
        if (adaptive)
        {
            std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
                refine[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0;
            tree = tree.RefineOwned(refine).Balance(4);
            tree = tree.Repartition(tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1)));
        }
        C::CartesianRoot<dim> root;
        root.side = 2.5;
        root.origin.fill(-1.7);
        const double angle = .41;
        root.axes[0][0] = std::cos(angle);
        root.axes[0][1] = -std::sin(angle);
        root.axes[1][0] = std::sin(angle);
        root.axes[1][1] = std::cos(angle);
        if (order == D::SfcOrdering::Hilbert)
            for (auto &row : root.axes)
                row[0] = -row[0];
        std::array<int32_t, 2 * dim> zones;
        for (unsigned side = 0; side < zones.size(); ++side)
            zones[side] = int32_t(7 + side);
        const auto mesh = C::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones);
        const auto host = mesh.AcquireRead();
        const auto expected = host.View();
        const auto space = C::CartesianCellSpace<dim>::Build(mesh);
        const auto stream = R::CreateCUDAStream(ordinal);
        const auto context = R::ExecutionContext::CUDA(ordinal, stream);
        const auto device = context.device;
        if (adaptive)
            CheckProjectedPlacement(space, context);
        std::optional<C::CartesianCellSpace<dim>> placed(space.Placed(device, context));
        CHECK(placed->Publication() == space.Publication());
        CHECK(placed->Mesh().Publication() == mesh.Publication());
        CHECK_NOTHROW(space.ValidateFor(placed->Mesh()));
        CHECK_THROWS(placed->Mesh().AcquireRead());
        CHECK_THROWS(placed->Mesh().Placed(device, R::ExecutionContext::Host()));
        const auto same = placed->Mesh().Placed(device, context);
        auto read = placed->Mesh().AcquireRead(context);
        const auto view = read.DeviceView();
        const auto repeated = same.AcquireRead(context);
        CHECK(view.cellKeys.data == repeated.View().cellKeys.data);
        CHECK(view.cellFaces.offsets == repeated.View().cellFaces.offsets);
        CHECK((view.cellKeys.data != expected.cellKeys.data || !view.localCells));
        CHECK(view.generation == expected.generation);
        CHECK(view.publicationIdentity == expected.publicationIdentity);
        CHECK_THROWS(read.HostView());
        CHECK_THROWS(read.Complete(R::Completion::Record(R::ExecutionContext::Host())));
        {
            auto facade = DNDS::Geom::MeshFacade(*placed).AcquireRead(DNDS::Geom::MeshReadRequirements::CellFlux(), context);
            const auto count = facade.VisitKernelTyped([](const auto &typed) -> I
                                                       {
                if constexpr (std::is_same_v<std::decay_t<decltype(typed)>, DNDS::Geom::UnstructuredMeshView>)
                    return typed.NumCellProc();
                else
                    return typed.localCells; });
            CHECK(count == expected.localCells);
            CHECK_THROWS(facade.HostView());
        }
        R::Array<CellProbe<dim>> cells(R::RowLayout::Dense(view.localCells, 1), device);
        R::Array<FaceProbe<dim>> faces(R::RowLayout::Dense(view.localFaces, 1), device);
        {
            auto cellWrite = cells.Write(context);
            auto faceWrite = faces.Write(context);
            const I rows = std::max(view.localCells, view.localFaces);
            if (rows)
                ProbeMesh<<<unsigned((rows + 63) / 64), 64, 0, R::CUDAStream(context)>>>(view, cellWrite.View(), faceWrite.View());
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
        const auto a = hostCells.Read();
        const auto b = hostFaces.Read();
        for (I row = 0; row < expected.localCells; ++row)
        {
            const auto want = ProbeCell(expected, row);
            const auto &got = a.View()(row, 0);
            CHECK(got.anchor == want.anchor);
            CHECK(got.level == want.level);
            CHECK(got.owner == want.owner);
            CHECK(got.ownerLocal == want.ownerLocal);
            CHECK(got.incidences == want.incidences);
            CHECK(got.neighborSum == want.neighborSum);
            CHECK(got.subfaceSum == want.subfaceSum);
            Near(got.center, want.center);
            Near(got.point, want.point);
            Near(got.reference, want.reference);
            Near(got.lower, want.lower);
            Near(got.upper, want.upper);
            CHECK(got.volume == doctest::Approx(want.volume));
            CHECK(got.jacobian == doctest::Approx(want.jacobian));
            CHECK(got.mapError < 1e-12);
            if (row < expected.ownedCells)
            {
                CHECK(got.incidences <= 2 * dim * (1 << (dim - 1)));
                CHECK(got.divergence == doctest::Approx(dim * got.volume).epsilon(3e-12).scale(1));
                CHECK(got.faceArea == doctest::Approx(2 * dim * std::pow(expected.CellSide(row), dim - 1)));
                for (auto component : got.closedNormal)
                    CHECK(std::abs(component) < 1e-12);
            }
        }
        for (I row = 0; row < expected.localFaces; ++row)
        {
            const auto want = ProbeFace(expected, row);
            const auto &got = b.View()(row, 0);
            CHECK(got.anchor == want.anchor);
            CHECK(got.level == want.level);
            CHECK(got.axis == want.axis);
            CHECK(got.zone == want.zone);
            CHECK(got.first == want.first);
            CHECK(got.second == want.second);
            Near(got.center, want.center);
            Near(got.point, want.point);
            Near(got.normal, want.normal);
            for (int tangent = 0; tangent < dim - 1; ++tangent)
                Near(got.tangents[tangent], want.tangents[tangent]);
            CHECK(got.measure == doctest::Approx(want.measure));
            CHECK(got.jacobian == doctest::Approx(want.jacobian));
        }
        const auto restored = same.Placed(R::Device::Host(), context);
        CHECK(restored.Publication() == mesh.Publication());
        const auto restoredRead = restored.AcquireRead();
        CHECK(restoredRead.HostView().localCells == expected.localCells);
        // A read alone retains a separately placed topology after its last
        // public owner dies. Moving that read transfers all lease ownership.
        auto onlyRead = [&]
        {
            const auto temporary = mesh.Placed(device, context);
            return temporary.AcquireRead(context);
        }();
        auto retained = std::move(onlyRead);
        CHECK_THROWS(onlyRead.View());
        {
            auto cellWrite = cells.Write(context);
            auto faceWrite = faces.Write(context);
            const I rows = std::max(expected.localCells, expected.localFaces);
            if (rows)
                ProbeMesh<<<unsigned((rows + 63) / 64), 64, 0, R::CUDAStream(context)>>>(retained.View(), cellWrite.View(), faceWrite.View());
            REQUIRE(cudaGetLastError() == cudaSuccess);
            const auto completion = R::Completion::Record(context);
            retained.Complete(completion);
            cellWrite.Complete(completion);
            faceWrite.Complete(completion);
            retained.Wait();
        }
    }
}

TEST_CASE("Cartesian CUDA topology and analytic geometry match retained host publications")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    REQUIRE(devices > 0);
    // The np2 CTest launcher isolates one physical device per rank. np1 can
    // select its first visible device without modifying any other GPU process.
    const int ordinal = devices == 1 ? 0 : mpi.rank;
    REQUIRE(ordinal < devices);
    REQUIRE(cudaSetDevice(ordinal) == cudaSuccess);
    CheckDefaultConstruction<2>(ordinal);
    CheckDefaultConstruction<3>(ordinal);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckDeviceMesh<2>(order, adaptive, ordinal);
            CheckDeviceMesh<3>(order, adaptive, ordinal);
        }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    const int result = doctest::Context(argc, argv).run();
    MPI_Finalize();
    return result;
}
