#include "doctest.h"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include <optional>
#include <type_traits>

namespace
{
    namespace C = DNDS::Geom::Cartesian;
    namespace D = DNDS::Geom::DyadicTree;
    namespace R = DNDS::Runtime;
    namespace G = DNDS::Geom;
    namespace O = G::TreeOverset;

    template <class T, size_t width>
    using Fixed = R::ArrayView<const T, R::AccessBoundsChecks, R::FixedRows<width, width>>;
    template <class T>
    using CSR = R::ArrayView<const T, R::AccessBoundsChecks, R::CSRRows>;

    template <int dim>
    constexpr bool CartesianViewContract()
    {
        using V = C::CartesianMeshKernelView<dim>;
        static_assert(std::is_same_v<decltype(V::cellKeys), Fixed<uint32_t, dim + 1>>);
        static_assert(std::is_same_v<decltype(std::declval<const V &>().NumericalKeys()), Fixed<uint32_t, dim + 1>>);
        static_assert(std::is_same_v<decltype(V::faceKeys), Fixed<uint32_t, dim + 2>>);
        static_assert(std::is_same_v<decltype(V::cellFaces), CSR<DNDS::index>>);
        static_assert(std::is_same_v<decltype(V::cellFaceBits), CSR<G::NodePeriodicBits>>);
        static_assert(std::is_same_v<decltype(V::faceCells), Fixed<DNDS::index, 2>>);
        static_assert(std::is_same_v<decltype(V::cellOwners), Fixed<DNDS::index, 2>>);
        static_assert(std::is_same_v<decltype(V::sideOffsets), Fixed<uint8_t, 2 * dim + 1>>);
        static_assert(std::is_same_v<decltype(V::parentMaps), Fixed<uint8_t, 4>>);
        static_assert(std::is_same_v<decltype(V::faceOwners), Fixed<int32_t, 1>>);
        static_assert(std::is_same_v<decltype(V::normalSigns), Fixed<int8_t, 1>>);
        static_assert(std::is_same_v<decltype(V::faceInfo), Fixed<G::ElemInfo, 1>>);
        return true;
    }
    static_assert(CartesianViewContract<2>() && CartesianViewContract<3>());
    static_assert(std::is_same_v<decltype(O::ActiveCellFacesView::active), Fixed<uint8_t, 1>>);
    static_assert(std::is_same_v<decltype(O::ActiveCellFacesView::owned), Fixed<DNDS::index, 1>>);
    static_assert(std::is_same_v<decltype(O::ActiveCellFacesView::faces), CSR<O::ActiveFaceIncidence>>);
    static_assert(std::is_same_v<decltype(O::ActiveCellFacesView::receivers), Fixed<O::ActiveFaceReceiver, 1>>);
    static_assert(std::is_same_v<decltype(C::CartesianSolidMaskView::records), Fixed<C::SolidCellRecord, 1>>);
    static_assert(std::is_same_v<decltype(C::CellActivityView::flags), Fixed<uint8_t, 1>>);

    template <int dim>
    void CheckCartesianHostPlacement(D::SfcOrdering ordering)
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 4, 1, ordering);
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            refine[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0;
        tree = tree.RefineOwned(refine).Balance(4);
        C::CartesianRoot<dim> root;
        root.side = 3;
        root.origin.fill(-2);
        const double angle = .31;
        root.axes[0][0] = std::cos(angle);
        root.axes[0][1] = -std::sin(angle);
        root.axes[1][0] = std::sin(angle);
        root.axes[1][1] = std::cos(angle);
        auto mesh = C::CartesianTreeMesh<dim>::Build(tree, root);
        auto space = C::CartesianCellSpace<dim>::Build(mesh);
        const auto placed = mesh.Placed(R::Device::Host(), R::ExecutionContext::Host());
        const auto placedSpace = space.Placed(R::Device::Host(), R::ExecutionContext::Host());
        CHECK(placed.Publication() == mesh.Publication());
        CHECK(placedSpace.Publication() == space.Publication());
        CHECK(placedSpace.Cells().SameOrder(space.Cells()));
        CHECK_NOTHROW(space.ValidateFor(placed));
        CHECK_THROWS(mesh.AcquireRead(R::ExecutionContext::CUDA(0)));

        const auto source = mesh.AcquireRead();
        auto read = placed.AcquireRead();
        const auto host = source.HostView();
        const auto view = read.View();
        static_assert(std::is_trivially_copyable_v<C::CartesianMeshKernelView<dim>>);
        CHECK(view.cellKeys.data == host.cellKeys.data);
        CHECK(view.cellFaces.data == host.cellFaces.data);
        CHECK(view.publicationIdentity == mesh.Publication().get());
        CHECK_NOTHROW(view.ValidateDevice(R::Device::Host()));
        CHECK_THROWS(read.DeviceView());
        for (DNDS::index cell = 0; cell < view.localCells; ++cell)
        {
            const auto expected = root.WorldBounds(view.CellKey(cell), view.height);
            const auto actual = view.CellBounds(cell);
            for (int axis = 0; axis < dim; ++axis)
            {
                CHECK(actual.lower[axis] == doctest::Approx(expected.lower[axis]));
                CHECK(actual.upper[axis] == doctest::Approx(expected.upper[axis]));
            }
        }
        for (DNDS::index face = 0; face < view.localFaces; ++face)
        {
            C::Point<dim - 1> eta;
            eta.fill(.27);
            const auto expected = root.World(C::ReferencePatch<dim>(view.IntegrationFaceKey(face), view.height).Map(eta));
            const auto actual = view.FacePoint(face, eta);
            for (int axis = 0; axis < dim; ++axis)
                CHECK(actual[axis] == doctest::Approx(expected[axis]));
        }
        {
            auto access = DNDS::Geom::MeshFacade(placedSpace).AcquireRead();
            const auto count = access.VisitKernelTyped([](const auto &typed) -> DNDS::index
                                                       {
                if constexpr (std::is_same_v<std::decay_t<decltype(typed)>, DNDS::Geom::UnstructuredMeshView>)
                    return typed.NumCellProc();
                else
                    return typed.localCells; });
            CHECK(count == view.localCells);
            access.Wait();
            CHECK_THROWS(access.VisitTyped([](const auto &) {}));
        }
        auto moved = std::move(read);
        CHECK_THROWS(read.View());
        CHECK(moved.View().generation == host.generation);
        moved.Wait();
        CHECK_THROWS(moved.View());
        CHECK_THROWS(moved.Complete(R::Completion::Record(R::ExecutionContext::Host())));

        const auto identity = mesh.Publication();
        // Read owns all source buffers even after the last mesh handle dies.
        auto retained = [&]
        {
            auto temporary = C::CartesianTreeMesh<dim>::Build(tree, root);
            CHECK(temporary.Publication() != identity);
            return temporary.AcquireRead();
        }();
        CHECK(retained.HostView().localCells == host.localCells);
        if (host.localCells)
            CHECK(retained.HostView().CellVolume(0) == host.CellVolume(0));
    }
}

TEST_CASE("Cartesian geometry row readers reject mismatched physical shapes, including empty tables")
{
    for (size_t rows : {size_t(0), size_t(2)})
    {
        R::Array<DNDS::index> good(R::RowLayout::Dense(rows, 2));
        R::Array<DNDS::index> wrongWidth(R::RowLayout::Dense(rows, 3));
        R::Array<DNDS::index> paddedPitch(R::RowLayout::Dense(rows, 2, 3));
        R::Array<DNDS::index> ragged(R::RowLayout::Ragged(std::vector<size_t>(rows, 2)));
        R::Array<DNDS::index> padded(R::RowLayout::Padded(std::vector<size_t>(rows, 2), 2));
        const auto a = good.Read(), b = wrongWidth.Read(), c = paddedPitch.Read(), d = ragged.Read(), e = padded.Read();
        const auto fixed = G::ReadGeometryRows<2>(a);
        const auto incidence = G::ReadIncidenceRows(d);
        static_assert(std::is_same_v<std::decay_t<decltype(fixed)>, Fixed<DNDS::index, 2>>);
        static_assert(std::is_same_v<std::decay_t<decltype(incidence)>, CSR<DNDS::index>>);
        CHECK(fixed.RowCount() == rows);
        CHECK(incidence.RowCount() == rows);
        CHECK_THROWS(G::ReadGeometryRows<2>(b));
        CHECK_THROWS(G::ReadGeometryRows<2>(c));
        CHECK_THROWS(G::ReadGeometryRows<2>(d));
        CHECK_THROWS(G::ReadGeometryRows<2>(e));
        CHECK_THROWS(G::ReadIncidenceRows(a));
        CHECK_THROWS(G::ReadIncidenceRows(e));
    }
}

TEST_CASE("Cartesian retained placement shares topology and preserves logical identity")
{
    for (const auto ordering : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckCartesianHostPlacement<2>(ordering);
        CheckCartesianHostPlacement<3>(ordering);
    }
}
