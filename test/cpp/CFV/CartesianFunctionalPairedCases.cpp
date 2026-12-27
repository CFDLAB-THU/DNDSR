#include "doctest.h"
#include "CartesianFunctionalFixture.hpp"
#include "../Geom/NativePeriodicFixtures.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <Eigen/LU>

namespace
{
    namespace T = CartesianFunctionalTest;
    namespace S = T::S;
    namespace F = T::F;
    namespace G = T::G;
    namespace R = T::R;
    using I = T::I;
    using Matrix = T::Matrix;

    template <int dim>
    std::shared_ptr<G::UnstructuredMesh> ActiveBoxes(const T::Fixture<dim> &fixture)
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        constexpr I nodesPerAxis = 5;
        const I totalNodes = dim == 2 ? 25 : 125;
        const auto node = [](I x, I y, I z)
        { return x + nodesPerAxis * (y + nodesPerAxis * z); };
        const auto grid = [](I id)
        { return std::array<I, 3>{id % nodesPerAxis, (id / nodesPerAxis) % nodesPerAxis, id / (nodesPerAxis * nodesPerAxis)}; };
        std::vector<std::vector<I>> cones, boundaries;
        std::vector<int> zones;
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        G::Elem::Element element{dim == 2 ? G::Elem::Quad4 : G::Elem::Hex8};
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
            if (fixture.geometry.leafActive[size_t(cell)])
            {
                const auto key = mesh.CellKey(cell);
                REQUIRE(key.level == 2);
                const I step = I(1) << (mesh.height - key.level);
                const I x = key.anchor[0] / step, y = key.anchor[1] / step, z = dim == 3 ? key.anchor[2] / step : 0;
                cones.push_back({node(x, y, z), node(x + 1, y, z), node(x + 1, y + 1, z), node(x, y + 1, z)});
                if constexpr (dim == 3)
                    cones.back().insert(cones.back().end(), {node(x, y, z + 1), node(x + 1, y, z + 1), node(x + 1, y + 1, z + 1), node(x, y + 1, z + 1)});
                for (int localFace = 0; localFace < element.GetNumFaces(); ++localFace)
                {
                    std::vector<I> face(dim == 2 ? 2 : 4);
                    element.ExtractFaceNodes(localFace, cones.back(), face);
                    int boxSide = -1;
                    for (int axis = 0; axis < dim; ++axis)
                        if (std::all_of(face.begin(), face.end(), [&](I id)
                                        { return grid(id)[size_t(axis)] == grid(face[0])[size_t(axis)]; }))
                            boxSide = 2 * axis + (grid(face[0])[size_t(axis)] != std::array<I, 3>{x, y, z}[size_t(axis)]);
                    REQUIRE(boxSide >= 0);
                    const auto &expectedFaces = fixture.geometry.leafPhysical.cells[size_t(cell)];
                    const auto expected = std::find_if(expectedFaces.begin(), expectedFaces.end(), [&](const auto &value)
                                                       { return value.side == boxSide; });
                    REQUIRE(expected != expectedFaces.end());
                    if (expected->other == DNDS::UnInitIndex)
                    {
                        boundaries.push_back(std::move(face));
                        zones.push_back(expected->zone);
                    }
                }
            }
        auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? totalNodes : 0);
        auto cells = nodes.CreateSibling(G::EntityKind::Cell, I(cones.size()));
        auto bnd = nodes.CreateSibling(G::EntityKind::Bnd, I(boundaries.size()));
        G::NativeMeshInput input{mpi, dim, cells, nodes, bnd, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(boundaries),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)),
                                 R::Array<G::ElemInfo>(R::RowLayout::Dense(bnd.NumOwned(), 1))};
        {
            auto coordinates = input.coordinates.Write();
            const auto &root = fixture.space.Mesh().Root();
            for (I id = 0; id < nodes.NumOwned(); ++id)
                for (int axis = 0; axis < 3; ++axis)
                {
                    double value = axis < dim ? root.origin[size_t(axis)] : 0;
                    if (axis < dim)
                        for (int col = 0; col < dim; ++col)
                            value += root.side * root.axes[size_t(axis)][size_t(col)] * double(grid(id)[size_t(col)]) / 4;
                    coordinates.View()(id, axis) = value;
                }
            auto cellInfo = input.cellInfo.Write(), boundaryInfo = input.boundaryInfo.Write();
            for (I cell = 0; cell < cells.NumOwned(); ++cell)
                cellInfo.View()(cell, 0) = {element.type, G::INTERNAL_ZONE};
            for (I face = 0; face < bnd.NumOwned(); ++face)
                boundaryInfo.View()(face, 0) = {dim == 2 ? G::Elem::Line2 : G::Elem::Quad4, zones[size_t(face)]};
        }
        auto result = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        result->PrepareNativeTopology();
        return result;
    }

    template <int dim>
    void Paired(T::Profile profile, T::Functional::LengthScale length)
    {
        INFO("paired dimension=", dim, ", profile=", int(profile), ", length=", int(length));
        // This root is a proper rotation, including all three axes in 3D.
        // Reflected roots are tested against the independent physical oracle;
        // reference P1 cells retain their admitted positive node orientation.
        T::Fixture<dim> fixture(T::D::SfcOrdering::Morton, false, true, false, true, 1, 2);
        const auto unstructured = ActiveBoxes(fixture);
        const auto &g = fixture.geometry;
        auto settings = T::Settings(3, profile, length);
        settings.SORInstead = false;
        if (profile == T::Profile::PowerScaleFree)
        {
            settings.functional.geomWeightPower1 = .35;
            settings.functional.geomWeightPower2 = -(dim - 1) * .35;
        }
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto tree = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        const auto stored = F::FiniteVolumePlan::ConstructMetrics(unstructured, options);
        const auto treeHost = F::VariationalReconstructionPlan::ConstructRecCoeff(tree, settings);
        const auto storedPlan = F::VariationalReconstructionPlan::ConstructRecCoeff(stored, settings);
        const auto resident = S::TestDevice() == R::Device::Host() ? tree : tree.Placed(S::TestDevice(), S::Context());
        const auto plan = S::TestDevice() == R::Device::Host() ? treeHost : treeHost.Place(S::TestDevice(), S::Context(), {}, &resident);
        const I modes = treeHost.NRecDOF();
        std::vector<I> treeRow(size_t(stored.NumCell()));
        std::vector<Matrix> transform;
        S::Geometry storedGeometry;
        storedGeometry.physical.dim = dim;
        storedGeometry.physical.owned = stored.NumCell();
        storedGeometry.active.assign(size_t(stored.NumCellProc()), 1);
        for (I cell = 0; cell < stored.NumCellProc(); ++cell)
        {
            const auto center = stored.GetCellCent(cell);
            storedGeometry.physical.centers.push_back(center);
            const double half = fixture.space.Mesh().Root().side / 8;
            transform.push_back(T::RootToWorldModes(dim, settings.maxOrder, g.physical.axes, half, stored.GetCellScale(cell)));
            if (cell < stored.NumCell())
            {
                const auto found = std::find_if(g.physical.centers.begin(), g.physical.centers.begin() + tree.NumCell(),
                                                [&](const auto &point)
                                                { return (point - center).norm() < 3e-12; });
                REQUIRE(found != g.physical.centers.begin() + tree.NumCell());
                treeRow[size_t(cell)] = I(found - g.physical.centers.begin());
                REQUIRE(g.active[size_t(treeRow[size_t(cell)])]);
                REQUIRE(treeHost.GetCellInverseDiagnostics(treeRow[size_t(cell)]).rank == modes);
                REQUIRE(storedPlan.GetCellInverseDiagnostics(cell).rank == modes);
                CHECK(stored.GetCellVol(cell) == doctest::Approx(tree.GetCellVol(treeRow[size_t(cell)])).epsilon(3e-12));
            }
        }
        auto rootCoefficients = T::Coefficients(g, int(modes));
        Matrix storedCoefficients = T::Coefficients(storedGeometry, int(modes));
        for (I cell = 0; cell < stored.NumCellProc(); ++cell)
            for (int c = 0; c < T::Components; ++c)
                storedCoefficients.row(cell).segment(c * modes, modes) =
                    (storedCoefficients.row(cell).segment(c * modes, modes) * transform[size_t(cell)].transpose()).eval();
        auto meanA = resident.BuildField(T::Components), meanB = stored.BuildField(T::Components);
        auto inputA = plan.BuildCoefficients(T::Components), inputB = storedPlan.BuildCoefficients(T::Components);
        auto outA = plan.BuildCoefficients(T::Components), outB = storedPlan.BuildCoefficients(T::Components);
        auto rhsA = plan.BuildCoefficients(T::Components), rhsB = storedPlan.BuildCoefficients(T::Components);
        S::Upload(meanA, S::Poison(g, T::Means(g)));
        S::Upload(meanB, T::Means(storedGeometry));
        S::Upload(inputA, S::Poison(g, rootCoefficients));
        S::Upload(inputB, storedCoefficients);
        auto boundaryA = treeHost.BuildBoundaryValues(T::Components), boundaryB = storedPlan.BuildBoundaryValues(T::Components);
        const auto fillBoundary = [](const auto &reconstruction, auto &boundary)
        {
            auto write = boundary.values.Write();
            for (I q = 0; q < reconstruction.NumBoundaryQuadrature(); ++q)
                for (int c = 0; c < T::Components; ++c)
                    write.View()(q, c) = T::BoundaryValue(reconstruction.GetBoundaryQuadrature(q).point, c);
        };
        fillBoundary(treeHost, boundaryA);
        fillBoundary(storedPlan, boundaryB);
        const auto bc = S::TestDevice() == R::Device::Host() ? boundaryA : plan.PlaceBoundaryValues(boundaryA);
        const auto compare = [&](const R::Array<double> &a, const R::Array<double> &b, bool coefficients)
        {
            const auto actual = T::P::Read(a), reference = T::P::Read(b);
            for (I cell = 0; cell < stored.NumCell(); ++cell)
                for (int c = 0; c < T::Components; ++c)
                {
                    Matrix map = transform[size_t(cell)];
                    if (coefficients)
                        map = transform[size_t(cell)].inverse().transpose();
                    const Eigen::RowVectorXd expected = reference.row(cell).segment(c * modes, modes) * map;
                    const Eigen::RowVectorXd found = actual.row(treeRow[size_t(cell)]).segment(c * modes, modes);
                    CHECK((found - expected).norm() <= 1e-7 * std::max(1., expected.norm()));
                }
        };
        plan.ApplyLinearOperator(inputA, outA);
        storedPlan.ApplyLinearOperator(inputB, outB);
        compare(outA.Owned(), outB.Owned(), false);
        plan.BuildRightHandSide(meanA, bc, rhsA);
        storedPlan.BuildRightHandSide(meanB, boundaryB, rhsB);
        compare(rhsA.Owned(), rhsB.Owned(), false);
        plan.ComputeResidual(rhsA, inputA, outA);
        storedPlan.ComputeResidual(rhsB, inputB, outB);
        compare(outA.Owned(), outB.Owned(), false);
        // Root residuals and world residuals are dual coordinates. Their
        // filtered inverses are comparable here only because both are full rank.
        plan.ApplyLocalPreconditioner(rhsA, outA);
        storedPlan.ApplyLocalPreconditioner(rhsB, outB);
        compare(outA.Owned(), outB.Owned(), true);
        auto workA = plan.BuildWorkspace(T::Components), workB = storedPlan.BuildWorkspace(T::Components);
        plan.DoReconstructionIterTo(meanA, inputA, workA, bc);
        storedPlan.DoReconstructionIterTo(meanB, inputB, workB, boundaryB);
        compare(workA.temporary.Owned(), workB.temporary.Owned(), true);
    }
}

TEST_CASE("Cartesian functional operators agree physically with real rotated unstructured active boxes")
{
    int i = 0;
    for (auto profile : {T::Profile::Factorial, T::Profile::HQM, T::Profile::Alias, T::Profile::Test,
                         T::Profile::Manual, T::Profile::Power, T::Profile::PowerNoBias, T::Profile::PowerScaleFree})
    {
        const auto length = T::Functional::LengthScale(1 + i++ % 3);
        Paired<2>(profile, length);
        Paired<3>(profile, length);
    }
}
