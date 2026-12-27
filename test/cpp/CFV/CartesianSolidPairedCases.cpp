#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "../Geom/NativePeriodicFixtures.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace
{
    namespace S = CartesianSolidNumericsTest;
    namespace F = S::F;
    namespace G = S::G;
    namespace R = S::R;
    using I = S::I;
    using Matrix = S::Matrix;

    template <int dim>
    std::shared_ptr<G::UnstructuredMesh> ActiveBoxes(const S::Fixture<dim> &fixture)
    {
        // Uniform low-half slab: active boxes have logical x in [2,4).
        // Build real Quad4/Hex8 cells and their physical BC faces. There are
        // no masked rows or orphan solid vertices in this reference mesh.
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const I nodeCount = dim == 2 ? 15 : 75;
        const auto node = [](I x, I y, I z)
        { return x - 2 + 3 * (y + 5 * z); };
        const auto xyz = [](I id)
        { return std::array<I, 3>{id % 3 + 2, (id / 3) % 5, id / 15}; };
        std::vector<std::vector<I>> cones, faces;
        std::vector<int> zones;
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        G::Elem::Element element{dim == 2 ? G::Elem::Quad4 : G::Elem::Hex8};
        for (I cell = 0; cell < mesh.ownedCells; ++cell)
            if (fixture.geometry.leafActive[size_t(cell)])
            {
                const auto key = mesh.CellKey(cell);
                const I latticeSide = I(1) << (mesh.height - key.level);
                const I x = key.anchor[0] / latticeSide, y = key.anchor[1] / latticeSide, z = dim == 3 ? key.anchor[2] / latticeSide : 0;
                REQUIRE(x >= 2);
                cones.push_back({node(x, y, z), node(x + 1, y, z), node(x + 1, y + 1, z), node(x, y + 1, z)});
                if constexpr (dim == 3)
                    cones.back().insert(cones.back().end(), {node(x, y, z + 1), node(x + 1, y, z + 1), node(x + 1, y + 1, z + 1), node(x, y + 1, z + 1)});
                for (int side = 0; side < element.GetNumFaces(); ++side)
                {
                    std::vector<I> face(dim == 2 ? 2 : 4);
                    element.ExtractFaceNodes(side, cones.back(), face);
                    int zone = -1;
                    for (int axis = 0; axis < dim; ++axis)
                        for (int upper : {0, 1})
                        {
                            const I edge = upper ? 4 : axis == 0 ? 2
                                                                 : 0;
                            if (std::all_of(face.begin(), face.end(), [&](I id)
                                            { return xyz(id)[size_t(axis)] == edge; }))
                                zone = axis == 0 && !upper ? S::WallZone : 7 + 2 * axis + upper;
                        }
                    if (zone >= 0)
                    {
                        faces.push_back(face);
                        zones.push_back(zone);
                    }
                }
            }
        auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? nodeCount : 0);
        auto cells = nodes.CreateSibling(G::EntityKind::Cell, I(cones.size()));
        auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, I(faces.size()));
        G::NativeMeshInput input{mpi, dim, cells, nodes, boundaries, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(faces),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)),
                                 R::Array<G::ElemInfo>(R::RowLayout::Dense(boundaries.NumOwned(), 1))};
        {
            auto coords = input.coordinates.Write();
            for (I id = 0; id < nodes.NumOwned(); ++id)
                for (int axis = 0; axis < 3; ++axis)
                    coords.View()(id, axis) = axis < dim ? fixture.space.Mesh().Root().origin[size_t(axis)] +
                                                               fixture.space.Mesh().Root().side * double(xyz(id)[size_t(axis)]) / 4
                                                         : 0;
            auto ci = input.cellInfo.Write(), bi = input.boundaryInfo.Write();
            for (I cell = 0; cell < cells.NumOwned(); ++cell)
                ci.View()(cell, 0) = {element.type, G::INTERNAL_ZONE};
            for (I face = 0; face < boundaries.NumOwned(); ++face)
                bi.View()(face, 0) = {dim == 2 ? G::Elem::Line2 : G::Elem::Quad4, zones[size_t(face)]};
        }
        auto result = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        result->PrepareNativeTopology();
        return result;
    }

    template <int dim>
    void Paired()
    {
        S::Fixture<dim> fixture(S::T::D::SfcOrdering::Morton, false, S::SolidCase::Low, false, 2);
        const auto &g = fixture.geometry;
        const auto unstructured = ActiveBoxes(fixture);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        options.wbapMirrorZones = {S::WallZone, 7};
        const auto tree = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        const auto stored = F::FiniteVolumePlan::ConstructMetrics(unstructured, options);
        const auto resident = S::TestDevice() == R::Device::Host() ? tree : tree.Placed(S::TestDevice(), S::Context());
        std::vector<I> treeRow(size_t(stored.NumCell()));
        for (I cell = 0; cell < stored.NumCell(); ++cell)
        {
            const auto center = stored.GetCellCent(cell);
            const auto found = std::find_if(g.physical.centers.begin(), g.physical.centers.begin() + tree.NumCell(),
                                            [&](const auto &point)
                                            { return (point - center).norm() < 1e-12; });
            REQUIRE(found != g.physical.centers.begin() + tree.NumCell());
            treeRow[size_t(cell)] = I(found - g.physical.centers.begin());
            REQUIRE(g.active[size_t(treeRow[size_t(cell)])]);
            CHECK(stored.GetCellVol(cell) == doctest::Approx(tree.GetCellVol(treeRow[size_t(cell)])));
            CHECK(stored.GetCellScale(cell) == doctest::Approx(.5 * g.physical.side[size_t(treeRow[size_t(cell)])]));
        }
        const auto compare = [&](const R::Array<double> &actual, const R::Array<double> &reference)
        {
            const auto treeValues = S::P::Read(actual), storedValues = S::P::Read(reference);
            REQUIRE(treeValues.cols() == storedValues.cols());
            for (I cell = 0; cell < storedValues.rows(); ++cell)
                for (I col = 0; col < storedValues.cols(); ++col)
                    CHECK(treeValues(treeRow[size_t(cell)], col) == doctest::Approx(storedValues(cell, col)).epsilon(3e-8).scale(1));
        };
        S::P::Geometry storedGeometry;
        storedGeometry.dim = dim;
        storedGeometry.owned = stored.NumCell();
        for (I cell = 0; cell < stored.NumCellProc(); ++cell)
        {
            storedGeometry.centers.push_back(stored.GetCellCent(cell));
            storedGeometry.side.push_back(fixture.space.Mesh().Root().side / 4);
        }
        auto treeMean = resident.BuildField(3), storedMean = stored.BuildField(3);
        S::Upload(treeMean, S::Poison(g, S::P::Means(g.physical, 3, false)));
        S::Upload(storedMean, S::P::Means(storedGeometry, 3, false));
        auto treeGradient = resident.BuildField(3 * dim), storedGradient = stored.BuildField(3 * dim);
        for (auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
        {
            const auto aHost = F::GradientPlan::Prepare(tree, method), b = F::GradientPlan::Prepare(stored, method);
            const auto a = aHost.Placed(resident, S::Context());
            auto boundaryA = aHost.BuildBoundaryValues(3), boundaryB = b.BuildBoundaryValues(3);
            const auto fillBoundary = [](const auto &plan, auto &values)
            {
                auto write = values.Write();
                for (I q = 0; q < plan.NumBoundaryQuadrature(); ++q)
                    for (int c = 0; c < 3; ++c)
                        write.View()(q, c) = S::P::Value(plan.GetBoundaryQuadrature(q).point, c, false);
            };
            fillBoundary(aHost, boundaryA);
            fillBoundary(b, boundaryB);
            a.Evaluate(treeMean, boundaryA.To(S::TestDevice(), S::Context()), treeGradient);
            b.Evaluate(storedMean, boundaryB, storedGradient);
            compare(treeGradient.Owned(), storedGradient.Owned());
        }
        for (int degree : {1, 2, 3})
        {
            auto settings = S::Q::Settings(degree, 6);
            settings.boundaryZoneWeights[S::WallZone] = {.8, .15, .04, .01};
            const auto aHost = F::VariationalReconstructionPlan::ConstructRecCoeff(tree, settings);
            const auto b = F::VariationalReconstructionPlan::ConstructRecCoeff(stored, settings);
            const auto a = S::TestDevice() == R::Device::Host() ? aHost : aHost.Place(S::TestDevice(), S::Context(), {}, &resident);
            const auto polynomial = S::Q::MakePolynomial(fixture.space, degree);
            const auto fieldValues = [&](const auto &geometry)
            {
                Matrix mean(geometry.centers.size(), 3), coefficients(geometry.centers.size(), 3 * polynomial.Modes());
                for (I cell = 0; cell < mean.rows(); ++cell)
                {
                    S::Point center = geometry.centers[size_t(cell)];
                    for (int axis = 0; axis < dim; ++axis)
                        center[axis] = (center[axis] - fixture.space.Mesh().Root().origin[size_t(axis)]) / fixture.space.Mesh().Root().side;
                    for (int c = 0; c < 3; ++c)
                    {
                        mean(cell, c) = polynomial.CellMean(center, .125, c);
                        const auto values = polynomial.CellCoefficients(center, .125, c);
                        for (I mode = 0; mode < polynomial.Modes(); ++mode)
                            coefficients(cell, c * polynomial.Modes() + mode) = values[mode + 1] + .01 * std::sin(center.sum() + 2 * c + mode);
                    }
                }
                return std::make_pair(mean, coefficients);
            };
            const auto [meanA, recA] = fieldValues(g.physical);
            const auto [meanB, recB] = fieldValues(storedGeometry);
            S::Upload(treeMean, S::Poison(g, meanA));
            S::Upload(storedMean, meanB);
            auto coefficientsA = a.BuildCoefficients(3), coefficientsB = b.BuildCoefficients(3);
            S::Upload(coefficientsA, S::Poison(g, recA));
            S::Upload(coefficientsB, recB);
            auto boundaryA = aHost.BuildBoundaryValues(3), boundaryB = b.BuildBoundaryValues(3);
            const auto fill = [&](const auto &plan, auto &boundary)
            {
                auto write = boundary.values.Write();
                for (I q = 0; q < plan.NumBoundaryQuadrature(); ++q)
                    for (int c = 0; c < 3; ++c)
                        write.View()(q, c) = polynomial.Evaluate(plan.GetBoundaryQuadrature(q).point, c);
            };
            fill(aHost, boundaryA);
            fill(b, boundaryB);
            auto workA = a.BuildWorkspace(3), workB = b.BuildWorkspace(3);
            const auto placedBoundary = S::TestDevice() == R::Device::Host() ? boundaryA : a.PlaceBoundaryValues(boundaryA);
            a.DoReconstructionIterTo(treeMean, coefficientsA, workA, placedBoundary);
            b.DoReconstructionIterTo(storedMean, coefficientsB, workB, boundaryB);
            compare(workA.temporary.Owned(), workB.temporary.Owned());
            for (int order = degree; order >= 1; --order)
            {
                a.DoLimiterWBAP_3OrderTo(coefficientsA, workA, order);
                b.DoLimiterWBAP_3OrderTo(coefficientsB, workB, order);
                compare(workA.temporary.Owned(), workB.temporary.Owned());
            }
        }
    }

    template <int dim>
    void Sampling()
    {
        S::Fixture<dim> fixture(S::T::D::SfcOrdering::Hilbert, false, S::SolidCase::High, true);
        F::FiniteVolumeMetricOptions options;
        options.cartesianNumbering = std::make_shared<S::C::CartesianCellNumbering>(
            S::C::CartesianCellNumbering::Build(fixture.space.Cells(), std::vector<uint8_t>(size_t(fixture.space.Cells().NumOwned()), 1)));
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        const auto reconstruction = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, S::Q::Settings(2));
        const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
        const auto placed = S::TestDevice() == R::Device::Host() ? reconstruction : reconstruction.Place(S::TestDevice(), S::Context(), {}, &resident);
        const auto g = S::Fixture<dim>::BuildGeometry(fixture.space, S::SolidCase::High, false);
        auto means = resident.BuildField(3), coefficients = placed.BuildCoefficients(3);
        S::Upload(means, S::Poison(g, Matrix::Ones(metrics.NumCellProc(), 3)));
        S::Upload(coefficients, S::Poison(g, Matrix::Zero(metrics.NumCellProc(), 3 * placed.NRecDOF())));
        for (bool ghost : {false, true})
        {
            I hole = DNDS::UnInitIndex;
            for (I cell = ghost ? metrics.NumCell() : 0; cell < (ghost ? metrics.NumCellProc() : metrics.NumCell()); ++cell)
                if (!g.active[size_t(cell)])
                {
                    hole = cell;
                    break;
                }
            if (hole == DNDS::UnInitIndex)
                continue;
            R::Array<I> ids(R::RowLayout::Dense(1, 1));
            R::Array<double> points(R::RowLayout::Dense(1, 3));
            {
                auto id = ids.Write();
                id.View()(0, 0) = hole;
                auto point = points.Write();
                for (int axis = 0; axis < 3; ++axis)
                    point.View()(0, axis) = g.physical.centers[size_t(hole)][axis];
            }
            R::Array<double> output(R::RowLayout::Dense(1, 3), S::TestDevice());
            S::Upload(output, Matrix::Constant(1, 3, S::Sentinel));
            const auto version = output.Version();
            CHECK_THROWS(F::PolynomialSamplingPlan(reconstruction, ids, points, true));
            CHECK_THROWS(F::PolynomialSamplingPlan(resident, placed, ids, points, true, S::Context()));
            CHECK_THROWS([&]
                         {
                auto sampling = F::PolynomialSamplingPlan(resident, placed, ids, points, true, S::Context());
                if (S::TestDevice() != R::Device::Host()) sampling = sampling.Placed(S::TestDevice(), S::Context());
                sampling.EvaluateValues(means, coefficients, output); }());
            CHECK(output.Version() == version);
            S::P::Check(output, Matrix::Constant(1, 3, S::Sentinel), 0);
        }
    }
}

TEST_CASE("Cartesian solid operators match a real unstructured active-box mesh")
{
    Paired<2>();
    Paired<3>();
}
TEST_CASE("Cartesian standalone sampling rejects owned and ghost hole donors before publication")
{
    Sampling<2>();
    Sampling<3>();
}
