#include "CartesianPeriodicNumerics.hpp"
#include <Eigen/LU>

namespace
{
    namespace N = CartesianPeriodicNumerics;
    namespace T = N::T;
    namespace F = N::F;
    namespace S = N::S;
    namespace R = N::R;
    using N::I;
    using N::Matrix;
    template <int dim>
    void Paired(unsigned level, int degree, bool rotated)
    {
        INFO("periodic U pair dimension=", dim, ", level=", level, ", degree=", degree, ", rotated=", rotated);
        T::Fixture<dim> fixture(rotated ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton, level, false, rotated);
        const auto mesh = T::Unstructured(fixture);
        const auto geometry = N::MakeGeometry(fixture);
        auto settings = N::Settings(degree);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto tree = F::FiniteVolumePlan::ConstructMetrics(T::G::MeshFacade(fixture.space), options);
        const auto stored = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
        const auto treeHost = F::VariationalReconstructionPlan::ConstructRecCoeff(tree, settings);
        const auto storedHost = F::VariationalReconstructionPlan::ConstructRecCoeff(stored, settings);
        const auto residentA = S::TestDevice() == R::Device::Host() ? tree : tree.Placed(S::TestDevice(), S::Context());
        const auto residentB = S::TestDevice() == R::Device::Host() ? stored : stored.Placed(S::TestDevice(), S::Context());
        const auto a = S::TestDevice() == R::Device::Host() ? treeHost : treeHost.Place(S::TestDevice(), S::Context(), {}, &residentA);
        const auto b = S::TestDevice() == R::Device::Host() ? storedHost : storedHost.Place(S::TestDevice(), S::Context(), {}, &residentB);
        const I modes = a.NRecDOF();
        REQUIRE(a.NumBoundaryQuadrature() == 0);
        REQUIRE(b.NumBoundaryQuadrature() == 0);
        N::Geometry storedGeometry;
        storedGeometry.materialCells = stored.NumCellProc();
        std::vector<Matrix> transforms;
        for (I cell = 0; cell < stored.NumCellProc(); ++cell)
        {
            const auto center = stored.GetCellCent(cell);
            storedGeometry.expanded.physical.centers.push_back(center);
            storedGeometry.material.push_back(cell);
            transforms.push_back(N::W::RootToWorldModes(dim, degree, T::Axes(fixture.space.Mesh().Root()),
                                                        std::ldexp(.5 * fixture.space.Mesh().Root().side, -int(level)), stored.GetCellScale(cell)));
            if (cell < stored.NumCell())
            {
                REQUIRE((center - geometry.expanded.physical.centers[size_t(cell)]).norm() < 3e-12);
                REQUIRE(treeHost.GetCellInverseDiagnostics(cell).rank == modes);
                REQUIRE(storedHost.GetCellInverseDiagnostics(cell).rank == modes);
                CHECK(tree.GetCellVol(cell) == doctest::Approx(stored.GetCellVol(cell)).epsilon(4e-13));
            }
        }
        storedGeometry.expanded.physical.dim = dim;
        auto meanA = residentA.BuildField(N::Q::Components), meanB = residentB.BuildField(N::Q::Components);
        auto inputA = a.BuildCoefficients(N::Q::Components), inputB = b.BuildCoefficients(N::Q::Components);
        // The unstructured raw linear/RHS/inverse wrappers are CPU-only.
        // Compare the Cartesian resident path to that host reference; keep
        // supported sweeps, WBAP and gradients paired on the selected device.
        auto rawMeanB = stored.BuildField(N::Q::Components), rawInputB = storedHost.BuildCoefficients(N::Q::Components);
        auto outputA = a.BuildCoefficients(N::Q::Components), outputB = storedHost.BuildCoefficients(N::Q::Components);
        auto rhsA = a.BuildCoefficients(N::Q::Components), rhsB = storedHost.BuildCoefficients(N::Q::Components);
        const auto coefficients = N::Coefficients(geometry, degree);
        auto storedCoefficients = N::Coefficients(storedGeometry, degree);
        for (I row = 0; row < storedCoefficients.rows(); ++row)
            for (I c = 0; c < N::Q::Components; ++c)
                storedCoefficients.row(row).segment(c * modes, modes) =
                    (storedCoefficients.row(row).segment(c * modes, modes) * transforms[size_t(row)].transpose()).eval();
        S::Upload(meanA, N::Means(geometry).topRows(geometry.materialCells));
        S::Upload(meanB, N::Means(storedGeometry));
        S::Upload(inputA, coefficients.topRows(geometry.materialCells));
        S::Upload(inputB, storedCoefficients);
        S::Upload(rawMeanB, N::Means(storedGeometry));
        S::Upload(rawInputB, storedCoefficients);
        const auto boundaryA = a.BuildBoundaryValues(N::Q::Components), boundaryB = b.BuildBoundaryValues(N::Q::Components);
        const auto rawBoundaryB = storedHost.BuildBoundaryValues(N::Q::Components);
        const auto compare = [&](const auto &left, const auto &right, bool coefficient)
        {
            const auto x = S::P::Read(left), y = S::P::Read(right);
            REQUIRE(x.rows() == y.rows());
            REQUIRE(x.cols() == y.cols());
            for (I row = 0; row < x.rows(); ++row)
                for (I c = 0; c < N::Q::Components; ++c)
                {
                    Matrix transform = transforms[size_t(row)];
                    if (coefficient)
                        transform = transforms[size_t(row)].inverse().transpose();
                    const Eigen::RowVectorXd expected = y.row(row).segment(c * modes, modes) * transform;
                    CHECK((x.row(row).segment(c * modes, modes) - expected).norm() <= 3e-8 * std::max(1., expected.norm()));
                }
        };
        a.ApplyLinearOperator(inputA, outputA);
        storedHost.ApplyLinearOperator(rawInputB, outputB);
        compare(outputA.Owned(), outputB.Owned(), false);
        a.BuildRightHandSide(meanA, boundaryA, rhsA);
        storedHost.BuildRightHandSide(rawMeanB, rawBoundaryB, rhsB);
        compare(rhsA.Owned(), rhsB.Owned(), false);
        a.ApplyLocalPreconditioner(rhsA, outputA);
        storedHost.ApplyLocalPreconditioner(rhsB, outputB);
        compare(outputA.Owned(), outputB.Owned(), true);
        auto workA = a.BuildWorkspace(N::Q::Components), workB = b.BuildWorkspace(N::Q::Components);
        a.DoReconstructionIterTo(meanA, inputA, workA, boundaryA);
        b.DoReconstructionIterTo(meanB, inputB, workB, boundaryB);
        compare(workA.temporary.Owned(), workB.temporary.Owned(), true);
        if (!rotated)
            for (int part = degree; part >= 1; --part)
            {
                a.DoLimiterWBAP_3OrderTo(inputA, workA, part);
                b.DoLimiterWBAP_3OrderTo(inputB, workB, part);
                compare(workA.temporary.Owned(), workB.temporary.Owned(), true);
            }
        const auto gradientHostA = F::GradientPlan::Prepare(tree), gradientHostB = F::GradientPlan::Prepare(stored);
        const auto gradientA = S::TestDevice() == R::Device::Host() ? gradientHostA : gradientHostA.Placed(residentA, S::Context());
        const auto gradientB = S::TestDevice() == R::Device::Host() ? gradientHostB : gradientHostB.Placed(residentB, S::Context());
        // Stored CUDA gradients admit 4--7 components. Keep the independent
        // three-component VR fields above, and pair both gradient backends on
        // a separate four-scalar field, including nontrivial donor/ghost data.
        constexpr I gradientComponents = 4;
        const auto gradientMeans = [gradientComponents](const N::Geometry &shape) -> Matrix
        {
            const Matrix base = N::Means(shape).topRows(shape.materialCells);
            REQUIRE(base.cols() == 3);
            Matrix result(base.rows(), gradientComponents);
            result.leftCols(3) = base;
            result.col(3) = .7 * base.col(0) - .4 * base.col(1) + .2 * base.col(2);
            result.col(3).array() += .23;
            return result;
        };
        auto gradientMeanA = residentA.BuildField(gradientComponents), gradientMeanB = residentB.BuildField(gradientComponents);
        S::Upload(gradientMeanA, gradientMeans(geometry));
        S::Upload(gradientMeanB, gradientMeans(storedGeometry));
        auto physicalA = residentA.BuildField(dim * gradientComponents), physicalB = residentB.BuildField(dim * gradientComponents);
        auto gbA = gradientA.BuildBoundaryValues(gradientComponents), gbB = gradientB.BuildBoundaryValues(gradientComponents);
        auto gwA = gradientA.BuildWorkspace(gradientComponents), gwB = gradientB.BuildWorkspace(gradientComponents);
        R::EagerEngine engine;
        const auto stream = S::Stream(engine);
        gradientA.Evaluate(engine, stream, gradientMeanA, gbA, physicalA, gwA);
        gradientB.Evaluate(engine, stream, gradientMeanB, gbB, physicalB, gwB);
        engine.Synchronize();
        gradientA.CheckStatus(gwA);
        gradientB.CheckStatus(gwB);
        N::Check(physicalA.Owned(), S::P::Read(physicalB.Owned()), 3e-10);
    }
}

TEST_CASE("Cartesian periodic operators pair genuine Quad4 and Hex8 tori including self and repeated neighbors")
{
    for (int degree = 1; degree <= 3; ++degree)
        for (bool rotated : {false, true})
        {
            Paired<2>(0, degree, rotated);
            Paired<3>(0, degree, rotated);
            Paired<2>(1, degree, rotated);
            Paired<3>(1, degree, rotated);
        }
}
