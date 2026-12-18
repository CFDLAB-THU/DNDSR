#pragma once

#include "CartesianFVFixture.hpp"

namespace CartesianReconstructionTest
{
    namespace T = CartesianFVTest;
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    constexpr int Components = 3;

    inline F::ReconstructionSettings Settings()
    {
        F::ReconstructionSettings result;
        result.maxOrder = 1;
        result.intOrder = 5;
        result.jacobiRelax = .8;
        result.functional.dirWeightScheme = F::ReconstructionFunctionalSettings::DirectionalWeight::ManualDirWeight;
        result.functional.geomWeightScheme = F::ReconstructionFunctionalSettings::GeometricWeight::GWNone;
        result.functional.scaleType = F::ReconstructionFunctionalSettings::LengthScale::BaryDiff;
        result.functional.manualDirWeights = {1, 1, 0, 0};
        result.boundaryDerivativeWeights = {1, 0, 0, 0};
        return result;
    }
    inline F::ReconstructionCapabilities Capabilities()
    {
        auto result = F::ReconstructionCapabilities::ForSweeps(false);
        result.inverseDiagnostics = false;
        return result;
    }
    inline G::tPoint Gradient(int component, int dimension)
    {
        G::tPoint value = component == 0 ? G::tPoint::Zero().eval() : component == 1 ? G::tPoint(.2, -.4, .3)
                                                                                     : G::tPoint(-.7, .5, -.2);
        if (dimension == 2)
            value[2] = 0;
        return value;
    }
    inline double Value(const G::tPoint &point, int component, int dimension)
    {
        return 2 + component + Gradient(component, dimension).dot(point);
    }
    template <int dim>
    Eigen::Matrix<double, dim, dim> Axes(const T::C::CartesianRoot<dim> &root)
    {
        Eigen::Matrix<double, dim, dim> result;
        for (int row = 0; row < dim; ++row)
            for (int col = 0; col < dim; ++col)
                result(row, col) = root.axes[row][col];
        return result;
    }
    template <int dim>
    G::tPoint Center(const T::C::CartesianMeshKernelView<dim> &mesh, I cell)
    {
        const auto coordinate = mesh.CellCenter(cell);
        G::tPoint result = G::tPoint::Zero();
        for (int axis = 0; axis < dim; ++axis)
            result[axis] = coordinate[axis];
        return result;
    }
    template <int dim>
    void Fill(const F::FiniteVolumePlan &metrics, const F::VariationalReconstructionPlan &plan,
              const T::C::CartesianCellSpace<dim> &space, F::FVField &means,
              F::FVField &coefficients, F::ReconstructionBoundaryValues &boundary, bool perturb)
    {
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const auto axes = Axes(space.Mesh().Root());
        {
            auto u = means.Owned().Write(), rec = coefficients.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (int component = 0; component < Components; ++component)
                {
                    u.View()(cell, component) = Value(Center(mesh, cell), component, dim);
                    const Eigen::Matrix<double, dim, 1> modal =
                        (.5 * mesh.CellSide(cell) * axes.transpose() * Gradient(component, dim).template head<dim>()).eval();
                    for (int mode = 0; mode < dim; ++mode)
                        rec.View()(cell, component * dim + mode) = modal[mode] +
                                                                   (perturb ? .03 * std::sin(double(space.Cells().LocalToGlobal(cell)) + 2 * component + mode + 1) : 0);
                }
        }
        {
            auto values = boundary.values.Write();
            for (I point = 0; point < plan.NumBoundaryQuadrature(); ++point)
                for (int component = 0; component < Components; ++component)
                    values.View()(point, component) = Value(plan.GetBoundaryQuadrature(point).point, component, dim);
        }
        metrics.BindHalo(means).Begin().Wait();
        plan.BindHalo(coefficients).Begin().Wait();
    }

    /// Independent degree-one functional assembly in physical coordinates.
    /// Uses explicit two-point tensor Gauss integration and a dense LDLT solve;
    /// no production basis, functional, signature or bank helper participates.
    /// Defined in the shared C++ fixture so CUDA tests do not instantiate the
    /// host-only Eigen factorization under NVCC.
    template <int dim>
    Eigen::MatrixXd SweepOracle(const T::C::CartesianCellSpace<dim> &space,
                                const F::FVField &means, const F::FVField &coefficients, double relax);
    inline void CheckCoefficients(const F::FVField &actual, const Eigen::MatrixXd &expected)
    {
        const auto read = actual.Owned().Read();
        REQUIRE(read.View().RowCount() == expected.rows());
        for (I row = 0; row < expected.rows(); ++row)
            for (I col = 0; col < expected.cols(); ++col)
                CHECK(read.View()(row, col) == doctest::Approx(expected(row, col)).epsilon(2e-11).scale(1));
    }
}
