#pragma once

#include "CartesianPeriodicNumerics.hpp"
#include "CFV/Plans/ReconstructionAMGPlan.hpp"

namespace CartesianReconstructionAMGTest
{
    namespace N = CartesianPeriodicNumerics;
    namespace W = CartesianFunctionalTest;
    namespace S = CartesianSolidNumericsTest;
    namespace P = CartesianPeriodicTest;
    namespace F = DNDS::CFV;
    namespace C = DNDS::Geom::Cartesian;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Point = Eigen::Vector3d;
    constexpr I Components = 3;

    struct Projected
    {
        std::vector<std::map<I, Matrix>> rows;
        Matrix rhs;
    };
    struct Problem
    {
        F::FiniteVolumePlan metrics;
        F::ReconstructionSettings settings;
        F::VariationalReconstructionPlan plan;
        S::Geometry geometry;
        std::vector<I> material;
        std::vector<S::CellOperator> raw;
        Matrix means, coefficients;
        Projected projected;
        F::FVField mean, input;
        F::ReconstructionBoundaryValues boundary;
        Problem(F::FiniteVolumePlan, F::ReconstructionSettings, S::Geometry,
                std::vector<S::CellOperator>, Matrix, Matrix, std::vector<I> = {});
    };
    Projected Project(const S::Geometry &, const std::vector<S::CellOperator> &,
                      const Matrix &, const std::vector<I> &, I modes);
    Matrix Defect(const Problem &, const Matrix &coefficients);
    double Norm(const Problem &, const Matrix &defect);
    void CheckOperator(const F::ReconstructionAMGOperator &, const Problem &);
    void CheckHeld(const S::Geometry &, const R::Array<double> &, const Matrix &);
    Matrix HeldRows(const Problem &);
    void EvaluateCPU(const Problem &, R::Array<double> &);
    Matrix Values(const R::Array<double> &);
    void CheckValues(const R::Array<double> &, const Matrix &, double tolerance = 2e-8);

    template <int dim>
    Problem Solid(int degree, W::Profile profile, bool adaptive, bool rotated, S::SolidCase kind,
                  P::D::SfcOrdering order, bool solid = true, MPI_Comm communicator = MPI_COMM_SELF,
                  bool unionSpace = false)
    {
        const auto space = W::Space<dim>(order, adaptive, rotated, false, 1.3, 2, true, communicator);
        const auto mask = solid ? S::Fixture<dim>::BuildMask(space, kind) : C::CartesianSolidMask<dim>::Prepare(space, {});
        const auto geometry = solid ? S::Fixture<dim>::BuildGeometry(space, kind, !unionSpace) : W::Fixture<dim>::MakeGeometry(space, false);
        auto settings = W::Settings(degree, profile, W::Functional::LengthScale::BaryDiff);
        settings.SORInstead = false;
        settings.jacobiRelax = 1;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        if (unionSpace)
            options.cartesianNumbering = std::make_shared<C::CartesianCellNumbering>(
                C::CartesianCellNumbering::Build(space.Cells(), std::vector<uint8_t>(size_t(space.Cells().NumOwned()), 1)));
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
        return Problem(metrics, settings, geometry, W::Operators(geometry, settings), W::Means(geometry),
                       W::Coefficients(geometry, int(N::Q::Orders(dim, degree).size()) - 1));
    }
    template <int dim>
    Problem Periodic(int degree, unsigned level, bool adaptive, bool rotated, bool filtered,
                     P::D::SfcOrdering order, MPI_Comm communicator = MPI_COMM_SELF)
    {
        P::Fixture<dim> fixture(order, level, adaptive, rotated, (1u << dim) - 1, communicator);
        const auto geometry = N::MakeGeometry(fixture);
        auto settings = N::Settings(degree);
        settings.jacobiRelax = 1;
        if (filtered)
        {
            settings.svdTolerance = .12;
            settings.svdAbsoluteTolerance = 2.;
        }
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(fixture.space), options);
        return Problem(metrics, settings, geometry.expanded, N::Operators(geometry, settings),
                       N::Means(geometry), N::Coefficients(geometry, degree), geometry.material);
    }
}
