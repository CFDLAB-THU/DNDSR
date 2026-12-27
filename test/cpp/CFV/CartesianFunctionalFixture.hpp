#pragma once

#include "CartesianSolidNumericsFixture.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include <Eigen/Geometry>

namespace CartesianFunctionalTest
{
    namespace S = CartesianSolidNumericsTest;
    namespace P = S::P;
    namespace Q = S::Q;
    namespace F = S::F;
    namespace G = S::G;
    namespace C = S::C;
    namespace D = S::T::D;
    namespace R = S::R;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Point = Eigen::Vector3d;
    using Functional = F::ReconstructionFunctionalSettings;
    constexpr int Components = 3;

    enum class Profile
    {
        Factorial,
        HQM,
        Alias,
        Test,
        Manual,
        Power,
        PowerNoBias,
        PowerScaleFree
    };
    F::ReconstructionSettings Settings(int degree, Profile profile, Functional::LengthScale length);
    double BoundaryValue(const Point &point, int component);
    Matrix Means(const S::Geometry &geometry);
    Matrix Coefficients(const S::Geometry &geometry, int modes);
    std::vector<S::CellOperator> Operators(const S::Geometry &, const F::ReconstructionSettings &);
    Eigen::VectorXd Injection(const S::Geometry &, I cell, size_t face, int sample, const F::ReconstructionSettings &);
    DNDS::HardEigen::SVDInverseDiagnostics Diagnostics(const Matrix &, const F::ReconstructionSettings &);
    void CheckDiagnostics(const DNDS::HardEigen::SVDInverseDiagnostics &, const DNDS::HardEigen::SVDInverseDiagnostics &);
    Matrix RootToWorldModes(int dimension, int degree, const Eigen::Matrix3d &axes, double half, double worldScale);

    template <int dim>
    C::CartesianCellSpace<dim> Space(D::SfcOrdering ordering, bool adaptive, bool rotated, bool reflected,
                                     double scale = 1, unsigned level = 2, bool zeroZones = false,
                                     MPI_Comm communicator = MPI_COMM_WORLD)
    {
        const auto base = P::Space<dim>(ordering, adaptive, level, scale, communicator, false);
        auto root = base.Mesh().Root();
        Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
        if (rotated)
        {
            axes = Eigen::AngleAxisd(.37, Point::UnitZ()).toRotationMatrix();
            if constexpr (dim == 3)
                axes = Eigen::AngleAxisd(.29, Point::UnitX()).toRotationMatrix() *
                       Eigen::AngleAxisd(-.23, Point::UnitY()).toRotationMatrix() * axes;
        }
        if (reflected)
            axes.col(0) = -axes.col(0);
        for (int a = 0; a < dim; ++a)
            for (int b = 0; b < dim; ++b)
                root.axes[a][b] = axes(a, b);
        auto zones = base.Mesh().BoundaryZones();
        if (zeroZones)
            zones.fill(0);
        return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(base.Mesh().Topology(), root, nullptr, zones));
    }

    template <int dim>
    struct Fixture
    {
        C::CartesianCellSpace<dim> space;
        C::CartesianSolidMask<dim> mask;
        S::Geometry geometry;
        Fixture(D::SfcOrdering ordering, bool adaptive, bool rotated, bool reflected, bool solid,
                double scale = 1, unsigned level = 2, bool zeroZones = false)
            : space(Space<dim>(ordering, adaptive, rotated, reflected, scale, level, zeroZones)),
              mask(solid ? S::Fixture<dim>::BuildMask(space, S::SolidCase::Low) : C::CartesianSolidMask<dim>::Prepare(space, {})),
              geometry(MakeGeometry(space, solid)) {}
        static S::Geometry MakeGeometry(const C::CartesianCellSpace<dim> &source, bool solid)
        {
            if (solid)
                return S::Fixture<dim>::BuildGeometry(source, S::SolidCase::Low);
            S::Geometry result;
            result.physical = P::MakeGeometry(source);
            result.active.assign(result.physical.centers.size(), 1);
            result.leafPhysical = result.physical;
            result.leafActive = result.active;
            for (I leaf = 0; leaf < I(result.active.size()); ++leaf)
            {
                result.cellToLeaf.push_back(leaf);
                result.leafToCell.push_back(leaf);
            }
            return result;
        }
    };

    template <int dim>
    void Exercise(const C::CartesianCellSpace<dim> &space, const C::CartesianSolidMask<dim> &mask,
                  const S::Geometry &geometry, F::ReconstructionSettings settings,
                  D::SfcOrdering layout, bool checkRawOnly = false)
    {
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
        S::CheckMask(geometry, metrics);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto plan = S::TestDevice() == R::Device::Host() ? host : host.Place(S::TestDevice(), S::Context(), residency, &resident);
        const auto operators = Operators(geometry, settings);
        const auto means = Means(geometry), coefficients = Coefficients(geometry, host.NRecDOF());
        const auto reference = S::Linear(geometry, operators, means, coefficients);
        const auto width = coefficients.cols();
        auto input = plan.BuildCoefficients(Components, S::Layout(layout, width));
        auto output = plan.BuildCoefficients(Components, S::Layout(layout, width));
        auto rhs = plan.BuildCoefficients(Components, S::Layout(layout, width));
        auto mean = resident.BuildField(S::Layout(layout, Components));
        S::Upload(input, S::Poison(geometry, coefficients));
        S::Upload(mean, S::Poison(geometry, means));
        const Matrix sentinel = Matrix::Constant(metrics.NumCell(), width, S::Sentinel);
        S::Upload(output.Owned(), sentinel);
        S::Upload(rhs.Owned(), sentinel);
        auto hostBoundary = host.BuildBoundaryValues(Components);
        {
            auto values = hostBoundary.values.Write();
            for (I q = 0; q < host.NumBoundaryQuadrature(); ++q)
                for (int c = 0; c < Components; ++c)
                    values.View()(q, c) = BoundaryValue(host.GetBoundaryQuadrature(q).point, c);
        }
        const auto boundary = S::TestDevice() == R::Device::Host() ? hostBoundary : plan.PlaceBoundaryValues(hostBoundary);
        plan.ApplyLinearOperator(input, output);
        S::Check(geometry, output.Owned(), reference.action, S::Sentinel, 0, 3e-8);
        plan.BuildRightHandSide(mean, boundary, rhs);
        S::Check(geometry, rhs.Owned(), reference.rhs, S::Sentinel, 0, 3e-8);
        plan.ComputeResidual(rhs, input, output);
        S::Check(geometry, output.Owned(), reference.rhs - reference.action, S::Sentinel, 0, 3e-8);
        plan.ApplyLocalPreconditioner(input, output);
        S::Check(geometry, output.Owned(), reference.inverse, S::Sentinel, 0, 3e-8);
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            if (geometry.active[size_t(cell)])
                CheckDiagnostics(host.GetCellInverseDiagnostics(cell), Diagnostics(operators[size_t(cell)].matrix, settings));
        auto work = plan.BuildWorkspace(Components, S::Layout(layout, width));
        S::Upload(work.temporary.Owned(), sentinel);
        const auto expected = S::Sweep(geometry, operators, settings, means, coefficients);
        plan.DoReconstructionIterTo(mean, input, work, boundary);
        S::Check(geometry, work.temporary.Owned(), expected, S::Sentinel, 0, 5e-8);
        R::EagerEngine engine(2);
        const auto stream = S::Stream(engine);
        plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::Core);
        plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::HaloDependent);
        engine.Synchronize();
        plan.CheckStatus(work);
        S::Check(geometry, work.temporary.Owned(), expected, S::Sentinel, 0, 5e-8);
        if (checkRawOnly)
        {
            const auto rawHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, true, false, false});
            const auto raw = S::TestDevice() == R::Device::Host() ? rawHost : rawHost.Place(S::TestDevice(), S::Context(), residency, &resident);
            raw.ApplyLinearOperator(input, output);
            S::Check(geometry, output.Owned(), reference.action, S::Sentinel, 0, 3e-8);
            auto rawBoundary = rawHost.BuildBoundaryValues(Components);
            rawBoundary.values.CopyFrom(hostBoundary.values).Wait();
            raw.BuildRightHandSide(mean, S::TestDevice() == R::Device::Host() ? rawBoundary : raw.PlaceBoundaryValues(rawBoundary), rhs);
            S::Check(geometry, rhs.Owned(), reference.rhs, S::Sentinel, 0, 3e-8);
            CHECK_THROWS(raw.GetInverseDiagnostics());
            const auto inverseHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, true, false});
            const auto inverse = S::TestDevice() == R::Device::Host() ? inverseHost : inverseHost.Place(S::TestDevice(), S::Context(), residency, &resident);
            inverse.ApplyLocalPreconditioner(input, output);
            S::Check(geometry, output.Owned(), reference.inverse, S::Sentinel, 0, 3e-8);
            CHECK_THROWS(inverse.ApplyLinearOperator(input, output));
            const auto diagnostic = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, false, true});
            CHECK(diagnostic.GetInverseDiagnostics().rankCounts == host.GetInverseDiagnostics().rankCounts);
        }
    }
}
