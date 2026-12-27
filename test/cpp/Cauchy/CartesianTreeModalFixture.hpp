#pragma once

#include "CartesianTreeP1Fixture.hpp"
#include "../CFV/CartesianPolynomialFixture.hpp"
#include "CFV/Plans/PolynomialSamplingPlan.hpp"

namespace CartesianTreeModalTest
{
    using namespace CartesianTreeCellTest;
    namespace PolynomialMath = CartesianPolynomialTest;
    using Powers = PolynomialMath::Powers;
    enum class Seed
    {
        Analytic,
        Zero,
        Perturbed,
        Positivity,
        Rest
    };
    struct Mode
    {
        int degree = 2, sweeps = 3, cacheOrder = 1;
        bool cache = true, viscous = false, limiter = false, characteristic = false, positivity = false, noSlip = false;
        bool compareFaces = false;
    };
    struct Analytic
    {
        int dim, degree, width;
        bool acm;
        Point origin = Point::Constant(-.6);
        Eigen::Matrix3d axes;
        std::vector<Powers> orders;
        Matrix amplitudes, worldAmplitudes;
        Analytic(const Geometry &, int degree, bool acm);
        Eigen::VectorXd Value(const Point &) const;
        Matrix Derivative(const Point &) const;
        Eigen::VectorXd Differential(const Point &, int ordinal) const;
        Eigen::VectorXd Mean(const Point &, double side) const;
        Matrix Coefficients(const Point &, double side) const;
    };
    struct Record
    {
        Matrix residual, warm, finalized, physicalSamples, integratedFlux;
        double update = 0;
        std::pair<I, double> positivity;
        uint64_t faceCacheBytes = 0;
        int modes = 0;
    };

    C::DomainSettings Settings(const Geometry &, bool acm, Mode);
    Record Run(const C::PreparedDomainGeometry &, const Geometry &, C::DomainSettings,
               bool acm, Mode, int backend, Seed seed = Seed::Zero, bool immediatePP = false);
    Record Run(const C::PreparedDomainGeometry &, const Geometry &, bool acm, Mode, int backend,
               Seed seed = Seed::Zero, bool immediatePP = false);
    void Compare(const Record &, const Record &, bool coefficients = true, double tolerance = 2e-8);
    void CompareActive(const Record &, const Record &, const Geometry &, const Geometry &, double tolerance = 2e-8);
    void CheckAnalytic(const Record &, const Geometry &, const Analytic &, bool viscous);
    void CheckAdmissible(const Record &, const Geometry &, int degree);
    uint64_t CheckCache(const C::FiniteVolume &, const Geometry &, int degree);
    Matrix InitialMeans(const Geometry &, const Analytic &, Seed);
    Matrix InitialCoefficients(const Geometry &, const Analytic &, Seed);
    Eigen::VectorXd EvaluateRoot(const Eigen::VectorXd &mean, const Eigen::VectorXd &coefficients,
                                 int dim, int degree, const Point &normalized);
}
