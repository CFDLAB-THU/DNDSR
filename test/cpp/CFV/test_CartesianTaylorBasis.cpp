#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "CartesianTaylorOracle.hpp"
#include <limits>
#include <type_traits>

namespace M = DNDS::CFV::Math;
namespace T = CartesianTaylorTest;

TEST_CASE("Cartesian root Taylor derivatives match independent world polynomial expansion")
{
    static_assert(std::is_trivially_copyable_v<M::CartesianTaylorBasisParameters>);
    for (int dim : {2, 3})
        for (int degree : {1, 2, 3})
            for (int frame : {0, 1, 2})
                for (double scale : {0.125, 1.75, 1.e-4})
                {
                    const auto q = frame == 0 ? DNDS::Geom::tGPoint::Identity().eval() : T::Axes(dim, frame == 2);
                    const auto basis = M::MakeCartesianTaylorBasis(dim, degree, q);
                    const T::Point center{1.e5, -3.e4, dim == 3 ? 5.e4 : 0};
                    const T::Point world{center[0] + .31 * scale, center[1] - .43 * scale,
                                         center[2] + (dim == 3 ? .23 * scale : 0)};
                    const auto point = basis.Point<false>(world, center, scale);
                    CHECK(basis.identityAxes == (frame == 0));
                    for (int derivative = 0; derivative < basis.basis.size; ++derivative)
                        for (int mode = 0; mode < basis.basis.size; ++mode)
                        {
                            const auto expected = T::WorldDerivative(q, basis.basis.orders[mode],
                                                                     basis.basis.orders[derivative], world, center, scale);
                            const double actual = basis.Derivative<false>(derivative, mode, point);
                            // Compare in dimensionless derivative units so h^-3
                            // amplification cannot make near-zero cancellation fail.
                            const auto beta = basis.basis.orders[derivative];
                            const double unit = std::pow(scale, beta[0] + beta[1] + beta[2]);
                            CHECK(actual * unit == doctest::Approx(expected * unit).epsilon(2e-12).scale(1));
                            if (!frame)
                            {
                                const auto fast = basis.Point<true>(world, center, scale);
                                CHECK(basis.Derivative<true>(derivative, mode, fast) == actual);
                            }
                            if (mode)
                                CHECK(basis.ReconstructionDerivative<false>(derivative, mode - 1, point) * unit ==
                                      doctest::Approx((expected - (derivative ? 0 : basis.Moment(mode))) * unit).epsilon(2e-12).scale(1));
                        }
                }
}

TEST_CASE("Cartesian ordinary and axis-touching radial moments match tensor quadrature")
{
    const double a = std::sqrt((3. + 2. * std::sqrt(6. / 5.)) / 7.);
    const double b = std::sqrt((3. - 2. * std::sqrt(6. / 5.)) / 7.);
    const double wa = (18. - std::sqrt(30.)) / 36., wb = (18. + std::sqrt(30.)) / 36.;
    const std::array<double, 4> nodes{-a, -b, b, a}, weights{wa, wb, wb, wa};
    for (int dim : {2, 3})
    {
        const auto basis = M::MakeCartesianTaylorBasis(dim, 3);
        for (int mode = 0; mode < basis.basis.size; ++mode)
        {
            double integral = 0, radial = 0, zeroMean = 0;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < (dim == 3 ? 4 : 1); ++k)
                    {
                        const T::Point point{nodes[i], nodes[j], dim == 3 ? nodes[k] : 0};
                        const double w = weights[i] * weights[j] * (dim == 3 ? weights[k] : 1) / std::pow(2., dim);
                        const auto alpha = basis.basis.orders[mode];
                        const double value = std::pow(point[0], alpha[0]) * std::pow(point[1], alpha[1]) * std::pow(point[2], alpha[2]);
                        integral += w * value;
                        radial += w * (1 + point[0]) * value;
                        zeroMean += w * (value - basis.Moment(mode));
                    }
            CHECK(basis.Moment(mode) == doctest::Approx(integral).epsilon(2e-14).scale(1));
            CHECK(basis.RadialMoment(mode, .5, .5, {1, 0, 0}) == doctest::Approx(radial).epsilon(2e-14).scale(1));
            CHECK(std::abs(zeroMean) < 2e-14);
        }
    }
}

TEST_CASE("Cartesian basis rejects invalid frames and unsupported orders at setup")
{
    auto q = DNDS::Geom::tGPoint::Identity().eval();
    q(0, 0) = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(M::MakeCartesianTaylorBasis(3, 2, q));
    q = DNDS::Geom::tGPoint::Identity();
    q(0, 0) = 2;
    CHECK_THROWS(M::MakeCartesianTaylorBasis(3, 2, q));
    CHECK_THROWS(M::MakeCartesianTaylorBasis(2, 2, T::Axes(3, false)));
    CHECK_THROWS(M::MakeCartesianTaylorBasis(2, 4));
}

TEST_CASE("Cartesian float identity bypass preserves small displacements at large world offsets")
{
    const auto basis = M::MakeCartesianTaylorBasis(3, 3);
    const T::Point center{1.e8, -1.e8, 1.e8}, world{1.e8 + .125, -1.e8 - .0625, 1.e8 + .1875};
    const auto fast = basis.Point<true, float>(world, center, .25);
    const auto general = basis.Point<false, float>(world, center, .25);
    for (int derivative = 0; derivative < basis.basis.size; ++derivative)
        for (int mode = 0; mode < basis.basis.size; ++mode)
        {
            const auto expected = T::WorldDerivative(DNDS::Geom::tGPoint::Identity(), basis.basis.orders[mode],
                                                     basis.basis.orders[derivative], world, center, .25);
            const auto actual = basis.Derivative<true>(derivative, mode, fast);
            CHECK(actual == basis.Derivative<false>(derivative, mode, general));
            CHECK(actual == doctest::Approx(expected).epsilon(2e-6).scale(1));
        }
}
