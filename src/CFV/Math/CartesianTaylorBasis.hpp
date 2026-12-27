#pragma once

#include "CFV/Math/TaylorBasis.hpp"
#include "DNDS/Core/Errors.hpp"

namespace DNDS::CFV::Math
{
    /// One borrowed quadrature row. Modes are contiguous within a derivative.
    /// Taylor derivative ordinals are grouped by total degree through P3.
    template <int dim>
    struct CartesianBasisRow
    {
        const real *values = nullptr;
        int modes = 0;
        real inverseScale = 1;

        /// Load one value and optionally its first physical derivatives.
        /// The caller holds the prepared row and supplies its static width.
        template <int Modes>
        DNDS_HD_INLINE void LoadMode(int mode, bool gradient, real (&result)[dim + 1]) const noexcept
        {
            static_assert(Modes >= dim);
            DNDS_HD_assert(modes == Modes && mode >= 0 && mode < Modes);
            result[0] = values[mode];
            if (gradient)
                for (int d = 1; d <= dim; ++d)
                    result[d] = values[d * Modes + mode] * inverseScale;
        }

        DNDS_DEVICE_CALLABLE real operator()(int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(mode >= 0 && mode < modes && derivative >= 0 && derivative <= modes);
            real value = values[derivative * modes + mode];
            if (derivative > 0)
                value *= inverseScale;
            if (derivative >= dim + 1)
                value *= inverseScale;
            if (derivative >= (dim + 1) * (dim + 2) / 2)
                value *= inverseScale;
            return value;
        }
    };

    /// One plan-wide root-frame adapter. It owns no cell data: h/2 and centers
    /// come from the geometric key. Coefficients stay in the root frame;
    /// derivative rows are physical Cartesian components. Retain/place this
    /// small shared object once, rather than copying it into every cell.
    struct CartesianTaylorBasisParameters
    {
        TaylorBasisParameters basis;
        std::array<std::array<real, 3>, 3> worldToRoot{};
        std::array<std::array<real, 20>, 20> derivativeTransform{};
        bool identityAxes = true;

        /// Write all derivatives at unit half-side, with the root transform
        /// already applied. Radial corrections depend on the consuming cell.
        void FillReferenceRow(real *row, const std::array<real, 3> &coordinate) const;

        DNDS_DEVICE_CALLABLE static real MonomialMean(const std::array<int, 3> &powers) noexcept
        {
            real value = 1;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (powers[axis] % 2)
                    return 0;
                value /= real(powers[axis] + 1);
            }
            return value;
        }
        DNDS_DEVICE_CALLABLE real Moment(int mode) const noexcept
        {
            return MonomialMean(basis.orders[mode]);
        }
        /// Mean in the affine radial measure r=rc+s*a.dot(xi). The consumer
        /// admits only positive cell mean radius and nonnegative cell radius.
        /// No radial coordinates or moments are stored per cell here.
        DNDS_DEVICE_CALLABLE real RadialMoment(int mode, real centerRadius, real halfSide,
                                               const std::array<real, 3> &radialDirection) const noexcept
        {
            real value = Moment(mode);
            for (int axis = 0; axis < basis.dimension; ++axis)
            {
                auto powers = basis.orders[mode];
                ++powers[axis];
                value += halfSide / centerRadius * radialDirection[axis] * MonomialMean(powers);
            }
            return value;
        }
        /// Select IdentityFrame once in a typed operator dispatch. No rotation
        /// arithmetic remains in that specialization's point or mode loops.
        template <bool IdentityFrame, class Scalar = real>
        DNDS_DEVICE_CALLABLE TaylorPointEvaluationT<Scalar> Point(
            const std::array<real, 3> &world, const std::array<real, 3> &center, real halfSide) const noexcept
        {
            // Center in the geometry precision before choosing numerical
            // precision. Narrowing large world coordinates first can erase a
            // small but represented cell-relative displacement.
            std::array<Scalar, 3> centered{};
            for (int axis = 0; axis < basis.dimension; ++axis)
                centered[axis] = Scalar(world[axis] - center[axis]);
            std::array<Scalar, 3> local{};
            if constexpr (IdentityFrame)
                local = centered;
            else
                for (int axis = 0; axis < basis.dimension; ++axis)
                    for (int physical = 0; physical < basis.dimension; ++physical)
                        local[axis] += Scalar(worldToRoot[axis][physical]) * centered[physical];
            const auto inverse = Scalar(1) / Scalar(halfSide);
            for (auto &value : local)
                value *= inverse;
            return TaylorPointEvaluationT<Scalar>::FromNormalizedWithInverseScale(local, inverse);
        }
        template <bool IdentityFrame, class Scalar>
        DNDS_DEVICE_CALLABLE Scalar Derivative(int derivative, int mode,
                                               const TaylorPointEvaluationT<Scalar> &point) const noexcept
        {
            if constexpr (IdentityFrame)
                return basis.Derivative(derivative, mode, point);
            Scalar value = 0;
            for (int local = 0; local < basis.size; ++local)
                if (derivativeTransform[derivative][local] != 0)
                    value += Scalar(derivativeTransform[derivative][local]) * basis.Derivative(local, mode, point);
            return value;
        }
        template <bool IdentityFrame, class Scalar>
        DNDS_DEVICE_CALLABLE Scalar ReconstructionDerivative(int derivative, int coefficient,
                                                             const TaylorPointEvaluationT<Scalar> &point) const noexcept
        {
            const auto value = Derivative<IdentityFrame>(derivative, coefficient + 1, point);
            return derivative == 0 ? value - Scalar(Moment(coefficient + 1)) : value;
        }
    };

    /// Checked CPU setup. Axes are numerically orthonormal, including reflected
    /// roots. The represented inverse is used consistently for points and
    /// derivatives; rounded rotations are not treated as exactly orthogonal.
    CartesianTaylorBasisParameters MakeCartesianTaylorBasis(int dimension, int degree,
                                                            const Geom::tGPoint &axes = Geom::tGPoint::Identity());
}
