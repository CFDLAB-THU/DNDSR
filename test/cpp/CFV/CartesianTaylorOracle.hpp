#pragma once

#include "CFV/Math/CartesianTaylorBasis.hpp"
#include <Eigen/LU>
#include <map>
#include <cmath>

namespace CartesianTaylorTest
{
    namespace M = DNDS::CFV::Math;
    using Powers = std::array<int, 3>;
    using Point = std::array<double, 3>;

    inline DNDS::Geom::tGPoint Axes(int dim, bool reflected)
    {
        const double c = std::cos(.37), s = std::sin(.37);
        DNDS::Geom::tGPoint q = DNDS::Geom::tGPoint::Identity();
        q(0, 0) = c;
        q(0, 1) = -s;
        q(1, 0) = s;
        q(1, 1) = c;
        if (dim == 3)
        {
            DNDS::Geom::tGPoint r = DNDS::Geom::tGPoint::Identity();
            r(1, 1) = c;
            r(1, 2) = -s;
            r(2, 1) = s;
            r(2, 2) = c;
            q = (q * r).eval();
        }
        if (reflected)
            q.col(0) *= -1;
        return q;
    }

    /// Independent polynomial expansion in world coordinates. This does not
    /// use the production derivative ordering transformation or Taylor kernel.
    inline double WorldDerivative(const DNDS::Geom::tGPoint &axes, const Powers &mode,
                                  const Powers &derivative, const Point &world, const Point &center, double halfSide)
    {
        const DNDS::Geom::tGPoint inverse = axes.inverse();
        std::map<Powers, double> polynomial{{Powers{}, 1}};
        for (int axis = 0; axis < 3; ++axis)
            for (int factor = 0; factor < mode[axis]; ++factor)
            {
                std::map<Powers, double> next;
                for (const auto &[power, coefficient] : polynomial)
                    for (int worldAxis = 0; worldAxis < 3; ++worldAxis)
                    {
                        auto key = power;
                        ++key[worldAxis];
                        next[key] += coefficient * inverse(axis, worldAxis);
                    }
                polynomial = std::move(next);
            }
        double result = 0;
        for (const auto &[power, coefficient] : polynomial)
        {
            double term = coefficient;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (power[axis] < derivative[axis])
                {
                    term = 0;
                    break;
                }
                for (int k = 0; k < derivative[axis]; ++k)
                    term *= power[axis] - k;
                term *= std::pow((world[axis] - center[axis]) / halfSide, power[axis] - derivative[axis]);
                term /= std::pow(halfSide, derivative[axis]);
            }
            result += term;
        }
        return result;
    }
}
