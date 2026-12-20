#include "CartesianTaylorBasis.hpp"
#include <Eigen/LU>

namespace DNDS::CFV::Math
{
    void CartesianTaylorBasisParameters::FillReferenceRow(real *row, const std::array<real, 3> &coordinate) const
    {
        const auto point = TaylorPointEvaluation::FromNormalizedWithInverseScale(coordinate, 1.);
        const int modes = basis.size - 1;
        for (int derivative = 0; derivative < basis.size; ++derivative)
            for (int mode = 0; mode < modes; ++mode)
                row[derivative * modes + mode] = identityAxes ? ReconstructionDerivative<true>(derivative, mode, point)
                                                              : ReconstructionDerivative<false>(derivative, mode, point);
    }

    CartesianTaylorBasisParameters MakeCartesianTaylorBasis(int dimension, int degree, const Geom::tGPoint &axes)
    {
        TaylorBasis reference(dimension, degree);
        DNDS_check_throw_info(axes.allFinite() &&
                                  (axes.transpose() * axes - Geom::tGPoint::Identity()).cwiseAbs().maxCoeff() <= 1e-12,
                              "Cartesian basis needs finite orthonormal root axes");
        if (dimension == 2)
            DNDS_check_throw_info(axes(0, 2) == 0 && axes(1, 2) == 0 && axes(2, 0) == 0 &&
                                      axes(2, 1) == 0 && axes(2, 2) == 1,
                                  "2D Cartesian basis axes must preserve the XY plane");
        CartesianTaylorBasisParameters result;
        result.basis = reference.KernelParameters();
        result.identityAxes = (axes.array() == Geom::tGPoint::Identity().array()).all();
        const Geom::tGPoint inverse = axes.inverse();
        for (int axis = 0; axis < 3; ++axis)
            for (int physical = 0; physical < 3; ++physical)
                result.worldToRoot[axis][physical] = inverse(axis, physical);
        SmallMatrix transform;
        transform.setIdentity(reference.Size(), reference.Size());
        reference.Pullback(transform, inverse);
        for (int row = 0; row < reference.Size(); ++row)
            for (int column = 0; column < reference.Size(); ++column)
                result.derivativeTransform[row][column] = transform(row, column);
        return result;
    }
}
