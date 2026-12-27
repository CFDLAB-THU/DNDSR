#pragma once

#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "CFV/Plans/CartesianPointGeometryView.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"

namespace DNDS::CFV
{
    /// Borrowed arithmetic basis. Cells carry keys only; moments and the root
    /// derivative transform are shared by every cell. Derivatives use physical
    /// Cartesian coordinates, while modal coefficients use the tree root axes.
    template <int dim>
    struct CartesianPointBasisView
    {
        CartesianPointGeometryView<dim> mesh;
        Geom::GeometryRows<Math::CartesianTaylorBasisParameters, 1> parameters;
        Geom::GeometryRows<uint8_t, 1> active;
        /// All quadrature derivatives on whole and split patches. Each row
        /// stores contiguous modes per derivative, shared by all levels.
        Runtime::ArrayView<const real> referenceFaceBasis;
        index facePoints = 0;
        int modes = 0, availableDerivatives = 0, cachedDerivatives = 0;
        bool identityAxes = true;
        bool axisymmetric = false;

        DNDS_HD_INLINE real MomentCorrection(index cell, int mode) const noexcept
        {
            if (!axisymmetric)
                return 0;
            const auto &parameter = parameters(0, 0);
            return parameter.Moment(mode) - parameter.RadialMoment(mode, mesh.CellCenter(cell)[1],
                                                                   .5 * mesh.CellSide(cell), CartesianRadialDirection<dim>(mesh));
        }

        void ValidateDevice(Runtime::Device device) const
        {
            mesh.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, parameters, active, referenceFaceBasis);
            DNDS_check_throw_info(parameters.RowCount() == 1 && modes > 0 && availableDerivatives == modes + 1 &&
                                      active.RowCount() == mesh.localCells && active.Width() == 1 &&
                                      cachedDerivatives == availableDerivatives && facePoints > 0 && referenceFaceBasis.ElementStride() == 1 &&
                                      referenceFaceBasis.RowCount() == 2 * dim * (1 + (1 << (dim - 1))) * facePoints &&
                                      referenceFaceBasis.Width() == modes * cachedDerivatives,
                                  "invalid Cartesian point-basis extent");
        }
        DNDS_HD_INLINE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.localCells);
            return active(cell, 0) != 0;
        }
        /// Select IdentityFrame outside the hot loop to eliminate the root
        /// rotation entirely for axis-aligned trees.
        template <bool IdentityFrame, class Scalar = real>
        DNDS_HD_INLINE Math::TaylorPointEvaluationT<Scalar> PreparePointInFrame(
            index cell, const std::array<real, 3> &point) const noexcept
        {
            DNDS_HD_assert(IsActive(cell));
            const auto center = mesh.CellCenter(cell);
            std::array<real, 3> worldCenter{};
            for (int axis = 0; axis < dim; ++axis)
                worldCenter[axis] = center[axis];
            return parameters(0, 0).template Point<IdentityFrame, Scalar>(point, worldCenter, .5 * mesh.CellSide(cell));
        }
        template <class Scalar = real>
        DNDS_HD_INLINE Math::TaylorPointEvaluationT<Scalar> PreparePoint(
            index cell, const std::array<real, 3> &point) const noexcept
        {
            return identityAxes ? PreparePointInFrame<true, Scalar>(cell, point)
                                : PreparePointInFrame<false, Scalar>(cell, point);
        }
        template <bool IdentityFrame, class Scalar>
        DNDS_HD_INLINE Scalar EvaluateAtPointInFrame(index cell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                                     int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(derivative >= 0 && derivative < availableDerivatives && mode >= 0 && mode < modes);
            const Scalar value = parameters(0, 0).template ReconstructionDerivative<IdentityFrame>(derivative, mode, point);
            return derivative == 0 && axisymmetric ? value + Scalar(MomentCorrection(cell, mode + 1)) : value;
        }
        template <class Scalar>
        DNDS_HD_INLINE Scalar EvaluateAtPoint(index cell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                              int derivative, int mode) const noexcept
        {
            return identityAxes ? EvaluateAtPointInFrame<true>(cell, point, derivative, mode)
                                : EvaluateAtPointInFrame<false>(cell, point, derivative, mode);
        }
        /// globalPoint = global face ID * facePoints + point within that face.
        /// The explicit parent side distinguishes both occurrences of a self
        /// periodic face; the material cell ID alone cannot identify its side.
        DNDS_HD_INLINE Math::CartesianBasisRow<dim> PrepareFaceRow(index cell, index globalPoint, int side, int derivatives) const noexcept
        {
            DNDS_HD_assert(globalPoint >= 0 && facePoints > 0);
            return PrepareLocalFaceRow(cell, globalPoint / facePoints, globalPoint % facePoints, side, derivatives);
        }
        /// When the face is known, use its local ordinal without decoding
        /// the global quadrature index again for each incident parent.
        DNDS_HD_INLINE Math::CartesianBasisRow<dim> PrepareLocalFaceRow(index cell, index face, index ordinal, int side, int derivatives) const noexcept
        {
            DNDS_HD_assert(IsActive(cell) && derivatives > 0 && derivatives <= cachedDerivatives);
            const index row = CachedFaceRow(cell, face, ordinal, side);
            return {referenceFaceBasis[row].data(), modes, derivatives > 1 ? 2 / mesh.CellSide(cell) : 1};
        }
        DNDS_HD_INLINE real EvaluateFaceRow(index cell, const Math::CartesianBasisRow<dim> &row, int derivative, int mode) const noexcept
        {
            const real value = row(derivative, mode);
            return dim == 2 && derivative == 0 && axisymmetric ? value + MomentCorrection(cell, mode + 1) : value;
        }
        DNDS_HD_INLINE real CachedFaceDerivative(index cell, index globalPoint, int side, int derivative, int mode) const noexcept
        {
            return EvaluateFaceRow(cell, PrepareFaceRow(cell, globalPoint, side, derivative + 1), derivative, mode);
        }
        DNDS_HD_INLINE index CachedFaceRow(index cell, index globalPoint, int side) const noexcept
        {
            DNDS_HD_assert(globalPoint >= 0 && facePoints > 0);
            return CachedFaceRow(cell, globalPoint / facePoints, globalPoint % facePoints, side);
        }
        DNDS_HD_INLINE index CachedFaceRow(index cell, index face, index ordinal, int side) const noexcept
        {
            DNDS_HD_assert(face >= 0 && face < mesh.localFaces && ordinal >= 0 && ordinal < facePoints);
            DNDS_HD_assert((side == 0 || side == 1) && mesh.FaceCells(face)[side] == cell);
            const auto map = mesh.FaceInParent(face, unsigned(side));
            constexpr int patches = 1 + (1 << (dim - 1));
            DNDS_HD_assert(map.boxSide < 2 * dim && map.subface < patches);
            return (index(map.boxSide) * patches + map.subface) * facePoints + ordinal;
        }
        /// Compatibility for unambiguous material incidences.
        DNDS_HD_INLINE real CachedFaceDerivative(index cell, index globalPoint, int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(facePoints > 0 && globalPoint >= 0);
            const auto parents = mesh.FaceCells(globalPoint / facePoints);
            DNDS_HD_assert(parents[0] != parents[1]);
            return CachedFaceDerivative(cell, globalPoint, parents[0] == cell ? 0 : 1, derivative, mode);
        }
        template <class Scalar>
        DNDS_HD_INLINE Scalar Evaluate(index cell, index ordinal, int side, const Math::TaylorPointEvaluationT<Scalar> &point,
                                       int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return DNDS::Math::ScalarCast<Scalar>(CachedFaceDerivative(cell, ordinal, side, derivative, mode));
            return EvaluateAtPoint(cell, point, derivative, mode);
        }
        DNDS_HD_INLINE real Evaluate(index cell, index ordinal, int side, const std::array<real, 3> &point,
                                     int derivative, int mode) const noexcept
        {
            if (ordinal >= 0 && derivative < cachedDerivatives)
                return CachedFaceDerivative(cell, ordinal, side, derivative, mode);
            return Evaluate(cell, ordinal, side, PreparePoint(cell, point), derivative, mode);
        }
    };
}
