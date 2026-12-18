#include "Cauchy/Discretization/GradientStencilGeometry.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeReconstructionKernels.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeSampleKernels.hpp"
#include "Cauchy/Physics/CompactGradientCharacteristics.hpp"
#include "DNDS/Core/OMP.hpp"
namespace DNDS::Cauchy::CPU
{
    NumericalStatus ValidateFaceCharacteristicMatrices(
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows> forward,
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows> inverse) noexcept
    {
        using Matrix = Eigen::Matrix<real, 5, 5>;
        return OMP::ForRowsStatus(0, forward.RowCount(), [&](index iFace) -> NumericalStatus
                                  {
            const Eigen::Map<const Matrix> left(forward[iFace].data()), right(inverse[iFace].data());
            const Matrix product = left * right;
            if (!left.allFinite() || !right.allFinite() || !product.isApprox(Matrix::Identity(), 1e-10))
                return NumericalStatus{NumericalError::InvalidState}.At(-1, iFace);
            return {}; });
    }
    template <class Stencil>
    NumericalResult<index> PrepareFaceCharacteristicMatrices(Stencil stencil, RHSFieldView u, index firstComponent,
                                                             Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> l,
                                                             Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> r,
                                                             std::optional<PerfectGas> gas,
                                                             std::optional<MeanThermodynamicView> thermodynamics,
                                                             Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> compact,
                                                             bool checkInverse) noexcept
    {
        const auto &metric = stencil.metric;
        // The wrapper selects one provider, once. No EOS/worker call occurs
        // inside the face loop; mixtures consume the cached mean properties.
        if (bool(gas) == bool(thermodynamics) ||
            (thermodynamics && (!thermodynamics->HasCharacteristics() || thermodynamics->RowCount() != metric.NumCellProc())))
            return NumericalStatus{NumericalError::InvalidInput};
        // Unconsumed rows remain explicit identities so optional diagnostics
        // never inspect undefined data or touch an inactive mean.
        OMP::ForRows(0, l.RowCount(), [&](index face)
                     {
            for (index j = 0; j < 25; ++j) l(face, j) = r(face, j) = real(j % 6 == 0); });
        index fallbacks = 0;
        const auto loadFlow = [&](index iCell)
        {
            FlowState value;
            for (int j = 0; j < 5; ++j)
                value[j] = u(iCell, firstComponent + j);
            return value;
        };
        const auto compute = [&](index iAux) -> NumericalResult<index>
        {
            const auto iFace = compact.RowCount() ? iAux : stencil.stencilFaces(iAux, 0);
            if (compact.RowCount())
            {
                for (int j = 0; j < CompactGradientCharacteristics::Width; ++j)
                    compact(iFace, j) = 0;
            }
            if (!GradientCharacteristicFaceUsed(stencil, iFace))
                return index(0);
            const auto cells = stencil.topology.FaceCells(iFace);
            const int side = stencil.EvaluationSide(iFace);
            const index own = cells[side], other = cells[1 - side];
            const auto left = loadFlow(own);
            auto right = left;
            if (other >= 0 && other < metric.NumCellProc())
                right = stencil.metric.periodic.Rotates(iFace)
                            ? FiniteVolumeDetail::RotateState(loadFlow(other), stencil.metric.periodic.OtherRotation(iFace, side))
                            : loadFlow(other);
            else if (other == UnInitIndex && stencil.MirrorsBoundary(iFace))
                right = FiniteVolumeDetail::RotateState(left, GradientBoundaryReflection(stencil, iFace));
            const auto normal = stencil.FluxFaceNormal(iFace, side);
            const index rightCell = other >= 0 && other < metric.NumCellProc() ? other : own;
            const auto result = thermodynamics
                                    ? TryCachedMeanCharacteristics(left, right, thermodynamics->Characteristics(own),
                                                                   thermodynamics->Characteristics(rightCell), {normal[0], normal[1], normal[2]}, checkInverse)
                                    : TryPerfectGasCharacteristics(*gas, left, right, {normal[0], normal[1], normal[2]}, checkInverse);
            if (!result)
                return result.status.At(own, iFace);
            const auto &matrices = result.value;
            if (l.RowCount())
                for (index j = 0; j < 25; ++j)
                    l(iFace, j) = matrices.forward[j], r(iFace, j) = matrices.inverse[j];
            if (compact.RowCount())
            {
                const auto basis = CompactGradientCharacteristics::Prepare({normal[0], normal[1], normal[2]}, matrices);
                for (int j = 0; j < CompactGradientCharacteristics::Width; ++j)
                    compact(iFace, j) = basis.value[j];
            }
            return index(matrices.componentwiseFallback);
        };
        const int threads = OMP::DistributedThreads();
        const index faceCount = compact.RowCount() ? compact.RowCount() : stencil.stencilFaces.RowCount();
        if (threads == 1)
        {
            for (index iAux = 0; iAux < faceCount; ++iAux)
            {
                const auto result = compute(iAux);
                if (!result)
                    return result.status;
                fallbacks += result.value;
            }
            return fallbacks;
        }
        NumericalStatus failure;
        index firstFailure = faceCount;
#if defined(DNDS_USE_OMP) && defined(DNDS_DIST_MT_USE_OMP)
#    pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : fallbacks)
#endif
        for (index iAux = 0; iAux < faceCount; ++iAux)
        {
            const auto result = compute(iAux);
            if (result)
                fallbacks += result.value;
            else
            {
#if defined(DNDS_USE_OMP) && defined(DNDS_DIST_MT_USE_OMP)
#    pragma omp critical(DNDS_CHARACTERISTIC_FAILURE)
#endif
                {
                    if (iAux < firstFailure)
                        firstFailure = iAux, failure = result.status;
                }
            }
        }
        if (!failure)
            return failure;
        return fallbacks;
    }
#define DNDS_INSTANTIATE_CHARACTERISTICS(Stencil) \
    template NumericalResult<index> PrepareFaceCharacteristicMatrices(Stencil, RHSFieldView, index, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>, std::optional<PerfectGas>, std::optional<MeanThermodynamicView>, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>, bool) noexcept;
    DNDS_INSTANTIATE_CHARACTERISTICS(FiniteVolumeStencilView)
    DNDS_INSTANTIATE_CHARACTERISTICS(CartesianFiniteVolumeStencilView<2>)
    DNDS_INSTANTIATE_CHARACTERISTICS(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_INSTANTIATE_CHARACTERISTICS

}
