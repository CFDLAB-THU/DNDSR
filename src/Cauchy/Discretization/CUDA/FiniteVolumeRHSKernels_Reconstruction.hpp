#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/RANSReconstruction.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    template <int Modes>
    struct ModalCTAOperands;
    template <int Modes>
    struct CartesianModalCTAOperands;

    template <class Fields>
    inline constexpr bool CartesianModal = std::is_same_v<Fields, CartesianModalCTAOperands<Fields::static_modes>>;

    template <class Fields>
    DNDS_HD_INLINE bool IsShifted(const Fields &fields, const FiniteVolumeDetail::SampleRecord &sample)
    {
        return sample.other == UnInitIndex && sample.boundaryPoint >= 0 &&
               sample.boundaryPoint < fields.boundaryData.RowCount() && fields.boundaryData.Width() == ShiftedWall::Width &&
               fields.boundaryData(sample.boundaryPoint, ShiftedWall::Law) >= 0;
    }

    template <class Fields>
    DNDS_HD_INLINE real Coefficient(const Fields &fields, index cell, int j, bool viscous)
    {
        if constexpr (Fields::separate_roles)
        {
            if constexpr (Fields::static_modes == 0)
                return viscous ? fields.viscousGradients(cell, j) : fields.gradients(cell, j);
            else
                return viscous ? fields.viscousCoefficients(cell, j) : fields.coefficients(cell, j);
        }
        else
            return viscous ? fields.viscousData(cell, j) : fields.reconstruction(cell, j);
    }

    /// Evaluate P(B) in exactly the coefficient variant in use at F.
    /// The wall site already carries a physical offset or mean-free basis.
    template <class Fields, size_t C>
    DNDS_DEVICE_CALLABLE NumericalStatus ShiftTrace(const RHSKernelControls &controls, const Fields &fields,
                                                    const FiniteVolumeDetail::SampleRecord &sample,
                                                    std::array<real, C> &values, bool exterior, index *fallbacks = nullptr,
                                                    std::array<real, C> *wallValues = nullptr)
    {
        // Keep status data local in the shapes shared by multiple CUDA
        // units. Literal aggregate returns can alias at device link.
        NumericalStatus status;
        if constexpr (C < 4 || C > 7)
        {
            status.code = NumericalError::UnsupportedRequest;
            status.detail = 6260;
            return status;
        }
        else
        {
            const auto site = fields.boundaryData[sample.boundaryPoint];
            const bool viscous = !exterior && controls.distinctViscous && !controls.primitiveGradient;
            const int count = controls.firstOrder ? 0 : controls.direct ? (controls.linear ? controls.dimension : 0)
                                                                        : controls.modes;
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                ShiftedWall::State wall{}, face{};
                std::array<real, C> fullWall{};
                for (int c = 0; c < int(C); ++c)
                {
                    fullWall[c] = fields.mean(sample.cell, c);
                    if (!attempt)
                        for (int j = 0; j < count; ++j)
                            fullWall[c] += Coefficient(fields, sample.cell, c * count + j, viscous) * site[ShiftedWall::Basis + j];
                }
                const int flowCount = site[ShiftedWall::Gamma] > 0 ? 5 : 4;
                for (int c = 0; c < flowCount; ++c)
                {
                    face[c] = values[c];
                    wall[c] = fullWall[c];
                }
                if (ShiftedWall::Apply(site, wall, face, exterior))
                {
                    for (int c = 0; c < flowCount; ++c)
                        values[c] = face[c];
                    if (wallValues)
                        *wallValues = fullWall;
                    return status;
                }
                if (attempt || !(controls.positivity || controls.faceFallback))
                    break;
                if (fallbacks)
                    ++*fallbacks;
            }
            status.code = NumericalError::InvalidState;
            status.detail = 6262;
            return status;
        }
    }
    template <int Components, class Fields>
    DNDS_HD_INLINE void MeanPoint(const Fields &fields, index iCell, PerfectGasKernelPoint<Components> &point) noexcept
    {
        // Share the auxiliary/RHS mean loader. Gradients are explicitly absent
        // here; reconstructed point gradients are filled below, not borrowed
        // from a previous auxiliary calculation.
        point.Load(iCell, fields.mean, fields.mean, 0, false);
    }
    template <int Components, class Fields>
    DNDS_HD_INLINE void MeanValuesOnly(const Fields &fields, index iCell, PerfectGasKernelPoint<Components> &point) noexcept
    {
        const auto row = fields.mean[iCell];
        for (int j = 0; j < Components; ++j)
            point.values[j] = row[j];
    }
    template <int Components>
    DNDS_HD_INLINE void RotateValuesOnly(std::array<real, Components> &values, const std::array<real, 9> &rotation, int vectorFirst) noexcept
    {
        const real v0 = values[vectorFirst], v1 = values[vectorFirst + 1], v2 = values[vectorFirst + 2];
        for (int j = 0; j < 3; ++j)
            values[vectorFirst + j] = rotation[j + 0] * v0 + rotation[j + 3] * v1 + rotation[j + 6] * v2;
    }
    /// The sample's other center is already a periodic coordinate image in
    /// the anchor frame. Undo only the vector map, then add the native center.
    template <class Geometry>
    DNDS_HD_INLINE Vector3 ParentPoint(const Geometry &geometry, const FiniteVolumeDetail::SampleRecord &sample, bool other) noexcept
    {
        if (!other)
            return sample.ownPoint;
        Vector3 result{}, delta{};
        const auto center = geometry.CellCenter(sample.other);
        for (int d = 0; d < 3; ++d)
            delta[d] = sample.ownPoint[d] - sample.otherPoint[d];
        for (int d = 0; d < 3; ++d)
        {
            if (sample.changesFrame)
                for (int k = 0; k < 3; ++k)
                    result[d] += sample.rotation[k + 3 * d] * delta[k];
            else
                result[d] = delta[d];
            result[d] += center[d];
        }
        return result;
    }
    template <int Components, class PolynomialScalar = real, class Fields, class Params, class Point, class Geometry>
    DNDS_DEVICE_CALLABLE void ReconstructPoint(const Geometry &geometry, const Params &parameters,
                                               const RHSKernelControls &controls, const Fields &fields,
                                               const FiniteVolumeDetail::SampleRecord &sample, bool other,
                                               Point &point, index &fallbacks,
                                               std::array<real, Components> *viscousValues = nullptr) noexcept
    {
        const index iCell = other ? sample.other : sample.cell;
        point.Load(iCell, fields.mean, fields.mean, 0, false);
        const bool separateViscousValues = viscousValues && controls.viscous && controls.distinctViscous && !controls.primitiveGradient;
        if (separateViscousValues)
            *viscousValues = point.values;
        const int dimension = Fields::static_dimension ? Fields::static_dimension : controls.dimension;
        if (!controls.firstOrder && (!controls.direct || controls.linear))
        {
            using S = PolynomialScalar;
            std::array<S, Components> values{};
            std::array<S, Components> visValues{};
            std::array<std::array<S, 3>, Components> gradients{};
            for (int j = 0; j < Components; ++j)
            {
                values[j] = DNDS::Math::ScalarCast<S>(point.values[j]);
                if (separateViscousValues)
                    visValues[j] = values[j];
            }
            const int modes = Fields::separate_roles || Fields::static_modes ? Fields::static_modes : controls.modes;
            const bool direct = Fields::separate_roles ? Fields::static_modes == 0 : controls.direct;
            // These operands can have different static extents (primitive
            // gradients versus modal coefficients). Select scalar values,
            // without decaying either typed view back to a dynamic policy.
            const auto coefficient = [&](int j)
            { return Coefficient(fields, iCell, j, false); };
            const auto viscous = [&](int j)
            { return Coefficient(fields, iCell, j, controls.distinctViscous && !controls.primitiveGradient); };
            if (direct)
            {
                const auto position = ParentPoint(geometry, sample, other);
                const auto barycenter = geometry.CellBarycenter(iCell);
                for (int j = 0; j < Components; ++j)
                    for (int d = 0; d < dimension; ++d)
                    {
                        const S dx = DNDS::Math::ScalarCast<S>(position[d]) - DNDS::Math::ScalarCast<S>(barycenter[d]);
                        const S sharedCoefficient = DNDS::Math::ScalarCast<S>(coefficient(j * dimension + d));
                        values[j] += sharedCoefficient * dx;
                        if (separateViscousValues)
                            visValues[j] += DNDS::Math::ScalarCast<S>(viscous(j * dimension + d)) * dx;
                        if (controls.viscous && !controls.primitiveGradient)
                            gradients[j][d] = controls.distinctViscous ? DNDS::Math::ScalarCast<S>(viscous(j * dimension + d)) : sharedCoefficient;
                    }
            }
            else
            {
                const int derivatives = controls.viscous && !controls.primitiveGradient ? dimension + 1 : 1;
                const int side = other ? 1 - sample.side : sample.side;
                constexpr bool stored = std::is_same_v<std::decay_t<decltype(geometry.basis)>, CFV::ReconstructionPointBasisView>;
                // Pipeline the 128-lane Cartesian P2/P3 gas specialization.
                constexpr bool pipeline = CartesianModal<Fields> && std::is_same_v<S, real>;
                const auto prepared = [&]()
                {
                    if constexpr (stored)
                    {
                        if (derivatives > geometry.basis.cachedDerivatives)
                            return geometry.basis.template PreparePoint<S>(iCell, ParentPoint(geometry, sample, other));
                        return CFV::Math::TaylorPointEvaluationT<S>{};
                    }
                    else if constexpr (pipeline)
                    {
                        if (fields.HasSharedGeometry())
                            return fields.InteriorBasis(geometry, sample.point, side);
                        const index ordinal = sample.point - sample.face * geometry.basis.facePoints;
                        return geometry.basis.PrepareLocalFaceRow(iCell, sample.face, ordinal, side, derivatives);
                    }
                    else
                        return geometry.basis.PrepareFaceRow(iCell, sample.point, side, derivatives);
                }();
                // Consume one modal basis across all equations before advancing.
                // This keeps the original per-equation summation order while
                // avoiding a 4x19 thread-local table in the hot face kernel.
                S upcoming[4]{};
                if constexpr (pipeline)
                    prepared.template LoadMode<Fields::static_modes>(0, derivatives > 1, upcoming);
                for (int mode = 0; mode < modes; ++mode)
                {
                    S basis[4];
                    if constexpr (pipeline)
                    {
                        for (int d = 0; d < 4; ++d)
                            basis[d] = upcoming[d];
                        if (mode + 1 < modes)
                            prepared.template LoadMode<Fields::static_modes>(mode + 1, derivatives > 1, upcoming);
                    }
                    else
                        for (int d = 0; d < derivatives; ++d)
                            if constexpr (stored)
                                basis[d] = geometry.basis.Evaluate(iCell, sample.point, side, prepared, d, mode);
                            else
                                basis[d] = DNDS::Math::ScalarCast<S>(geometry.basis.EvaluateFaceRow(iCell, prepared, d, mode));
                    for (int j = 0; j < Components; ++j)
                    {
                        const S value = DNDS::Math::ScalarCast<S>(coefficient(j * modes + mode));
                        values[j] += value * basis[0];
                        if (derivatives > 1)
                        {
                            const S viscousValue = controls.distinctViscous ? DNDS::Math::ScalarCast<S>(viscous(j * modes + mode)) : value;
                            if (separateViscousValues)
                                visValues[j] += viscousValue * basis[0];
                            for (int d = 1; d < derivatives; ++d)
                                gradients[j][d - 1] += viscousValue * basis[d];
                        }
                    }
                }
            }
            for (int j = 0; j < Components; ++j)
            {
                point.values[j] = DNDS::Math::ScalarCast<real>(values[j]);
                if (separateViscousValues)
                    (*viscousValues)[j] = DNDS::Math::ScalarCast<real>(visValues[j]);
                for (int d = 0; d < dimension; ++d)
                    point.gradients[j][d] = DNDS::Math::ScalarCast<real>(gradients[j][d]);
            }
        }
        const auto prepareRans = [&](auto firstComponent, Physics::RANS::ModelKind kind)
        {
            constexpr int first = decltype(firstComponent)::value;
            std::array<real, Components - first> mean;
            for (int j = 0; j < Components - first; ++j)
                mean[j] = fields.mean(iCell, first + j);
            const RANSReconstructionView rans{kind, Components - first};
            const SpanView<real> values{point.values.data() + first, Components - first};
            rans.ApplyFacePoint(mean, values, controls.ransMeanFaceValues);
        };
        if constexpr (std::is_same_v<Point, ACM::KernelPoint<Components>>)
        {
            if constexpr (Components > 4)
                prepareRans(std::integral_constant<int, 4>{}, parameters.rans.kind);
        }
        else
        {
            if constexpr (Components > 5)
                prepareRans(std::integral_constant<int, 5>{}, parameters.physics.rans.kind);
            if (controls.primitiveGradient)
            {
                for (int j = 0; j < 5; ++j)
                    for (int d = 0; d < dimension; ++d)
                        if constexpr (Fields::separate_roles)
                            point.gradients[j][d] = fields.primitiveGradients(iCell, j * dimension + d);
                        else
                            point.gradients[j][d] = fields.viscousData(iCell, j * dimension + d);
            }
            // PP POLICY: temporary point fallback only. Raw coefficient/gradient
            // arrays are unchanged. Perfect gas has no composition to project.
            if ((controls.positivity || controls.faceFallback) &&
                !(controls.positivity ? parameters.thermal.ClippedReferenceAdmissible(point.values) : parameters.thermal.Admissible(point.values)))
            {
                ++fallbacks;
                MeanValuesOnly(fields, iCell, point);
            }
        }
        if (other && sample.changesFrame)
        {
            point.Rotate(sample.rotation);
            if (separateViscousValues)
                RotateValuesOnly<Components>(*viscousValues, sample.rotation, std::is_same_v<Point, ACM::KernelPoint<Components>> ? 0 : 1);
        }
    }
    DNDS_HD_INLINE NumericalResult<Riemann::AcousticState> Acoustic(const PerfectGas &gas, const FlowState &flow) noexcept
    {
        const auto point = TryPerfectGasPoint(gas, flow, false);
        if (!point)
            return point.status;
        return Riemann::AcousticState{{flow, point.value.thermo.pressure}, point.value.thermo.soundSpeed};
    }
    template <int Components, class Fields>
    DNDS_HD_INLINE NumericalResult<Riemann::AcousticState> PointAcoustic(const RHSKernelParameters &parameters,
                                                                         const RHSKernelControls &controls, const Fields &fields,
                                                                         const FiniteVolumeDetail::SampleRecord &sample, bool other,
                                                                         PerfectGasKernelPoint<Components> &point, index &fallbacks) noexcept
    {
        auto result = Acoustic(parameters.physics.gas, point.Flow());
        if (!result && (controls.positivity || controls.faceFallback) && Physics::AllowsMeanFallback(result.status))
        {
            ++fallbacks;
            MeanValuesOnly(fields, other ? sample.other : sample.cell, point);
            // The fallback mean lives in its own cell axes; restore the same
            // anchor frame as the successful reconstructed point, even for a
            // periodic self-neighbor with an identical local cell index.
            if (other && sample.changesFrame)
                RotateValuesOnly<Components>(point.values, sample.rotation, 1);
            result = Acoustic(parameters.physics.gas, point.Flow());
        }
        return result;
    }
    template <bool Mean, class Fields, class Geometry>
    DNDS_DEVICE_CALLABLE inline NumericalResult<FlowState> BoundaryFlow(const Geometry &geometry, const RHSKernelParameters &parameters,
                                                                        const RHSKernelControls &controls,
                                                                        const Fields &fields, const FiniteVolumeDetail::SampleRecord &sample,
                                                                        const FlowState &inside, bool exterior) noexcept
    {
        const auto &condition = geometry.conditions(sample.zoneSlot, 0);
        if (IsShifted(fields, sample))
        {
            auto result = inside;
            if constexpr (Mean)
            {
                if (!ShiftedWall::ApplyMean(fields.boundaryData[sample.boundaryPoint], result, exterior))
                {
                    NumericalStatus status;
                    status.code = NumericalError::InvalidState;
                    status.detail = 6262;
                    return status;
                }
            }
            else
            {
                const auto status = ShiftTrace(controls, fields, sample, result, exterior);
                if (!status)
                    return status;
            }
            return result;
        }
        if (condition.kind == BoundaryKind::Interface)
        {
            if (!fields.hasIncoming || sample.boundaryPoint < 0 || sample.boundaryPoint >= fields.incoming.RowCount())
                return NumericalStatus{NumericalError::InvalidInput, 2};
            FlowState result;
            for (int j = 0; j < 5; ++j)
                result[j] = fields.incoming(sample.boundaryPoint, j);
            return result;
        }
        return TryPerfectGasBoundaryValue(condition, parameters.physics.gas, inside, sample.normal, sample.ownPoint,
                                          controls.time, controls.frame, exterior);
    }
    template <int Components, class Fields, class Geometry>
    DNDS_DEVICE_CALLABLE NumericalStatus BoundaryPointValues(const Geometry &geometry, const RHSKernelParameters &parameters,
                                                             const RHSKernelControls &controls,
                                                             const Fields &fields, const FiniteVolumeDetail::SampleRecord &sample,
                                                             std::array<real, Components> &values, bool exterior, index *fallbacks = nullptr) noexcept
    {
        const auto &condition = geometry.conditions(sample.zoneSlot, 0);
        if (IsShifted(fields, sample))
        {
            std::array<real, Components> atWall{};
            auto status = ShiftTrace(controls, fields, sample, values, exterior, fallbacks, &atWall);
            if (!status)
                return status;
            if constexpr (Components > 5)
            {
                if (condition.kind == BoundaryKind::NoSlipWall)
                {
                    std::array<real, Components> mean{}, target = atWall;
                    for (int j = 0; j < Components; ++j)
                        mean[j] = fields.mean(sample.cell, j);
                    status = TryPerfectGasBoundaryState<Components>(condition, parameters.physics.gas, parameters.physics.rans.kind,
                                                                    target, mean, geometry.hasWall ? geometry.wallMean(sample.cell, 0) : 0,
                                                                    sample.normal, sample.ownPoint, controls.time, controls.frame, false);
                    if (!status)
                        return status;
                    for (int j = 5; j < Components; ++j)
                        values[j] += (exterior ? 2 : 1) * (target[j] - atWall[j]);
                }
            }
            return status;
        }
        if (condition.kind == BoundaryKind::Interface)
        {
            NumericalStatus status;
            if (!fields.hasIncoming || sample.boundaryPoint < 0 || sample.boundaryPoint >= fields.incoming.RowCount())
            {
                status.code = NumericalError::InvalidInput;
                status.detail = 2;
                return status;
            }
            for (int j = 0; j < Components; ++j)
                values[j] = exterior ? fields.incoming(sample.boundaryPoint, j) : .5 * (values[j] + fields.incoming(sample.boundaryPoint, j));
            return status;
        }
        std::array<real, Components> mean;
        for (int j = 0; j < Components; ++j)
            mean[j] = fields.mean(sample.cell, j);
        return TryPerfectGasBoundaryState<Components>(condition, parameters.physics.gas, parameters.physics.rans.kind, values, mean,
                                                      geometry.hasWall ? geometry.wallMean(sample.cell, 0) : 0, sample.normal, sample.ownPoint, controls.time, controls.frame, exterior);
    }
}
