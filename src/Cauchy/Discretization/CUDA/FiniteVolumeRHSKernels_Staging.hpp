#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Inputs.hpp"
#include "DNDS/Core/Span.hpp"
#include <array>

namespace DNDS::Cauchy::CUDA::Detail
{
    /** @brief One face's parent rows in a borrowed shared-memory staging bank.
     * @details This numerical adapter owns nothing. The CTA retires its bank
     * only after all consuming lanes join. Equal periodic parent cell IDs
     * denote the same native state; point arithmetic applies the image map.
     * Width is fixed by the C/M/D role. The pointer already includes that
     * role's offset, leaving only the parent identity and pitch at runtime.
     */
    template <int Width = 0>
    struct StagedFaceField
    {
        static constexpr size_t extent = size_t(Width);
        using Row = Runtime::RowSpan<const real, false, extent, extent, 1>;
        const real *values = nullptr;
        index own = UnInitIndex, pitch = 0;
        DNDS_HD_INLINE Row operator[](index iCell) const
        {
            return {values + (iCell == own ? 0 : 1) * pitch, Width, 1};
        }
        DNDS_HD_INLINE real operator()(index iCell, index j) const
        {
            return (*this)[iCell][j];
        }
    };

    /// Shared-memory indexing preserves the same C/M/D operand roles as the
    /// host-projected whole-array views. Physical gradients are never modal
    /// coefficient rows, including the non-VR M=0 path.
    template <int Components, int Modes, int Dimension, template <int> class Field, class Prepared = Field<2>>
    struct StaticFaceOperands
    {
        static constexpr int static_modes = Modes, static_dimension = Dimension;
        static constexpr bool separate_roles = true;
        Field<Components> mean;
        Field<Components * Modes> coefficients, viscousCoefficients;
        Field<Components * Dimension> gradients, viscousGradients;
        Field<5 * Dimension> primitiveGradients;
        Field<1> waveJump;
        Field<2> pressureMinimum;
        Prepared preparedMean;
        // Reuse the launch metadata in both face mappings. Only the parent
        // rows and the shared bank offsets are specific to the current face.
        const CellCenterViscosityView &centerViscosity;
        const RHSInput &boundaryData;
        const Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<Components, Components>> &incoming;
        bool hasPreparedMean, hasIncoming, hasWave, hasPressure;

        __device__ __forceinline__ StaticFaceOperands(const RHSShapeFields<Components, Modes, Dimension> &input, Prepared prepared)
            : preparedMean(prepared), centerViscosity(input.centerViscosity), boundaryData(input.boundaryData),
              incoming(input.incoming), hasPreparedMean(input.hasPreparedMean), hasIncoming(input.hasIncoming),
              hasWave(input.hasWave), hasPressure(input.hasPressure) {}
    };

    template <int C, int M, int D>
    using StagedFaceFields = StaticFaceOperands<C, M, D, StagedFaceField>;

    // The separate 128-thread instantiation can use a larger register
    // budget in both the kernel and its point evaluator. A distinct operand
    // type prevents device-link coalescing with the 512-thread catalog.
    template <int Modes>
    struct ModalCTAOperands : StagedFaceFields<5, Modes, 3>
    {
        using StagedFaceFields<5, Modes, 3>::StagedFaceFields;

        // Both meshes resolve the canonical parent pair during staging.
        // Keep it for each quadrature point, including routed interfaces.
        index face = UnInitIndex;
        std::array<index, 2> parents{UnInitIndex, UnInitIndex};
    };

    template <int C, int M, int D>
    __device__ const real *FaceStageSource(const RHSShapeFields<C, M, D> &fields, const RHSKernelControls &controls,
                                           RHSFaceStageShape shape, index iCell, int column)
    {
        if (iCell == UnInitIndex)
            return nullptr;
        if (column < C)
            return &fields.mean(iCell, column);
        column -= C;
        if (column < shape.reconstruction)
            return &fields.reconstruction(iCell, column);
        column -= shape.reconstruction;
        if (column < shape.viscous)
        {
            if (controls.primitiveGradient)
                return &fields.viscous.primitive(iCell, column);
            if constexpr (M == 0)
                return &fields.viscous.gradients(iCell, column);
            else
                return &fields.viscous.coefficients(iCell, column);
        }
        column -= shape.viscous;
        if (column < 2)
            return fields.hasPreparedMean ? &fields.preparedMean(iCell, column) : nullptr;
        if (column == 2)
            return controls.useStencil && controls.fluxPolicy.transverseSignal ? &fields.waveJump(iCell, 0) : nullptr;
        return controls.fluxPolicy.NeedsPressureBounds(controls.useStencil) ? &fields.pressureMinimum(iCell, column - 3) : nullptr;
    }

    template <int C, int M, int D>
    __device__ __forceinline__ void BindFaceStage(StagedFaceFields<C, M, D> &result, SpanView<const real, false> bank,
                                                  RHSFaceStageShape shape, int slot, index own, const RHSKernelControls &controls)
    {
        const auto values = bank.Subspan(index(slot) * 2 * shape.width, 2 * shape.width);
        result.mean = {values.data(), own, shape.width};
        if constexpr (M == 0)
        {
            result.gradients = {values.data() + C, own, shape.width};
            result.viscousGradients = {values.data() + (controls.distinctViscous ? shape.ViscousFirst() : C), own, shape.width};
        }
        else
        {
            result.coefficients = {values.data() + C, own, shape.width};
            result.viscousCoefficients = {values.data() + (controls.distinctViscous ? shape.ViscousFirst() : C), own, shape.width};
        }
        if (controls.primitiveGradient)
            result.primitiveGradients = {values.data() + shape.ViscousFirst(), own, shape.width};
        result.preparedMean = {values.data() + shape.AuxFirst(), own, shape.width};
        result.waveJump = {values.data() + shape.AuxFirst() + 2, own, shape.width};
        result.pressureMinimum = {values.data() + shape.AuxFirst() + 3, own, shape.width};
    }
}
