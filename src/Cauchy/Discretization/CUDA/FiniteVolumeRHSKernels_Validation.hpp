#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    template <class Geometry>
    void ValidateRHSBasis(const Geometry &geometry, const RHSKernelControls &controls)
    {
        if (!controls.firstOrder && !controls.direct)
            DNDS_check_throw_info(geometry.hasBasis && PointBasisModeCount(geometry.basis) == controls.modes &&
                                      geometry.basis.availableDerivatives >= (controls.viscous && !controls.primitiveGradient ? controls.dimension + 1 : 1),
                                  "CUDA RHS basis publication is incomplete");
    }
    /// One field admission contract for the stored and arithmetic geometry
    /// launchers. It inspects metadata only, before any numerical kernel runs.
    inline void ValidateRHSField(const RHSField &field, index owned, index ghost, index width, bool requireGhost)
    {
        const auto supported = [](auto view)
        { return !view.offsets && !view.sizes && (!view.RowCount() || view.data) &&
                 ((view.kind == Runtime::RowLayoutKind::Table && view.stride == view.Width()) ||
                  (view.kind == Runtime::RowLayoutKind::TiledColMajorTable && view.stride == 32)); };
        DNDS_check_throw_info(field.owned.RowCount() == owned && field.owned.Width() == width && supported(field.owned),
                              "CUDA RHS requires correctly shaped compact AoS or tiled32 input; padded field rows are unsupported");
        if (requireGhost || field.ghost.RowCount())
            DNDS_check_throw_info(field.ghost.RowCount() == ghost && field.ghost.Width() == width && supported(field.ghost),
                                  "CUDA RHS ghost field is incomplete or has another layout");
    }

    inline void ValidateRHSFaceOperands(Runtime::Device device, const RHSKernelControls &controls,
                                        const RHSFields &fields, const RHSFaceOutputs &output,
                                        const RHSIndices &selected, index owned, index local, index faces, bool requireGhost)
    {
        Runtime::ValidateViewDevices(device, fields, output.high, output.status, output.fallbackCounts, selected);
        DNDS_check_throw_info(output.high.RowCount() == faces && output.high.Width() == controls.components &&
                                  output.high.kind == Runtime::RowLayoutKind::Table && output.high.stride == controls.components &&
                                  output.status.RowCount() == faces &&
                                  (output.fallbackCounts.RowCount() == faces || (controls.mechanical && !output.fallbackCounts.RowCount())),
                              "CUDA RHS face output/profile mismatch");
        const index ghost = local - owned;
        ValidateRHSField(fields.mean, owned, ghost, controls.components, requireGhost);
        const bool reconstruct = !controls.firstOrder && (!controls.direct || controls.linear);
        if (reconstruct)
            ValidateRHSField(fields.reconstruction, owned, ghost, controls.components * (controls.direct ? controls.dimension : controls.modes), requireGhost);
        if (controls.primitiveGradient)
            ValidateRHSField(fields.viscousData, owned, ghost, 5 * controls.dimension, requireGhost);
        else if (reconstruct && controls.viscous && controls.distinctViscous)
            ValidateRHSField(fields.viscousData, owned, ghost, fields.reconstruction.owned.Width(), requireGhost);
        if (fields.centerViscosity.values.RowCount())
            DNDS_check_throw_info(fields.centerViscosity.values.RowCount() == local && controls.components > (controls.mechanical ? 4 : 5),
                                  "CUDA RHS cell turbulence requires a local table and a RANS model");
        if (controls.fluxPolicy.UsesDESDissipation())
            DNDS_check_throw_info(fields.centerViscosity.values.RowCount() == local && fields.centerViscosity.values.Width() == 2,
                                  "CUDA RHS DES dissipation requires a prepared cell shielding column");
        if (fields.hasPreparedMean)
            DNDS_check_throw_info(fields.preparedMean.RowCount() == local && fields.preparedMean.Width() >= 2,
                                  "CUDA RHS prepared means are incomplete");
        if (controls.useStencil && controls.fluxPolicy.transverseSignal)
        {
            DNDS_check_throw_info(fields.hasWave, "CUDA RHS wave stencil was not prepared");
            ValidateRHSField(fields.waveJump, owned, ghost, 1, requireGhost);
        }
        if (controls.fluxPolicy.NeedsPressureBounds(controls.useStencil))
        {
            DNDS_check_throw_info(fields.hasPressure, "CUDA RHS pressure stencil was not prepared");
            ValidateRHSField(fields.pressureMinimum, owned, ghost, 2, requireGhost);
        }
        if (fields.hasIncoming)
            DNDS_check_throw_info(fields.incoming.Width() == controls.components && fields.incoming.kind == Runtime::RowLayoutKind::Table &&
                                      fields.incoming.stride == fields.incoming.Width(),
                                  "CUDA RHS interface values require compact AoS rows");
        if (controls.produceLow)
        {
            output.low.ValidateDevice(device);
            DNDS_check_throw_info(output.low.RowCount() == faces && output.low.Width() == controls.components &&
                                      output.low.kind == Runtime::RowLayoutKind::Table && output.low.stride == controls.components,
                                  "CUDA RHS low face output differs");
        }
        // The boundary-layout owner validates the trace row extent. The
        // optional diagnostic view must still reside on this launch's device.
        if (output.wallForce.RowCount())
            output.wallForce.ValidateDevice(device);
    }
}
