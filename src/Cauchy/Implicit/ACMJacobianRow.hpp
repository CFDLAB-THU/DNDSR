#pragma once
#include "Cauchy/Implicit/JacobianAssemblyMap.hpp"
#include "Cauchy/Boundary/ACMBoundary.hpp"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "DNDS/Algebra/BlockMatrixStorage.hpp"
#include "Physics/RANS/PointKernels.hpp"

namespace DNDS::Cauchy::ACM
{
    template <int C, class Row>
    struct DenseBlockView
    {
        Row elements;
        bool rowMajor;
        DNDS_DEVICE_CALLABLE real &operator()(int i, int j) const { return elements[Algebra::DenseBlockEntry(i, j, C, rowMajor)]; }
    };
    template <int C, class Row>
    DNDS_DEVICE_CALLABLE auto DenseBlock(Row elements, bool rowMajor) { return DenseBlockView<C, Row>{elements, rowMajor}; }

    /// Fill the integrated, frozen pseudo-time and physical-time correction
    /// block for [u,v,w,p,scalars...]. Physical pressure has zero mass.
    /// During dual time, a primitive transported scalar q carries pseudo-mass
    /// q dp/dTau / beta², matching the continuity pseudo-mass in the Kirabo
    /// ACM formulation. Its physical derivative is still dq/dt.
    template <int C, class State, class Block>
    DNDS_DEVICE_CALLABLE void FillACMTemporalBlock(const State &state, real volume, real inversePseudoTime, real physicalInverseDt,
                                                   real alpha, real beta2, Block &&matrix)
    {
        static_assert(C >= 4 && C <= 6);
        const real pseudo = volume * inversePseudoTime, mass = volume * physicalInverseDt;
        for (int j = 0; j < C; ++j)
            for (int i = 0; i < C; ++i)
                matrix(i, j) = i == j ? pseudo + mass : 0;
        const real pressurePseudo = pseudo / beta2;
        matrix(3, 3) = pressurePseudo;
        for (int i = 0; i < 3; ++i)
            matrix(i, 3) = pressurePseudo * (1 + alpha) * state[i];
        if (physicalInverseDt > 0)
            for (int i = 4; i < C; ++i)
                matrix(i, 3) = pressurePseudo * state[i];
    }

    /// Kirabo's centered numerical linearization of the mean-state face flux.
    /// The observer composes any exterior-state or periodic mapping, so its
    /// derivative maps stored unknowns directly into the owning cell frame.
    /// Weight includes face measure and stage residual coefficient, with a
    /// positive sign because the integrated spatial residual is -div(F).
    template <int C, int Columns = C, class Evaluate, class Block>
    DNDS_DEVICE_CALLABLE NumericalStatus AddACMFluxDerivative(const std::array<real, C> &base, real weight,
                                                              const Evaluate &evaluate, Block &&matrix)
    {
        for (int j = 0; j < Columns; ++j)
        {
            const real step = 1e-7 * std::max(real(1), std::abs(base[j]));
            auto plus = base, minus = base;
            plus[j] += step;
            minus[j] -= step;
            std::array<real, C> fluxPlus{}, fluxMinus{};
            if (const auto status = evaluate(plus, fluxPlus); !status)
                return status;
            if (const auto status = evaluate(minus, fluxMinus); !status)
                return status;
            const real scale = weight / (plus[j] - minus[j]);
            for (int i = 0; i < C; ++i)
            {
                const real entry = scale * (fluxPlus[i] - fluxMinus[i]);
                if (!std::isfinite(entry))
                    return {NumericalError::InvalidState};
                matrix(i, j) += entry;
            }
        }
        return {};
    }
    /// Passive scalar columns cannot change the mechanical continuity flux.
    /// Reuse that flux, retaining the original centered perturbation and
    /// subtraction order for the scalar convection/diffusion derivatives.
    /// This is only valid for an independent, unrotated interior neighbor;
    /// boundary and self-periodic composition stays in the general observer.
    template <int C, class Normal, class LeftBlock, class RightBlock>
    DNDS_DEVICE_CALLABLE NumericalStatus AddACMScalarColumns(const Parameters &physics,
                                                             const std::array<real, C> &own,
                                                             const std::array<real, C> &remote,
                                                             const Normal &normal, real gridNormal,
                                                             real viscous, real weight,
                                                             LeftBlock &&diagonal, RightBlock &&block)
    {
        static_assert(C == 5 || C == 6);
        std::array<real, C> baseFlux{};
        NumericalFlux(physics, own, remote, normal, baseFlux, 4, gridNormal);
        const real transport = baseFlux[3] - gridNormal;
        const auto scalarFlux = [&](real left, real right)
        { return TransportedScalarFlux(transport, left, right) - viscous * (right - left); };
        for (int j = 4; j < C; ++j)
        {
            const real l = own[j], r = remote[j];
            const real dl = 1e-7 * std::max(real(1), std::abs(l)), dr = 1e-7 * std::max(real(1), std::abs(r));
            const real lp = l + dl, lm = l - dl, rp = r + dr, rm = r - dr;
            const real vl = (weight / (lp - lm)) * (scalarFlux(lp, r) - scalarFlux(lm, r));
            const real vr = (weight / (rp - rm)) * (scalarFlux(l, rp) - scalarFlux(l, rm));
            if (!std::isfinite(vl) || !std::isfinite(vr))
                return {NumericalError::InvalidState};
            diagonal(j, j) += vl;
            block(j, j) += vr;
        }
        return {};
    }
    /// First-order matrix row in stored coordinates. The rank-local state view
    /// maps logical components; offsets and canonical incidence slots identify
    /// disjoint destination blocks. CPU rows and CUDA threads share the math.
    /// Whole-cell holes get identity before state/tau/source reads; component
    /// selection remains a separate projection of active physical rows.
    /// A compact layout overrides only the state and matrix rows. Keep
    /// the common physics, frame and boundary descriptors in the request.
    template <int C, bool ScalarColumns, class Request, class Layout, class Stencil>
    DNDS_DEVICE_CALLABLE NumericalStatus AssembleRowWithLayout(const Request &request, const Layout &layout, const Stencil &stencil, index cell, const JacobianAssemblyMap &mapping)
    {
        using State = std::array<real, C>;
        const auto &metric = stencil.metric;
        const index target = mapping.Row(cell);
        if (target < 0)
            return {};
        auto diagonal = DenseBlock<C>(layout.diagonal[target], layout.offDiagonal.rowMajorBlocks);
        if (!stencil.IsActive(cell))
        {
            for (int j = 0; j < C; ++j)
                for (int i = 0; i < C; ++i)
                    diagonal(i, j) = real(i == j);
            for (index slot = 0; slot < layout.offDiagonal.BlockNumber(target); ++slot)
                for (int k = 0; k < C * C; ++k)
                    layout.offDiagonal(target, slot)[k] = 0;
            return {};
        }
        const auto read = [&](index row)
        {
            State state{};
            for (int j = 0; j < C; ++j)
                state[j] = layout.input(row, j);
            return state;
        };
        const real volume = metric.GetCellVol(cell), tau = request.tau(cell, 0);
        if (!(std::isfinite(tau) && tau >= 0 && volume > 0))
            return NumericalStatus{NumericalError::InvalidState}.At(cell);
        const auto own = read(cell);
        // The source operator placed its contributions in this zeroed row
        // (diagonal-only for centered destruction, full block for rhsQuadrature).
        std::array<real, C * C> sourceBlock{};
        if (C > 4 || request.sourcePrepared)
            for (int i = 0; i < C; ++i)
                for (int j = 0; j < C; ++j)
                    sourceBlock[i * C + j] = diagonal(i, j);
        FillACMTemporalBlock<C>(own, volume, tau, request.physicalInverseDt, request.physics.alpha, request.physics.beta2, diagonal);
        if (request.frame.moving)
        {
            const auto negativeDerivative = request.frame.NegativeSourceJacobian();
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    diagonal(i, j) += request.residualScale * volume * negativeDerivative[i + 1 + 5 * (j + 1)];
        }
        for (index slot = 0; slot < layout.offDiagonal.BlockNumber(target); ++slot)
            for (int k = 0; k < C * C; ++k)
                layout.offDiagonal(target, slot)[k] = 0;
        for (index entry = stencil.jacobianOffsets(cell, 0); entry < stencil.jacobianOffsets(cell + 1, 0); ++entry)
        {
            const auto sample = stencil.JacobianSample(cell, entry);
            const auto &bc = request.conditions[sample.zoneSlot];
            const auto wallNormal = ShiftedWall::PhysicalNormal(request.shiftedWallCenters, sample.boundaryPoint, sample.normal);
            const bool boundary = sample.other == UnInitIndex;
            if (boundary && mapping && bc.kind == BoundaryKind::Interface)
                continue;
            const real weight = request.residualScale * metric.GetFaceArea(sample.face);
            if (boundary && !request.physicalBoundary)
            {
                // Euler's non-Roe boundary approximation is a scalar spectral
                // term on the full block diagonal. It does not perturb the
                // exterior state, including the reflected wall omega.
                const real spectral = .5 * weight * (request.radius(sample.auxiliaryFace, 0) + request.radius(sample.auxiliaryFace, 1));
                for (int j = 0; j < C; ++j)
                    diagonal(j, j) += spectral;
                continue;
            }
            const auto remote = boundary ? State{} : read(sample.other);
            // Freeze the viscous spectral coefficient from aux preparation.
            // Only differential transported variables diffuse. The pressure
            // equation still participates in the complete inviscid flux.
            const real viscous = boundary && bc.kind == BoundaryKind::SlipWall ? 0 : .5 * request.radius(sample.auxiliaryFace, 1);
            real wallOmega = 0;
            if constexpr (C == 6)
                if (boundary && bc.kind == BoundaryKind::NoSlipWall)
                {
                    const real distance = request.wallMean(cell, 0);
                    if (!(distance > 0))
                        return NumericalStatus{NumericalError::InvalidState}.At(cell, sample.face);
                    wallOmega = request.physics.kinematicViscosity * Physics::RANS::kWallOmegaCoeff / sqr(distance);
                }
            const auto exterior = [&](const State &left, State &right) -> NumericalStatus
            {
                if (boundary)
                {
                    // Interface coupling freezes the interpolated exterior state for this linearization.
                    if (bc.kind == BoundaryKind::Interface)
                    {
                        if (sample.boundaryPoint < 0 || sample.boundaryPoint >= request.incoming.RowCount())
                            return {NumericalError::InvalidInput};
                        for (int j = 0; j < C; ++j)
                            right[j] = request.incoming(sample.boundaryPoint, j);
                    }
                    else if (!ACM::ExteriorAt(request.physics, bc.kind, left, bc, wallNormal, sample.ownPoint, request.frame,
                                              right, C, wallOmega))
                        return {NumericalError::UnsupportedRequest};
                }
                else if (sample.changesFrame)
                {
                    const Geom::tPoint velocity{right[0], right[1], right[2]};
                    const auto rotated = (Eigen::Map<const Geom::tGPoint>(sample.rotation.data()) * velocity).eval();
                    for (int j = 0; j < 3; ++j)
                        right[j] = rotated[j];
                }
                return {};
            };
            const real gridNormal = ACM::NormalSpeed(request.frame.GridVelocity(sample.ownPoint), sample.normal);
            const auto flux = [&](const State &left, State right, State &result) -> NumericalStatus
            {
                if (const auto status = exterior(left, right); !status)
                    return status;
                ACM::NumericalFlux(request.physics, left, right, sample.normal, result, C, gridNormal);
                for (int j = 0; j < C; ++j)
                    if (j != 3)
                        result[j] -= viscous * (right[j] - left[j]);
                // The former isotropic 2*rho*k/3 stress is absent from the ACM residual.
                return {};
            };
            const auto leftFlux = [&](const State &q, State &out)
            { return flux(q, remote, out); };
            if constexpr (ScalarColumns)
            {
                static_assert(C == 5 || C == 6);
                if (!boundary && !sample.changesFrame && sample.other != cell)
                {
                    if (sample.jacobianColumn < 0)
                        return NumericalStatus{NumericalError::InvalidInput}.At(cell, sample.face);
                    auto block = DenseBlock<C>(layout.offDiagonal(target, mapping.Slot(cell, sample.jacobianColumn)), layout.offDiagonal.rowMajorBlocks);
                    const auto rightFlux = [&](const State &q, State &out)
                    { return flux(own, q, out); };
                    if (const auto st = AddACMFluxDerivative<C, 4>(own, weight, leftFlux, diagonal); !st)
                        return st.At(cell, sample.face);
                    if (const auto st = AddACMFluxDerivative<C, 4>(remote, weight, rightFlux, block); !st)
                        return st.At(cell, sample.face);

                    if (const auto st = AddACMScalarColumns<C>(request.physics, own, remote, sample.normal,
                                                               gridNormal, viscous, weight, diagonal, block);
                        !st)
                        return st.At(cell, sample.face);
                    continue;
                }
            }
            if (const auto status = AddACMFluxDerivative<C>(own, weight, leftFlux, diagonal); !status)
                return status.At(cell, sample.face);
            if (boundary)
                continue;
            const auto rightFlux = [&](const State &q, State &out)
            { return flux(own, q, out); };
            if (sample.other == cell)
            {
                if (const auto status = AddACMFluxDerivative<C>(remote, weight, rightFlux, diagonal); !status)
                    return status.At(cell, sample.face);
            }
            else
            {
                if (sample.jacobianColumn < 0)
                    return NumericalStatus{NumericalError::InvalidInput}.At(cell, sample.face);
                auto block = DenseBlock<C>(layout.offDiagonal(target, mapping.Slot(cell, sample.jacobianColumn)), layout.offDiagonal.rowMajorBlocks);
                if (const auto status = AddACMFluxDerivative<C>(remote, weight, rightFlux, block); !status)
                    return status.At(cell, sample.face);
            }
        }
        if (C > 4 || request.sourcePrepared)
            for (int i = 0; i < C; ++i)
                for (int j = 0; j < C; ++j)
                    diagonal(i, j) += sourceBlock[i * C + j];
        for (int j = 0; j < C; ++j)
            for (int i = 0; i < C; ++i)
                if (!request.active[i] || !request.active[j])
                {
                    diagonal(i, j) = real(i == j);
                    for (index slot = 0; slot < layout.offDiagonal.BlockNumber(target); ++slot)
                        layout.offDiagonal.Element(target, slot, i, j) = 0;
                }
        for (int j = 0; j < C * C; ++j)
            if (!std::isfinite(layout.diagonal(target, j)))
                return NumericalStatus{NumericalError::InvalidState}.At(cell);
        return {};
    }

    template <int C, bool ScalarColumns = false, class Request, class Stencil>
    DNDS_HD_INLINE NumericalStatus AssembleRow(const Request &request, const Stencil &stencil, index cell, const JacobianAssemblyMap &mapping = {})
    {
        return AssembleRowWithLayout<C, ScalarColumns>(request, request, stencil, cell, mapping);
    }
}
