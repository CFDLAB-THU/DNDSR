#pragma once

#include "Cauchy/Physics/PerfectGas.hpp"
#include "Cauchy/Riemann/RiemannFlux.hpp"
#include <limits>
#include <type_traits>

namespace DNDS::Cauchy
{
    /// Value owner for optional model-prepared data. Input() creates borrowed
    /// pointers after this owner reaches its final location; copies/moves never
    /// leave embedded pointers referring to an old stack object.
    template <class Scalar>
    struct PreparedRiemannDataT
    {
        Riemann::AcousticStateT<Scalar> leftMean, rightMean;
        Riemann::RoeDataT<Scalar> roe;
        Riemann::WaveBoundsT<Scalar> outerWaves;
        Riemann::AUSMDataT<Scalar> ausm;
        Riemann::Requirements required;
        DNDS_DEVICE_CALLABLE Riemann::FluxInputT<Scalar> Input(Riemann::AcousticStateT<Scalar> left, Riemann::AcousticStateT<Scalar> right,
                                                               Vector3T<Scalar> normal, Vector3T<Scalar> gridVelocity = {}) const
        {
            return {left, right, normal, gridVelocity, required.meanStates ? &leftMean : nullptr, required.meanStates ? &rightMean : nullptr,
                    required.roe ? &roe : nullptr, required.outerWaveBounds ? &outerWaves : nullptr, required.ausmFaceSpeed ? &ausm : nullptr};
        }
    };
    using PreparedRiemannData = PreparedRiemannDataT<real>;

    /// Einfeldt bounds from the two face states and the perfect-gas Roe
    /// average. Compute its sound speed without subtracting kinetic energy
    /// from total enthalpy at high Mach number.
    template <class Scalar>
    DNDS_DEVICE_CALLABLE inline Riemann::WaveBoundsT<Scalar> PerfectGasHLLEBounds(
        Scalar gamma, const Riemann::AcousticStateT<Scalar> &left, const Riemann::AcousticStateT<Scalar> &right,
        const Vector3T<Scalar> &normal, const Vector3T<Scalar> &gridVelocity) noexcept
    {
        const auto &l = left.flow.conservative, &r = right.flow.conservative;
        const Scalar rootL = DNDS::Math::ScalarSqrt(l[0]), rootR = DNDS::Math::ScalarSqrt(r[0]);
        const Scalar wL = rootL / (rootL + rootR), wR = rootR / (rootL + rootR);
        Scalar unL = 0, unR = 0, deltaV2 = 0;
        for (int d = 0; d < 3; ++d)
        {
            const Scalar vL = l[d + 1] / l[0], vR = r[d + 1] / r[0];
            unL += (vL - gridVelocity[d]) * normal[d];
            unR += (vR - gridVelocity[d]) * normal[d];
            deltaV2 += DNDS::Math::ScalarSquare(vR - vL);
        }
        const Scalar uRoe = wL * unL + wR * unR;
        const Scalar aRoe = DNDS::Math::ScalarSqrt(wL * DNDS::Math::ScalarSquare(left.soundSpeed) +
                                                   wR * DNDS::Math::ScalarSquare(right.soundSpeed) +
                                                   Scalar(.5) * (gamma - 1) * wL * wR * deltaV2);
        return {DNDS::Math::ScalarMin(unL - left.soundSpeed, uRoe - aRoe),
                DNDS::Math::ScalarMax(unR + right.soundSpeed, uRoe + aRoe)};
    }

    namespace Detail
    {
        template <class Scalar, bool ReuseReciprocal>
        DNDS_DEVICE_CALLABLE inline PreparedRiemannDataT<Scalar> PreparePerfectGasRiemannWithQuotients(
            const PerfectGasT<Scalar> &gas, Riemann::Solver solver,
            const Riemann::AcousticStateT<Scalar> &left, const Riemann::AcousticStateT<Scalar> &right,
            const Riemann::AcousticStateT<Scalar> &leftMeanData, const Riemann::AcousticStateT<Scalar> &rightMeanData,
            const Vector3T<Scalar> &normal, const Vector3T<Scalar> &gridVelocity = {}) noexcept
        {
            bool safe = true;
            const auto inverse = [&](Scalar denominator)
            {
                if constexpr (ReuseReciprocal)
                {
                    const bool normal = DNDS::Math::ScalarFinite(denominator) &&
                                        DNDS::Math::ScalarAbs(denominator) >= std::numeric_limits<Scalar>::min();
                    if (!normal)
                    {
                        safe = false;
                        return Scalar(0);
                    }
                    const Scalar value = Scalar(1) / denominator;
                    safe = safe && DNDS::Math::ScalarFinite(value) &&
                           DNDS::Math::ScalarAbs(value) >= std::numeric_limits<Scalar>::min();
                    return value;
                }
                else
                    return Scalar(0);
            };
            const auto quotient = [&](Scalar numerator, Scalar denominator, Scalar reciprocal)
            {
                if constexpr (ReuseReciprocal)
                {
                    const Scalar value = numerator * reciprocal;
                    safe = safe && DNDS::Math::ScalarFinite(value) &&
                           (numerator == 0 || (DNDS::Math::ScalarFinite(numerator) &&
                                               DNDS::Math::ScalarAbs(numerator) >= std::numeric_limits<Scalar>::min() &&
                                               DNDS::Math::ScalarAbs(value) >= std::numeric_limits<Scalar>::min()));
                    return value;
                }
                else
                    return numerator / denominator;
            };
            PreparedRiemannDataT<Scalar> data{};
            data.required = Riemann::RequiredInputs(solver);
            if (solver == Riemann::Solver::HLLE)
                data.outerWaves = PerfectGasHLLEBounds(gas.gamma, left, right, normal, gridVelocity);
            if (!data.required.meanStates)
                return data;
            data.leftMean = leftMeanData;
            data.rightMean = rightMeanData;
            const auto &leftMean = leftMeanData.flow.conservative, &rightMean = rightMeanData.flow.conservative;
            const auto velocity = [&](const FlowStateT<Scalar> &state, Scalar inverseDensity)
            { Vector3T<Scalar> value; for (int d=0;d<3;++d) value[d]=quotient(state[1+d],state[0],inverseDensity); return value; };
            const auto dot = [](const Vector3T<Scalar> &a, const Vector3T<Scalar> &b)
            { Scalar sum=0; for(int d=0;d<3;++d) sum+=a[d]*b[d];return sum; };
            if (data.required.roe)
            {
                const Scalar rootL = DNDS::Math::ScalarSqrt(leftMean[0]), rootR = DNDS::Math::ScalarSqrt(rightMean[0]), sum = rootL + rootR;
                const Scalar inverseSum = inverse(sum);
                auto &roe = data.roe;
                const Scalar invL = inverse(leftMean[0]), invR = inverse(rightMean[0]);
                const auto vL = velocity(leftMean, invL), vR = velocity(rightMean, invR);
                for (int d = 0; d < 3; ++d)
                    roe.velocity[d] = quotient(rootL * vL[d] + rootR * vR[d], sum, inverseSum);
                const Scalar hL = quotient(leftMean[4] + data.leftMean.flow.pressure, leftMean[0], invL), hR = quotient(rightMean[4] + data.rightMean.flow.pressure, rightMean[0], invR);
                roe.enthalpy = quotient(rootL * hL + rootR * hR, sum, inverseSum);
                const Scalar speedSquared = dot(roe.velocity, roe.velocity), denominator = roe.enthalpy - Scalar(.5) * speedSquared;
                roe.soundSpeed = DNDS::Math::ScalarSqrt((gas.gamma - 1) * denominator);
                roe.contactEnergy = Scalar(.5) * speedSquared;
                const Scalar inverseDenominator = inverse(denominator);
                roe.contactProjection = {quotient(roe.enthalpy - speedSquared, denominator, inverseDenominator), quotient(roe.velocity[0], denominator, inverseDenominator), quotient(roe.velocity[1], denominator, inverseDenominator), quotient(roe.velocity[2], denominator, inverseDenominator), quotient(Scalar(-1), denominator, inverseDenominator)};
                if constexpr (ReuseReciprocal)
                    safe = safe && DNDS::Math::ScalarFinite(roe.soundSpeed);
            }
            if (solver == Riemann::Solver::HLLC)
            {
                const Scalar invL = inverse(leftMean[0]), invR = inverse(rightMean[0]);
                const auto vL = velocity(leftMean, invL), vR = velocity(rightMean, invR);
                const Scalar unL = dot(vL, normal) - dot(gridVelocity, normal), unR = dot(vR, normal) - dot(gridVelocity, normal);
                const Scalar rho = DNDS::Math::ScalarSqrt(leftMean[0] * rightMean[0]);
                const Scalar star = DNDS::Math::ScalarMax(Scalar(0), Scalar(.5) * (data.leftMean.flow.pressure + data.rightMean.flow.pressure) + Scalar(.5) * (unL - unR) * rho * data.roe.soundSpeed);
                const auto shock = [&](Scalar pressure)
                { return star <= pressure ? Scalar(1) : DNDS::Math::ScalarSqrt(1 + (gas.gamma + 1) / (2 * gas.gamma) * (star / pressure - 1)); };
                data.outerWaves = {unL - data.leftMean.soundSpeed * shock(data.leftMean.flow.pressure), unR + data.rightMean.soundSpeed * shock(data.rightMean.flow.pressure)};
            }
            if (data.required.ausmFaceSpeed)
            {
                const Scalar invL = inverse(left.flow.conservative[0]), invR = inverse(right.flow.conservative[0]);
                auto vL = velocity(left.flow.conservative, invL), vR = velocity(right.flow.conservative, invR);
                for (int d = 0; d < 3; ++d)
                {
                    vL[d] -= gridVelocity[d];
                    vR[d] -= gridVelocity[d];
                }
                const Scalar unL = dot(vL, normal), unR = dot(vR, normal), factor = 2 * (gas.gamma - 1) / (gas.gamma + 1);
                const Scalar hL = quotient(gas.gamma / (gas.gamma - 1) * left.flow.pressure, left.flow.conservative[0], invL), hR = quotient(gas.gamma / (gas.gamma - 1) * right.flow.pressure, right.flow.conservative[0], invR);
                if (solver == Riemann::Solver::AUSMPWPlus)
                {
                    const Scalar aSquared = Scalar(.5) * factor * (hL + Scalar(.5) * unL * unL + hR + Scalar(.5) * unR * unR);
                    data.ausm.faceSoundSpeed = aSquared / DNDS::Math::ScalarMax(DNDS::Math::ScalarSqrt(aSquared), unL + unR >= 0 ? DNDS::Math::ScalarAbs(unL) : DNDS::Math::ScalarAbs(unR));
                }
                else
                {
                    const Scalar aLSquared = factor * (hL + Scalar(.5) * dot(vL, vL)), aRSquared = factor * (hR + Scalar(.5) * dot(vR, vR));
                    data.ausm.faceSoundSpeed = DNDS::Math::ScalarMin(aLSquared / DNDS::Math::ScalarMax(DNDS::Math::ScalarSqrt(aLSquared), unL), aRSquared / DNDS::Math::ScalarMax(DNDS::Math::ScalarSqrt(aRSquared), -unR));
                }
            }
            if constexpr (ReuseReciprocal)
                if (!safe || (data.required.ausmFaceSpeed && !DNDS::Math::ScalarFinite(data.ausm.faceSoundSpeed)))
                    return PreparePerfectGasRiemannWithQuotients<Scalar, false>(gas, solver, left, right, leftMeanData, rightMeanData, normal, gridVelocity);
            return data;
        }
    }

    /** @brief Perfect-gas Roe, shock and AUSM physical input producer.
     * @details Host/device shared arithmetic. Inputs are already admissible,
     * in code units and one common Cartesian frame. This is the physics side
     * of the gas-agnostic Riemann boundary: it supplies enthalpy, wave estimates
     * and the acoustic scale, without allocating or acquiring any service.
     * Native FP64 CUDA arithmetic reuses unchanged density/Roe reciprocals;
     * normal values can differ from direct division by roundoff. Unsafe ranges
     * replay the complete direct-quotient preparation. CPU and other device
     * scalar formats retain direct division. This is not approximate fast math.
     * Keep the returned owner alive while its Input() view is consumed.
     */
    template <class Scalar>
    DNDS_DEVICE_CALLABLE inline PreparedRiemannDataT<Scalar> PreparePerfectGasRiemann(
        const PerfectGasT<Scalar> &gas, Riemann::Solver solver,
        const Riemann::AcousticStateT<Scalar> &left, const Riemann::AcousticStateT<Scalar> &right,
        const Riemann::AcousticStateT<Scalar> &leftMeanData, const Riemann::AcousticStateT<Scalar> &rightMeanData,
        const Vector3T<Scalar> &normal, const Vector3T<Scalar> &gridVelocity = {}) noexcept
    {
#if defined(__CUDA_ARCH__)
        constexpr bool reuseReciprocal = std::is_same_v<Scalar, double>;
#else
        constexpr bool reuseReciprocal = false;
#endif
        return Detail::PreparePerfectGasRiemannWithQuotients<Scalar, reuseReciprocal>(
            gas, solver, left, right, leftMeanData, rightMeanData, normal, gridVelocity);
    }

}
