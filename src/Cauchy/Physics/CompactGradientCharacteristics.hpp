#pragma once
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"

namespace DNDS::Cauchy
{
    /** Perfect-gas five-wave action without stored transformation matrices.
     * The 20 scalars are u[3], n[3], t[3], s[3], q, H, a, 1/a,
     * (gamma-1)/a^2, u.n, u.t and u.s. t is unitOrthogonal(n), s=n cross t.
     * a==0 denotes the producer's componentwise fallback. The producer
     * validates physical inputs and coefficient finiteness; its inverse
     * identity-residual fallback is separately opt-in for both dense and
     * compact consumers. Neither dense table is retained by a
     * gradient-only consumer. RANS components are not waves.
     * Both backends use these operations, including the same accumulation
     * order. Regrouping the dense algebra can change roundoff near zero waves.
     */
    struct CompactGradientCharacteristics
    {
        static constexpr int Width = 20;
        real value[Width]{};
        // Keep the opt-in dense diagnostic out of the default CUDA consumer's
        // register live range. Its arithmetic and fallback remain unchanged.
        DNDS_DEVICE_CALLABLE
#ifdef __CUDACC__
        __noinline__
#endif
            static NumericalResult<CompactGradientCharacteristics>
            TryPrepareChecked(
                const PerfectGas &gas, const FlowState &left, const FlowState &right, const Vector3 &faceNormal) noexcept
        {
            const auto checked = TryPerfectGasCharacteristics(gas, left, right, faceNormal, true);
            if (!checked)
                return checked.status;
            return Prepare(faceNormal, checked.value);
        }
        /** Prepare the compact tuple directly from a canonical face pair.
         * No dense matrices are formed in the default path. The caller keeps
         * the face normal and both means in the same frame, including periodic
         * rotations, and may share this tuple across directions and waves.
         * Invalid inputs return failure; non-finite transformation coefficients
         * select the zero-sound-speed componentwise fallback. Only the opt-in
         * LR/RL check materializes the historical dense basis locally.
         */
        DNDS_DEVICE_CALLABLE static NumericalResult<CompactGradientCharacteristics> TryPrepare(
            const PerfectGas &gas, const FlowState &left, const FlowState &right,
            const Vector3 &faceNormal, bool checkInverse = false) noexcept
        {
            if (checkInverse)
                return TryPrepareChecked(gas, left, right, faceNormal);
            if (!gas.Admissible(left) || !gas.Admissible(right))
                return NumericalStatus{NumericalError::InvalidState, 1};
            const Eigen::Vector3d normal{faceNormal[0], faceNormal[1], faceNormal[2]};
            if (!normal.allFinite() || std::abs(normal.squaredNorm() - 1) > 1e-10)
                return NumericalStatus{NumericalError::InvalidInput, 2};
            // Keep the dense producer's Roe averaging and tangent convention.
            const real rl = std::sqrt(left[0]), rr = std::sqrt(right[0]);
            Eigen::Vector3d velocity;
            for (int d = 0; d < 3; ++d)
                velocity[d] = (left[1 + d] / rl + right[1 + d] / rr) / (rl + rr);
            const real enthalpy = ((left[4] + gas.Pressure(left)) / rl + (right[4] + gas.Pressure(right)) / rr) / (rl + rr);
            const real kinetic = .5 * velocity.squaredNorm(), beta = gas.gamma - 1;
            const real soundSquared = beta * (enthalpy - kinetic);
            if (!velocity.allFinite() || !std::isfinite(enthalpy) || !std::isfinite(kinetic) ||
                !(std::isfinite(soundSquared) && soundSquared > 0) || !(std::isfinite(beta) && beta > 0))
                return NumericalStatus{NumericalError::InvalidState, 3};
            const real sound = std::sqrt(soundSquared), un = velocity.dot(normal);
            const Eigen::Vector3d tangent = normal.unitOrthogonal(), second = normal.cross(tangent);
            CompactGradientCharacteristics result;
            for (int d = 0; d < 3; ++d)
            {
                result.value[d] = velocity[d];
                result.value[3 + d] = normal[d];
                result.value[6 + d] = tangent[d];
                result.value[9 + d] = second[d];
            }
            result.value[12] = kinetic;
            result.value[13] = enthalpy;
            result.value[14] = sound;
            result.value[15] = 1. / sound;
            result.value[16] = beta / soundSquared;
            result.value[17] = un;
            result.value[18] = velocity.dot(tangent);
            result.value[19] = velocity.dot(second);

            bool finite = true;
            for (int j = 0; j < Width; ++j)
                finite &= std::isfinite(result.value[j]);
            // The tuple alone need not bound the acoustic combinations. Check
            // their independent coefficients without constructing 50 entries.
            const real densityPressure = (beta * kinetic) / soundSquared;
            const real densityAcoustic = -un / sound;
            finite &= std::isfinite(1 - densityPressure) &&
                      std::isfinite(densityPressure + densityAcoustic) && std::isfinite(densityPressure - densityAcoustic) &&
                      std::isfinite(enthalpy + sound * un) && std::isfinite(enthalpy - sound * un);
            for (int d = 0; d < 3; ++d)
            {
                const real pressure = (-beta * velocity[d]) / soundSquared, acoustic = normal[d] / sound;
                finite &= std::isfinite(pressure) && std::isfinite(pressure + acoustic) && std::isfinite(pressure - acoustic) &&
                          std::isfinite(velocity[d] + sound * normal[d]) && std::isfinite(velocity[d] - sound * normal[d]);
            }
            return finite ? result : CompactGradientCharacteristics{};
        }
        DNDS_DEVICE_CALLABLE static CompactGradientCharacteristics Prepare(
            const Vector3 &normal, const FlowCharacteristics &checked) noexcept
        {
            CompactGradientCharacteristics result;
            if (checked.componentwiseFallback)
                return result;
            // Reuse the checked producer's Roe state and tangent basis. Do not
            // repeat EOS calls, square roots, dot products or tangent setup.
            for (int d = 0; d < 3; ++d)
            {
                result.value[d] = checked.velocity[d];
                result.value[3 + d] = normal[d];
                result.value[6 + d] = checked.inverse[6 + d];
                result.value[9 + d] = checked.inverse[11 + d];
            }
            result.value[12] = checked.inverse[4];
            result.value[13] = checked.enthalpy;
            result.value[14] = checked.soundSpeed;
            result.value[15] = 1. / checked.soundSpeed;
            result.value[16] = std::abs(checked.forward[20]);
            result.value[17] = checked.normalVelocity;
            result.value[18] = checked.inverse[9];
            result.value[19] = checked.inverse[14];
            return result;
        }
        DNDS_DEVICE_CALLABLE void Forward(const real *v, real *waves) const noexcept
        {
            if (value[14] == 0)
            {
                for (int j = 0; j < 5; ++j)
                    waves[j] = v[j];
                return;
            }
            const real pressure = value[16] * (v[4] - (value[0] * v[1] + value[1] * v[2] + value[2] * v[3]) + value[12] * v[0]);
            const real acoustic = ((value[3] * v[1] + value[4] * v[2] + value[5] * v[3]) - value[17] * v[0]) * value[15];
            waves[0] = v[0] - pressure;
            waves[1] = (value[6] * v[1] + value[7] * v[2] + value[8] * v[3]) - value[18] * v[0];
            waves[2] = (value[9] * v[1] + value[10] * v[2] + value[11] * v[3]) - value[19] * v[0];
            waves[3] = .5 * (pressure + acoustic);
            waves[4] = .5 * (pressure - acoustic);
        }
        DNDS_DEVICE_CALLABLE void Inverse(const real *waves, real *v) const noexcept
        {
            if (value[14] == 0)
            {
                for (int j = 0; j < 5; ++j)
                    v[j] = waves[j];
                return;
            }
            const real acoustic = waves[3] + waves[4], difference = waves[3] - waves[4];
            v[0] = waves[0] + acoustic;
            for (int d = 0; d < 3; ++d)
                v[d + 1] = value[d] * v[0] + value[6 + d] * waves[1] + value[9 + d] * waves[2] + value[14] * value[3 + d] * difference;
            v[4] = value[12] * waves[0] + value[18] * waves[1] + value[19] * waves[2] + value[13] * acoustic + value[14] * value[17] * difference;
        }
    };
}
