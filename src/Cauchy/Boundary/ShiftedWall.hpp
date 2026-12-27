#pragma once

#include "DNDS/Core/DeviceMacros.hpp"
#include "DNDS/Core/Types.hpp"
#include <array>
#include <cmath>

namespace DNDS::Cauchy
{
    /// Immutable face-site record in boundary point order. Basis is physical
    /// displacement for direct P1 or the owner's mean-free modes at B.
    /// A negative law marks an ordinary boundary in the same table.
    struct ShiftedWall
    {
        static constexpr int Law = 0, Gamma = 1, RT = 2, Normal = 3, Basis = 6;
        static constexpr int Fraction = Basis + 19, Model = Fraction + 1, Width = Model + 4;
        static constexpr int NoSlip = 0, Isothermal = 1, Slip = 2;

        using State = std::array<real, 5>;

        /// A frozen mean-state wall closure uses the physical normal at B;
        /// its flux is still integrated on the numerical Cartesian face.
        template <class Rows, class NormalType>
        DNDS_DEVICE_CALLABLE static std::array<real, 3> PhysicalNormal(const Rows &rows, index point, const NormalType &normal)
        {
            std::array<real, 3> result{normal[0], normal[1], normal[2]};
            if (point >= 0 && point < rows.RowCount() && rows.Width() == Width && rows(point, Law) >= 0)
                for (int d = 0; d < 3; ++d)
                    result[d] = rows(point, Normal + d);
            return result;
        }

        /// Project physical shear and heat directly (traction distribution A).
        /// For Cartesian outward m and physical unit normal n into the fluid,
        /// keep the resolved n dot (tau m) and its work. On the modeled share
        /// we omit P tau P m, P = I - n n^T. At a smooth stationary no-slip
        /// wall with Stokes' hypothesis this is -tau_nn P m / 2. It can be
        /// locally important in compressive flow on oblique stair steps.
        /// For constant stress it cancels only with discrete vector-area
        /// balance. Conserving integrated physical loads alone does not imply
        /// that balance. The caller subtracts diffusion from the outward flux.
        template <class Site>
        DNDS_DEVICE_CALLABLE static void ReplaceShearHeat(const Site &site, const State &face, State &diffusion)
        {
            const real fraction = site[Fraction];
            if (!(fraction > 0))
                return;
            real normal = 0, work = 0;
            for (int d = 0; d < 3; ++d)
            {
                normal += diffusion[1 + d] * site[Normal + d];
                work += face[1 + d] / face[0] * site[Normal + d];
            }
            // Model entries already include physical-to-Cartesian area weights.
            // Do not project again or add a tangent-plane stress here.
            for (int d = 0; d < 3; ++d)
                diffusion[1 + d] -= fraction * (diffusion[1 + d] - normal * site[Normal + d]) + site[Model + d];
            diffusion[4] -= fraction * (diffusion[4] - normal * work) + site[Model + 3];
        }

        DNDS_DEVICE_CALLABLE static real Pressure(const State &u, real gamma)
        {
            if (!(u[0] > 0))
                return -1;
            return (gamma - 1) * (u[4] - .5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0]);
        }

        /// Remove the physical normal component of the temperature gradient.
        /// Only the energy derivative changes, by rho*cv*dT. The retained
        /// tangential heat flux can cross the surrogate Cartesian face.
        template <class Site>
        DNDS_DEVICE_CALLABLE static void Insulate(const Site &site, const std::array<real, 3> &temperature,
                                                  real densityCv, std::array<real, 3> &energy)
        {
            real normal = 0;
            for (int i = 0; i < 3; ++i)
                normal += site[Normal + i] * temperature[i];
            for (int i = 0; i < 3; ++i)
                energy[i] -= densityCv * normal * site[Normal + i];
        }

        // The face sample is both input and output. All velocity shifts are
        // primitive. The convective exterior is reflected about the target,
        // whereas the viscous penalty uses the shifted trace itself.
        template <bool Constant = false, class Site>
        DNDS_DEVICE_CALLABLE static bool Apply(const Site &site, const State &wall, State &face, bool exterior)
        {
            const bool gas = site[Gamma] > 0;
            const int offset = int(gas);
            const real pressure = gas ? Pressure(face, site[Gamma]) : 0;
            const real wallPressure = Constant ? pressure : gas ? Pressure(wall, site[Gamma])
                                                                : 0;
            if (gas && (!(pressure > 0) || !(wallPressure > 0)))
                return false;
            const real density = gas ? face[0] : 1;
            real shifted = density;
            if (int(site[Law]) == Isothermal)
            {
                const real rt = Constant ? site[RT] : pressure / density + site[RT] - wallPressure / wall[0];
                if (!(rt > 0))
                    return false;
                shifted = pressure / rt;
            }
            real normalSpeed = 0;
            for (int a = 0; a < 3; ++a)
                normalSpeed += site[Normal + a] * wall[offset + a];
            real speed2 = 0;
            for (int a = 0; a < 3; ++a)
            {
                const real constrained = int(site[Law]) == Slip ? normalSpeed * site[Normal + a] : wall[offset + a];
                const real u = face[offset + a] / density - (exterior ? 2 : 1) * constrained / (gas ? wall[0] : 1);
                if (!std::isfinite(u))
                    return false;
                face[offset + a] = shifted * u;
                speed2 += u * u;
            }
            if (gas)
            {
                face[0] = shifted;
                face[4] = pressure / (site[Gamma] - 1) + .5 * shifted * speed2;
                return std::isfinite(face[4]) && shifted > 0;
            }
            return std::isfinite(face[3]);
        }

        /// Mean eigenvalues and the low-order flux require the same constant
        /// polynomial at F and B. Mixing the mean with reconstructed P(B)
        /// changes the wave speeds even when the face traces agree.
        template <class Site>
        DNDS_DEVICE_CALLABLE static bool ApplyMean(const Site &site, State &mean, bool exterior)
        {
            const State wall = mean;
            return Apply<true>(site, wall, mean, exterior);
        }
    };
}
