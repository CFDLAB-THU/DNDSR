/** @file RANSModels.hpp
 *  @brief RANS two-equation turbulence model implementations for the DNDSR CFD solver.
 *
 *  Provides template functions for computing eddy viscosity, viscous fluxes, and
 *  source terms for several widely-used RANS turbulence closures:
 *
 *  - **Realizable k-epsilon** (Shih et al.) with f_mu damping and realizability constraint.
 *  - **k-omega SST** (Menter) with F1/F2 blending, cross-diffusion, and DES/DDES/IDDES support.
 *  - **k-omega Wilcox** (1988 / 2006 variants) with stress limiter and f_beta correction.
 *  - **Spalart-Allmaras** (SA) one-equation model with optional rotation correction,
 *    negative-nuTilde extension, and DES/DDES/IDDES/WMLES length-scale modification.
 *
 *  All functions are templated on spatial dimension @c dim and accept Eigen-compatible
 *  expression types for the conservative state vector @c UMeanXy and the gradient tensor
 *  @c DiffUxy (dim × nVars).  The convention for variable layout is:
 *  - Indices 0..dim: density and momentum components.
 *  - Index @c I4 = dim+1: total energy.
 *  - Index @c I4+1: first RANS variable (k or nuTilde).
 *  - Index @c I4+2: second RANS variable (epsilon or omega), where applicable.
 *
 *  Compile-time macros control model variants and limiters; see definitions below.
 *
 *  Kernels depend only on DNDS math/configuration facilities. Legacy Euler
 *  includes forward here; mesh ownership and solver scheduling stay outside.
 *
 *  SA and k-omega numerical templates are shared host/device implementations.
 *  Use fixed segment/block expressions here, never Eigen::seq: the installed
 *  Eigen sequence factory is host-only. Even an unused sequence declaration
 *  in a host/device helper can terminate a CUDA thread without a runtime error.
 *  The optional @c Diagnose template parameter preserves historical fatal
 *  diagnostics by default. Status-returning PointKernels.hpp adapters disable
 *  that policy and inspect the result explicitly; disabling it without checking
 *  outputs is not a supported error policy. Device fatal diagnostics trap but
 *  do not use host iostreams. Runtime model names/config ownership stay on CPU.
 */
#pragma once

#include "DNDS/Core/Defines.hpp"
#include "DNDS/Config/ConfigParam.hpp"
#include <type_traits>
#include <utility>

/** @brief When set to 1, cap turbulent viscosity at 1e5 * mu_laminar for k-epsilon. */
#define KE_LIMIT_MUT 1

/** @brief Select Wilcox k-omega model version: 0 = original 1988, 1 = 2006 with stress limiter, 2 = simplified. */
#define KW_WILCOX_VER 1
/** @brief When set to 1, enable production limiters for Wilcox k-omega (CFL3D-style capping). */
#define KW_WILCOX_PROD_LIMITS 1
/** @brief When set to 1, cap turbulent viscosity at 1e5 * mu_laminar for Wilcox k-omega. */
#define KW_WILCOX_LIMIT_MUT 1

/** @brief RANS turbulence model functions (eddy viscosity, viscous flux, source terms). */
namespace DNDS::Physics::RANS
{
    enum class SAHybridMode
    {
        Unknown = -1,
        DDES = 0,
        IDDES = 1,
        WMLES = 2,
        DES97 = 3
    };

    enum class SADensityCorrection
    {
        Unknown = -1,
        None,
        CatrisAupoixCons
    };

    DNDS_DEVICE_CALLABLE inline bool UseSACatrisAupoix(SADensityCorrection correction, real saState) noexcept
    {
        // Retain the existing recovery equations for negative SA iterates.
        return correction == SADensityCorrection::CatrisAupoixCons && saState >= 0;
    }

    /** @brief Spalart-Allmaras kernel configuration. */
    struct SAConfig
    {
        real productionLimit = 1e5; ///< Upper multiplier in P <= productionLimit * |D|.
        bool useFt2 = true;         ///< Include ft2 in the nonnegative SA branch and DES psi; false selects SA-noft2 there. The SA-neg recovery branch is unchanged.

        DNDS_DECLARE_CONFIG(SAConfig)
        {
            DNDS_FIELD(productionLimit, "SA production-to-destruction limit multiplier",
                       DNDS::Config::range(0.0));
            DNDS_FIELD(useFt2, "Include ft2 in nonnegative SA production, destruction and DES psi; false selects SA-noft2 on that branch while retaining SA-neg negative-state recovery");
        }
    };

    DNDS_DEVICE_CALLABLE inline real SADESDenominator(real d, real gradUNorm)
    {
        return sqr(0.41 * d) * std::max(smallReal, gradUNorm);
    }

    DNDS_DEVICE_CALLABLE inline real SAIDDESShield(real alpha, real rdt, SAHybridMode mode)
    {
        const real fB = std::min(2 * std::exp(-9 * sqr(alpha)), 1.0);
        return mode == SAHybridMode::WMLES ? fB : std::max(fB, std::tanh(cube(8 * rdt)));
    }

    DNDS_DEVICE_CALLABLE inline real SADDESShield(real rd)
    {
        return std::tanh(cube(8 * rd));
    }

    /**
     * @brief SA hybrid length with C_DES applied after constructing the grid scale.
     *
     * Modes preserve the historical selectors: 0=DDES, 1=IDDES, 2=WMLES;
     * 3 adds original DES97 (no shielding or psi). For every mode, C_DES > 100
     * selects pure RANS, including the effectively infinite default coefficient.
     * DDES uses hMax; IDDES/WMLES use Shur et al. (2008), Eq. (4), with
     * Cw=0.15. hWallNormal is the local wall-normal cell spacing, not wall
     * distance. Its default zero explicitly omits that term when unavailable.
     * psi is the SA low-Re correction, evaluated using the selected ft2 policy.
     */
    DNDS_DEVICE_CALLABLE inline real GetLength_SA_DES(real d, real hMax, real cDES, SAHybridMode desMode,
                                                      real nuTur, real nuLam, real gradUNorm, real psi,
                                                      real hWallNormal = 0)
    {
        DNDS_HD_assert(desMode >= SAHybridMode::DDES && desMode <= SAHybridMode::DES97);
        if (cDES > 100)
            return d;
        DNDS_HD_assert(cDES > 0 && hMax > 0 && d > 0 && hWallNormal >= 0);
        if (desMode == SAHybridMode::DES97)
            return std::min(d, cDES * hMax);

        const real denominator = SADESDenominator(d, gradUNorm);
        if (desMode == SAHybridMode::DDES)
        {
            const real rd = (nuTur + nuLam) / denominator;
            const real shield = SADDESShield(rd);
            // Equivalent to d-fd*max(0,d-lLES), without cancellation when
            // fd=1 and a wall-free cell has d much larger than its LES scale.
            return shield * d + (1 - shield) * std::min(d, cDES * hMax * psi);
        }

        const real delta = std::min(std::max(std::max(0.15 * d, 0.15 * hMax), hWallNormal), hMax);
        const real lLES = cDES * delta * psi;
        const real alpha = 0.25 - d / hMax;
        const real rdt = nuTur / denominator;
        const real rdl = nuLam / denominator;
        const real ft = std::tanh(cube(sqr(1.63) * rdt));
        const real fl = std::tanh(std::pow(sqr(3.55) * rdl, 10));
        const real fe1 = 2 * std::exp(-(alpha >= 0 ? 11.09 : 9.0) * sqr(alpha));
        const real fe = std::max(fe1 - 1, 0.0) * psi * (1 - std::max(ft, fl));
        const real fdTilde = SAIDDESShield(alpha, rdt, desMode);
        return std::max(fdTilde * (1 + fe) * d + (1 - fdTilde) * lLES, lLES * smallReal);
    }

    DNDS_DEVICE_CALLABLE inline real GetLength_SA_DES(real d, real hMax, real cDES, int mode,
                                                      real nuTur, real nuLam, real gradUNorm, real psi, real hWallNormal = 0)
    {
        return GetLength_SA_DES(d, hMax, cDES, static_cast<SAHybridMode>(mode), nuTur, nuLam, gradUNorm, psi, hWallNormal);
    }

    /** @brief Wilcox k-omega kernel configuration. */
    struct KOmegaConfig
    {
        real turbulentViscosityLimit = 1e5; ///< Upper multiplier in mu_t <= limit * mu.
        real productionLimit = 20;          ///< Upper multiplier in Pk <= limit * betaStar * rho*k*omega.

        DNDS_DECLARE_CONFIG(KOmegaConfig)
        {
            DNDS_FIELD(turbulentViscosityLimit, "Wilcox k-omega turbulent-viscosity limit multiplier",
                       DNDS::Config::range(0.0));
            DNDS_FIELD(productionLimit, "Wilcox k-omega production limit multiplier",
                       DNDS::Config::range(0.0));
        }
    };

    /// Mean-flow stress convention used to form the SST-2003 production.
    enum class SSTProduction
    {
        FullStress,
        StrainSquared
    };

    /** @brief Menter k-omega SST kernel configuration. */
    struct KOmegaSSTConfig
    {
        real turbulentViscosityLimit = 1e5;   ///< Upper multiplier in mu_t <= limit * mu.
        real productionLimit = 10;            ///< Both equations use Pk <= limit * betaStar * rho*k*omega.
        bool implicitAdditionalSinks = false; ///< Include stabilizing frozen-coefficient production/cross-diffusion derivatives; RHS unchanged.

        DNDS_DECLARE_CONFIG(KOmegaSSTConfig)
        {
            DNDS_FIELD(turbulentViscosityLimit, "SST turbulent-viscosity limit multiplier",
                       DNDS::Config::range(0.0));
            DNDS_FIELD(productionLimit, "SST production limit multiplier",
                       DNDS::Config::range(0.0));
            DNDS_FIELD(implicitAdditionalSinks, "Add nonnegative frozen-coefficient SST source sink derivatives to the implicit diagonal; does not change the RHS");
        }
    };

    enum class SSTHybridMode
    {
        Unknown,
        F2Shielded,
        IDDES,
        WMLES
    };

    /// RANS fraction in the simplified SST-IDDES length (Gritskevich et al.,
    /// 2012, Appendix 2, Eq. 10). sqrt((S² + Omega²)/2) is ||grad u||_F.
    DNDS_DEVICE_CALLABLE inline real SSTIDDESShield(real d, real hMax, real nuTur, real gradUNorm,
                                                    SSTHybridMode mode)
    {
        const real alpha = .25 - d / hMax;
        const real fB = std::min(2 * std::exp(-9 * sqr(alpha)), 1.0);
        if (mode == SSTHybridMode::WMLES)
            return fB;
        const real rdt = nuTur / (sqr(.41 * d) * std::max(smallReal, gradUNorm) + verySmallReal);
        return std::max(fB, std::tanh(cube(20 * rdt)));
    }

    /// Simplified SST-IDDES (Appendix 2, Eq. 12), with optional scaling of
    /// the published LES length and the elevation function set to zero.
    DNDS_DEVICE_CALLABLE inline real SSTIDDESLength(real lRANS, real F1, real d, real hMax,
                                                    real scale, real nuTur, real gradUNorm, SSTHybridMode mode)
    {
        const real delta = std::min(.15 * std::max(d, hMax), hMax);
        const real lLES = scale * (.78 * F1 + .61 * (1 - F1)) * delta;
        const real shield = SSTIDDESShield(d, hMax, nuTur, gradUNorm, mode);
        return shield * lRANS + (1 - shield) * lLES;
    }

    /** @brief Realizable k-epsilon kernel configuration. */
    struct RKEConfig
    {
        real turbulentViscosityLimit = 1e5; ///< Upper multiplier in mu_t <= limit * mu.

        DNDS_DECLARE_CONFIG(RKEConfig)
        {
            DNDS_FIELD(turbulentViscosityLimit, "Realizable k-epsilon turbulent-viscosity limit multiplier",
                       DNDS::Config::range(0.0));
        }
    };

    /** @brief Spalart-Allmaras model constants used across multiple files.
     *
     *  Canonical definitions from Spalart & Allmaras (1994).
     *  These constants are shared between the SA source term computation
     *  and boundary condition routines in other translation units.
     */
    namespace SA
    {
        static constexpr real cnu1 = 7.1;        ///< SA model constant c_{v1} controlling the viscous damping function f_{v1}.
        static constexpr real cn1 = 16.0;        ///< SA model constant c_{n1} for the negative-nuTilde extension function f_n.
        static constexpr real sigma = 2.0 / 3.0; ///< SA model diffusion coefficient sigma.
    }

    DNDS_DEVICE_CALLABLE inline real SADESPsi(real chi, real fnu1, real fnu2, real ft2)
    {
        if (chi <= 0)
            return 10;
        const real cb1 = .1355, cb2 = .622, kappa = .41, fwStar = .424;
        const real cw1 = cb1 / sqr(kappa) + (1 + cb2) / SA::sigma;
        return std::sqrt(std::max(1.0, std::min(100.0, (1 - cb1 / (cw1 * sqr(kappa) * fwStar) * (ft2 + (1 - ft2) * fnu2)) /
                                                           (fnu1 * std::max(smallReal, 1 - ft2)))));
    }

    /// Euler SA eddy viscosity, including its established smooth nonnegative
    /// property evaluation for the SA-neg transported variable. State is
    /// conservative; muRef is the SA variable scale, not molecular viscosity.
    template <int dim, class TU>
    DNDS_DEVICE_CALLABLE real GetMut_SA(const TU &state, real muRef, real molecularViscosity)
    {
        real chi = state(dim + 2) * muRef / molecularViscosity;
#ifdef USE_NS_SA_NEGATIVE_MODEL
        if (chi < 10)
            chi = .05 * std::log(1 + std::exp(20 * chi));
#endif
        const real chi3 = cube(chi);
        const real fnu1 = chi3 / (chi3 + std::pow(SA::cnu1, 3));
        return molecularViscosity * std::max(chi * fnu1, 0.0);
    }

    /// Positive SA normal diffusion from the specific-variable gradient. This
    /// preserves Euler's fn branch and sigma scaling, including negative SA.
    /// Other flux components are untouched; SA adds no isotropic normal stress.
    template <int dim, class TU, class TGradient, class TNormal, class TFlux>
    DNDS_DEVICE_CALLABLE void GetVisFlux_SA(const TU &state, const TGradient &primitiveGradient, const TNormal &normal,
                                            real muRef, real molecularViscosity, TFlux &flux,
                                            SADensityCorrection densityCorrection = SADensityCorrection::None)
    {
        real fn = 1;
#ifdef USE_NS_SA_NEGATIVE_MODEL
        if (state(dim + 2) < 0)
        {
            const real chi = state(dim + 2) * muRef / molecularViscosity;
            fn = (SA::cn1 + std::pow(chi, 3)) / (SA::cn1 - std::pow(chi, 3));
        }
#endif
        flux(dim + 2) = primitiveGradient.template block<dim, 1>(0, dim + 2).dot(normal) *
                        (molecularViscosity + state(dim + 2) * muRef * fn) / SA::sigma;
        if (UseSACatrisAupoix(densityCorrection, state(dim + 2)))
        {
            // The solver transports rho*nuTilde/muRef. The physical face
            // diffusion adds (nuTilde^2/2) grad(rho) before dividing by muRef.
            const real scaledNu = state(dim + 2) / state(0);
            flux(dim + 2) += (.5 * muRef * sqr(scaledNu) / SA::sigma) * primitiveGradient.template block<dim, 1>(0, 0).dot(normal);
        }
    }

    /** @brief Wall-omega boundary condition coefficient for k-omega family models.
     *
     *  Applied at wall boundaries as: rhoOmegaWall = mu / d^2 * kWallOmegaCoeff,
     *  where d is the wall-normal distance of the first cell center.
     */
    static constexpr real kWallOmegaCoeff = 800.0;

    /**
     * @brief Compute turbulent viscosity mu_t from the Shih et al. realizable k-epsilon model.
     *
     * Evaluates the eddy viscosity using the realizable k-epsilon formulation with:
     * - f_mu damping function based on the turbulent Reynolds number Re_t = rho * k^2 / (mu * epsilon).
     * - Realizability constraint: mu_t <= phi * rho * k / S, where S is the strain-rate magnitude.
     * - Optional upper bound of 1e5 * mu_laminar when @c KE_LIMIT_MUT is enabled.
     *
     * @tparam dim     Spatial dimension (2 or 3).
     * @tparam TU      Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU  Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @param UMeanXy  Conservative state vector [rho, rhoU, ..., rhoE, rho*k, rho*epsilon].
     * @param DiffUxy  Gradient tensor of conservative variables, size dim × nVars.
     * @param muf      Laminar (molecular) dynamic viscosity.
     * @param d        Wall distance (unused in this model but kept for interface consistency).
     * @return         Turbulent dynamic viscosity mu_t (>= 0).
     */
    template <int dim, class TU, class TDiffU>
    real GetMut_RealizableKe(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, const RKEConfig &config)
    {
        static const auto Seq123 = Eigen::seq(Eigen::fix<1>, Eigen::fix<dim>);
        static const auto Seq012 = Eigen::seq(Eigen::fix<0>, Eigen::fix<dim - 1>);
        static const auto I4 = dim + 1;
        static const auto verySmallReal_3 = std::pow(verySmallReal, 1. / 3);
        static const auto verySmallReal_4 = std::pow(verySmallReal, 1. / 4);
        real cmu = 0.09;
        real phi = 2. / 3.;
        Eigen::Matrix<real, dim, 1> velo = UMeanXy(Seq123) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxy(Seq012, {0});
        Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy(Seq012, Seq123);
        Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, dim> SS = diffU + diffU.transpose() - (2. / 3.) * diffU.trace() * Eigen::Matrix<real, dim, dim>::Identity();
        real rho = UMeanXy(0);
        real k = UMeanXy(I4 + 1) / rho + verySmallReal_4;
        real epsilon = UMeanXy(I4 + 2) / rho + verySmallReal_4;
        real Ret = rho * sqr(k) / (muf * epsilon) + smallReal;
        real S = std::sqrt(SS.squaredNorm() / 2) + verySmallReal_4;
        real fmu = (1 - std::exp(-0.01 * Ret)) / (1 - exp(-std::sqrt(Ret))) * std::max(1., std::sqrt(2 / Ret));
        real mut = cmu * fmu * rho * sqr(k) / epsilon;
        mut = std::min(mut, phi * rho * k / S);
#if KE_LIMIT_MUT == 1
        mut = std::min(mut, config.turbulentViscosityLimit * muf); // CFL3D
#endif
        if (std::isnan(mut) || !std::isfinite(mut))
        {
            std::cerr << k << " " << epsilon << " " << Ret << " " << S << "\n";
            std::cerr << fmu << "\n";
            std::cerr << SS << std::endl;
            DNDS_assert(false);
        }
        return mut;
    }

    /**
     * @brief Compute the RANS viscous flux for the realizable k-epsilon transport equations.
     *
     * Evaluates the diffusion (viscous) flux contributions for the k and epsilon equations
     * projected onto the face normal direction. The effective diffusivities are:
     * - k-equation:       (mu_laminar + mu_t / sigma_k),  sigma_k = 1.0
     * - epsilon-equation: (mu_laminar + mu_t / sigma_e),  sigma_e = 1.3
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TN       Eigen-compatible type for the face unit normal vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, primitive variables).
     * @tparam TVFlux   Eigen-compatible type for the output viscous flux vector.
     * @param UMeanXy      Conservative state vector.
     * @param DiffUxyPrim  Gradient tensor of *primitive* variables, size dim × nVars.
     * @param uNorm        Outward-pointing face unit normal vector (length dim).
     * @param mut          Turbulent dynamic viscosity (precomputed).
     * @param d            Wall distance (unused here, kept for interface consistency).
     * @param muPhy        Laminar (molecular) dynamic viscosity.
     * @param[out] vFlux   Output viscous flux vector; entries at I4+1 and I4+2 are set.
     */
    template <int dim, class TU, class TN, class TDiffU, class TVFlux>
    void GetVisFlux_RealizableKe(TU &&UMeanXy, TDiffU &&DiffUxyPrim, TN &&uNorm, real mut, real d, real muPhy, TVFlux &vFlux, const RKEConfig &)
    {
        static const auto Seq123 = Eigen::seq(Eigen::fix<1>, Eigen::fix<dim>);
        static const auto Seq012 = Eigen::seq(Eigen::fix<0>, Eigen::fix<dim - 1>);
        static const auto I4 = dim + 1;
        real sigK = 1.;
        real sigE = 1.3;
        vFlux(I4 + 1) = DiffUxyPrim(Seq012, {I4 + 1}).dot(uNorm) * (muPhy + mut / sigK);
        vFlux(I4 + 2) = DiffUxyPrim(Seq012, {I4 + 2}).dot(uNorm) * (muPhy + mut / sigE);
    }

    /**
     * @brief Compute source terms for the realizable k-epsilon transport equations.
     *
     * Evaluates production, destruction, and extra source contributions for the
     * k and epsilon equations following the Shih et al. realizable k-epsilon model.
     *
     * Key terms computed:
     * - Reynolds stress tensor tau_{ij} via Boussinesq hypothesis with realizability clipping.
     * - Production of k: P_k = -tau_{ij} * dU_i/dx_j, capped by the Shih pphi limiter.
     * - Turbulent time scale T_t with low-Re correction via zeta = sqrt(Re_t / 2).
     * - Extra dissipation term E involving the gradient of the turbulent time scale.
     *
     * When @p mode == 0, the full source vector is returned:
     * - source(I4+1) = P_k - rho*epsilon
     * - source(I4+2) = (c_{e1} * P_k - c_{e2} * rho*epsilon + E) / T_t
     *
     * When @p mode == 1, the implicit diagonal contribution (positive) is returned for
     * use in implicit time stepping:
     * - source(I4+1) = 0
     * - source(I4+2) = c_{e2} / T_t
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output source vector.
     * @param UMeanXy   Conservative state vector.
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muf       Laminar (molecular) dynamic viscosity.
     * @param d         Wall distance (unused here, kept for interface consistency).
     * @param[out] source  Output source vector; entries at I4+1 and I4+2 are set.
     * @param mode      Source computation mode: 0 = full source, 1 = implicit diagonal (destruction only).
     */
    template <int dim, class TU, class TDiffU, class TSource>
    void GetSource_RealizableKe(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, TSource &source, int mode, const RKEConfig &)
    {
        static const auto Seq123 = Eigen::seq(Eigen::fix<1>, Eigen::fix<dim>);
        static const auto Seq012 = Eigen::seq(Eigen::fix<0>, Eigen::fix<dim - 1>);
        static const auto I4 = dim + 1;
        static const auto verySmallReal_3 = std::pow(verySmallReal, 1. / 3);
        static const auto verySmallReal_4 = std::pow(verySmallReal, 1. / 4);

        real cmu = 0.09;
        real phi = 2. / 3.;
        real ce1 = 1.44;
        real ce2 = 1.92;
        real AE = 0.3;
        real pphi = 1.065;
        Eigen::Matrix<real, dim, 1> velo = UMeanXy(Seq123) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxy(Seq012, {0});
        Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy(Seq012, Seq123);
        Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, dim> SS = diffU + diffU.transpose() - (2. / 3.) * diffU.trace() * Eigen::Matrix<real, dim, dim>::Identity();
        real rho = UMeanXy(0);
        real k = std::max(UMeanXy(I4 + 1) / rho, verySmallReal_4);
        real epsilon = std::max(UMeanXy(I4 + 1) / rho, verySmallReal_4);
        real Ret = rho * sqr(k) / (muf * epsilon) + verySmallReal_4;
        real S = std::sqrt(SS.squaredNorm() / 2) + verySmallReal_4;
        real fmu = (1 - std::exp(-0.01 * Ret)) / std::max(1 - exp(-std::sqrt(Ret)), verySmallReal_4) * std::max(1., std::sqrt(2 / Ret));
        real mut = cmu * fmu * rho * sqr(k) / epsilon;
        mut = std::min(mut, phi * rho * k / S);

        Eigen::Matrix<real, dim, dim> rhoMuiuj = Eigen::Matrix<real, dim, dim>::Identity() * UMeanXy(I4 + 1) * (2. / 3.) - mut * SS;
        real Pk = -(rhoMuiuj.array() * diffU.array()).sum();
        Pk = std::min(Pk, pphi * cmu * sqr(UMeanXy(I4 + 1)) / mut);
        real zeta = std::sqrt(Ret / 2);
        real Tt = k / epsilon * std::max(1., 1. / zeta) + smallReal;

        Eigen::Matrix<real, dim, 2> diffRhoKe = DiffUxy(Seq012, {I4 + 1, I4 + 2});
        Eigen::Matrix<real, dim, 2> diffKe = (diffRhoKe - 1. / UMeanXy(0) * diffRho * UMeanXy({I4 + 1, I4 + 2}).transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffTau = diffKe(Seq012, 0) / epsilon - k / sqr(epsilon) * diffKe(Seq012, 1);
        real Psi = std::max(0., diffKe(Seq012, 0).dot(diffTau));
        real E = AE * rho * std::sqrt(epsilon * Tt) * Psi * std::max(std::sqrt(k), std::pow(muf * epsilon / rho, 0.25));

        if (mode == 0)
        {
            source(I4 + 1) = Pk - UMeanXy(I4 + 2);
            source(I4 + 2) = (ce1 * Pk - ce2 * UMeanXy(I4 + 2) + E) / Tt;
        }
        else
        {
            source(I4 + 1) = 0;
            source(I4 + 2) = (ce2) / Tt;
        }
        if (!source.allFinite() || source.hasNaN())
        {
            std::cerr << source.transpose() << "\n";
            std::cerr << UMeanXy.transpose() << "\n";
            std::cerr << DiffUxy << "\n";
            std::cerr << S << "\n";
            std::cerr << mut << "\n";

            std::cout << std::endl;

            DNDS_assert(false);
        }
    }

    /**
     * @brief Attempt to find equilibrium epsilon for zero-gradient (freestream) conditions via Newton iteration.
     *
     * Iteratively solves for the epsilon value that zeroes the k-equation source term
     * when all spatial gradients are zero.  Uses a simple Newton-Raphson loop with
     * finite-difference Jacobian evaluation.
     *
     * @warning This function is noted as **not applicable** in practice — the zero-gradient
     *          equilibrium assumption does not hold for the realizable k-epsilon model.
     *          Retained for reference and experimentation only.
     *
     * @tparam dim  Spatial dimension (2 or 3).
     * @tparam TU   Eigen-compatible type for the conservative state vector.
     * @param[in,out] u      Conservative state vector; u(I4+2) (rho*epsilon) is updated in place.
     * @param         muPhy  Laminar (molecular) dynamic viscosity.
     * @return A tuple (rhs_initial, rhs_final) giving the k-equation residual before and
     *         after the Newton iteration, for convergence diagnostics.
     */
    // Retired dead 1000-iteration std::cout SolveZeroGradEquilibrium loop (Plan 63-D / P3).

    /**
     * @brief Compute the analytical diagonal of the source Jacobian for the realizable k-epsilon model.
     *
     * Evaluates -dS/dU diagonal entries for implicit time stepping of the k and epsilon
     * transport equations.  The diagonal entries approximate the linearised destruction terms:
     * - source(I4+1) = -P_k / (rho*k)  (destruction rate of k)
     * - source(I4+2) = c_{e2} / T_t     (destruction rate of epsilon)
     *
     * These positive values are used to augment the implicit operator diagonal,
     * improving stability of the coupled RANS system.
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output Jacobian diagonal vector.
     * @param UMeanXy   Conservative state vector.
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muf       Laminar (molecular) dynamic viscosity.
     * @param[out] source  Output Jacobian diagonal vector; entries at I4+1 and I4+2 are set.
     */
    template <int dim, class TU, class TDiffU, class TSource>
    void GetSourceJacobianDiag_RealizableKe(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, TSource &source, const RKEConfig &)
    {
        static const auto Seq123 = Eigen::seq(Eigen::fix<1>, Eigen::fix<dim>);
        static const auto Seq012 = Eigen::seq(Eigen::fix<0>, Eigen::fix<dim - 1>);
        static const auto I4 = dim + 1;

        real cmu = 0.09;
        real phi = 2. / 3.;
        real ce1 = 1.44;
        real ce2 = 1.92;
        real AE = 0.3;
        real pphi = 1.065;
        Eigen::Matrix<real, dim, 1> velo = UMeanXy(Seq123) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxy(Seq012, {0});
        Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy(Seq012, Seq123);
        Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, dim> SS = diffU + diffU.transpose() - (2. / 3.) * diffU.trace() * Eigen::Matrix<real, dim, dim>::Identity();
        real rho = UMeanXy(0);
        real k = UMeanXy(I4 + 1) / rho + verySmallReal;
        real epsilon = UMeanXy(I4 + 2) / rho + verySmallReal;
        real Ret = rho * sqr(k) / (muf * epsilon) + verySmallReal;
        real S = std::sqrt(SS.squaredNorm() / 2) + verySmallReal;
        real fmu = (1 - std::exp(-0.01 * Ret)) / (1 - exp(-std::sqrt(Ret))) * std::max(1., std::sqrt(2 / Ret));
        real mut = cmu * fmu * rho * sqr(k) / epsilon;
        mut = std::min(mut, phi * rho * k / S);

        Eigen::Matrix<real, dim, dim> rhoMuiuj = Eigen::Matrix<real, dim, dim>::Identity() * UMeanXy(I4 + 1) * (2. / 3.) - mut * SS;
        real Pk = -(rhoMuiuj.array() * diffU.array()).sum();
        Pk = std::min(Pk, pphi * cmu * sqr(UMeanXy(I4 + 1)) / mut);
        real zeta = std::sqrt(Ret / 2);
        real Tt = k / epsilon * std::max(1., 1. / zeta) + smallReal;

        Eigen::Matrix<real, dim, 2> diffRhoKe = DiffUxy(Seq012, {I4 + 1, I4 + 2});
        Eigen::Matrix<real, dim, 2> diffKe = (diffRhoKe - 1. / UMeanXy(0) * diffRho * UMeanXy({I4 + 1, I4 + 2}).transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffTau = diffKe(Seq012, 0) / epsilon - k / sqr(epsilon) * diffKe(Seq012, 1);
        real Psi = std::max(0., diffKe(Seq012, 0).dot(diffTau));
        real E = AE * rho * std::sqrt(epsilon * Tt) * Psi * std::max(std::sqrt(k), std::pow(muf * epsilon / rho, 0.25));

        real dPk = -((Eigen::Matrix<real, dim, dim>::Identity() * (2. / 3.)).array() * diffU.array()).sum();

        source(I4 + 1) = -Pk / (UMeanXy(I4 + 1) + verySmallReal);
        source(I4 + 2) = (ce2) / Tt;
    }

    /**
     * @brief Compute the numerical (finite-difference) diagonal of the source Jacobian for the realizable k-epsilon model.
     *
     * Evaluates -dS_i/dU_i by forward finite-difference perturbation of rho*k and rho*epsilon
     * independently.  The perturbation step is proportional to sqrt(smallReal) times the variable
     * magnitude.  Results are clamped to non-negative values and amplified by a factor of 10
     * for enhanced implicit stability.
     *
     * This is a fallback when the analytical Jacobian diagonal
     * (GetSourceJacobianDiag_RealizableKe) is suspected of inaccuracy.
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output Jacobian diagonal vector.
     * @param UMeanXy   Conservative state vector.
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muf       Laminar (molecular) dynamic viscosity.
     * @param[out] source  Output numerical Jacobian diagonal vector; entries at I4+1 and I4+2 are set.
     */
    template <int dim, class TU, class TDiffU, class TSource>
    void GetSourceJacobianDiag_RealizableKe_ND(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, TSource &source, const RKEConfig &config)
    {
        static const auto Seq123 = Eigen::seq(Eigen::fix<1>, Eigen::fix<dim>);
        static const auto Seq012 = Eigen::seq(Eigen::fix<0>, Eigen::fix<dim - 1>);
        static const auto I4 = dim + 1;
        Eigen::VectorXd u0 = UMeanXy;
        Eigen::VectorXd u1 = UMeanXy;
        Eigen::VectorXd sb = source;
        Eigen::VectorXd s0 = source;
        Eigen::VectorXd s1 = source;
        real epsRk = (u0(I4 + 1) + smallReal) * std::sqrt(smallReal);
        real epsRe = (u0(I4 + 2) + smallReal) * std::sqrt(smallReal);
        u0(I4 + 1) += epsRk;
        u1(I4 + 2) += epsRe;
        GetSource_RealizableKe<dim>(UMeanXy, DiffUxy, muf, 0, sb, 0, config);
        GetSource_RealizableKe<dim>(u0, DiffUxy, muf, 0, s0, 0, config);
        GetSource_RealizableKe<dim>(u1, DiffUxy, muf, 0, s1, 0, config);
        source(I4 + 1) = -(s0(I4 + 1) - sb(I4 + 1)) / epsRk;
        source(I4 + 2) = -(s1(I4 + 2) - sb(I4 + 2)) / epsRe;
        source(I4 + 1) = std::max(source(I4 + 1), 0.) * 10;
        source(I4 + 2) = std::max(source(I4 + 2), 0.) * 10;
    }

    /// SST-2003 shear-stress limiter. The strain magnitude uses the full
    /// symmetric velocity gradient. The viscosity cap is a numerical bound.
    DNDS_DEVICE_CALLABLE inline real SSTF2(real k, real omega, real nu, real distance)
    {
        return std::tanh(sqr(std::max(2 * std::sqrt(k) / (0.09 * omega * distance),
                                      500 * nu / (sqr(distance) * omega))));
    }

    DNDS_DEVICE_CALLABLE inline real SSTViscosityDenominator(real omega, real strain, real F2)
    {
        return std::max(omega, strain * F2 / 0.31);
    }

    /// The cross-diffusion floor is expressed in solver code units.
    DNDS_DEVICE_CALLABLE inline real SSTF1(real rho, real k, real omega, real nu, real distance, real gradientProduct)
    {
        constexpr real sigmaOmega2 = .856;
        const real crossDiffusion = std::max(2 * rho * sigmaOmega2 / omega * gradientProduct, 1e-10);
        const real argument = std::min(std::max(std::sqrt(k) / (.09 * omega * distance),
                                                500 * nu / (sqr(distance) * omega)),
                                       4 * rho * sigmaOmega2 * k / (crossDiffusion * sqr(distance)));
        return std::tanh(sqr(sqr(argument)));
    }

    /**
     * @brief Compute turbulent viscosity mu_t from Menter's k-omega SST model.
     *
     * Evaluates the SST eddy viscosity with:
     * - Strain magnitude S = ||grad U + (grad U)^T|| / sqrt(2).
     * - Blending function F2 based on wall distance and turbulent Reynolds number.
     * - Bradshaw's structural constraint: mu_t = rho * a1 * k / max(S * F2, a1 * omega),
     *   where a1 = 0.31.
     * - Configurable numerical cap on the turbulent-to-molecular viscosity ratio.
     *
     * @tparam dim     Spatial dimension (2 or 3).
     * @tparam TU      Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU  Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @param UMeanXy  Conservative state vector [rho, rhoU, ..., rhoE, rho*k, rho*omega].
     * @param DiffUxy  Gradient tensor of conservative variables, size dim × nVars.
     * @param muf      Laminar (molecular) dynamic viscosity.
     * @param d        Wall distance.
     * @return         Turbulent dynamic viscosity mu_t (>= 0).
     */
    template <int dim, class TU, class TDiffU, bool Diagnose = true>
    DNDS_DEVICE_CALLABLE real GetMut_SST(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, const KOmegaSSTConfig &config)
    {
        const auto I4 = dim + 1;
        const auto floor = std::pow(verySmallReal, 1. / 4);
        const real rho = UMeanXy(0);
        const Eigen::Matrix<real, dim, 1> velocity = UMeanXy.template segment<dim>(1) / rho;
        const Eigen::Matrix<real, dim, dim> gradU =
            (DiffUxy.template block<dim, dim>(0, 1) -
             DiffUxy.template block<dim, 1>(0, 0) * velocity.transpose()) /
            rho;
        const real k = std::max(UMeanXy(I4 + 1) / rho, floor);
        const real omega = std::max(UMeanXy(I4 + 2) / rho, floor);
        const real strain = std::sqrt((gradU + gradU.transpose()).squaredNorm() / 2);
        const real F2 = SSTF2(k, omega, muf / rho, d);
        const real mut = std::min(rho * k / SSTViscosityDenominator(omega, strain, F2),
                                  config.turbulentViscosityLimit * muf);

        if constexpr (Diagnose)
        {
            if (std::isnan(mut) || !std::isfinite(mut))
            {
#ifndef __CUDA_ARCH__
                std::cerr << k << " " << omega << " " << mut << " " << strain << "\n";
                std::cerr << gradU << std::endl;
#endif
                DNDS_HD_assert(false);
            }
        }
        return mut;
    }

    /**
     * @brief Compute the RANS viscous flux for the k-omega SST transport equations.
     *
     * Evaluates the diffusion (viscous) flux contributions for the k and omega equations
     * projected onto the face normal direction.  The effective diffusion coefficients are
     * blended between the inner-layer (set 1) and outer-layer (set 2) values using the
     * SST blending function F1:
     * - sigma_k = sigma_k1 * F1 + sigma_k2 * (1 - F1)
     * - sigma_omega = sigma_omega1 * F1 + sigma_omega2 * (1 - F1)
     *
     * Effective diffusivity for each equation: mu_laminar + mu_t * sigma_{k,omega}.
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TN       Eigen-compatible type for the face unit normal vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, primitive variables).
     * @tparam TVFlux   Eigen-compatible type for the output viscous flux vector.
     * @param UMeanXy      Conservative state vector.
     * @param DiffUxyPrim  Gradient tensor of *primitive* variables, size dim × nVars.
     * @param uNorm        Outward-pointing face unit normal vector (length dim).
     * @param mutIn        Turbulent dynamic viscosity (precomputed, used for diffusion coefficients).
     * @param d            Wall distance.
     * @param muf          Laminar (molecular) dynamic viscosity.
     * @param[out] vFlux   Output viscous flux vector; entries at I4+1 and I4+2 are set.
     */
    template <int dim, class TU, class TN, class TDiffU, class TVFlux, bool Diagnose = true>
    DNDS_DEVICE_CALLABLE void GetVisFlux_SST(TU &&UMeanXy, TDiffU &&DiffUxyPrim, TN &&uNorm, real mutIn, real d, real muf, TVFlux &vFlux, const KOmegaSSTConfig &config)
    {
        const auto I4 = dim + 1;
        const auto floor = std::pow(verySmallReal, 1. / 4);
        const real rho = UMeanXy(0);
        const real k = std::max(UMeanXy(I4 + 1) / rho, floor);
        const real omega = std::max(UMeanXy(I4 + 2) / rho, floor);
        const auto diffKO = DiffUxyPrim.template block<dim, 2>(0, I4 + 1);
        const real F1 = SSTF1(rho, k, omega, muf / rho, d, diffKO.col(0).dot(diffKO.col(1)));
        const real sigK = .85 * F1 + (1 - F1);
        const real sigO = .5 * F1 + .856 * (1 - F1);

        vFlux(I4 + 1) = diffKO.col(0).dot(uNorm) * (muf + mutIn * sigK);
        vFlux(I4 + 2) = diffKO.col(1).dot(uNorm) * (muf + mutIn * sigO);

        if constexpr (Diagnose)
        {
            if (!vFlux.allFinite() || vFlux.hasNaN())
            {
#ifndef __CUDA_ARCH__
                std::cerr << vFlux << "\n";
                std::cerr << sigK << " " << sigO << "\n";
                std::cerr << F1 << " " << k << " " << omega << "\n";
                std::cerr << muf << " " << mutIn << "\n";
                std::cerr << std::endl;
#endif
            }
        }
    }

    /**
     * @brief Compute source terms for the k-omega SST transport equations.
     *
     * Evaluates production, destruction, and cross-diffusion source contributions for
     * the k and omega equations following Menter's SST model.  Supports DES/DDES
     * capability via the RANS-to-LES length scale ratio.
     *
     * SST-2003 uses the same capped production in both equations:
     * @f$\widetilde P_k = \min(P_k, 10\beta^*\rho k\omega)@f$ and
     * @f$P_\omega = \gamma\widetilde P_k/\nu_t@f$.
     * FullStress contracts the Boussinesq stress with the velocity gradient;
     * StrainSquared uses @f$P_k=\mu_t S^2@f$ (SST-2003m).
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output source vector.
     * @param UMeanXy   Conservative state vector.
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muf       Laminar (molecular) dynamic viscosity.
     * @param d         Wall distance.
     * @param lLES      LES length scale for DES/DDES shielding (set to a large value to disable DES).
     * @param[out] source  Output source vector; entries at I4+1 and I4+2 are set.
     * @param mode      Source computation mode: 0 = full source, 1 = nonnegative implicit diagonal.
     * @param iddesHMax Positive cell length used by the IDDES and WMLES branches.
     * @param iddesScale Multiplier on the published IDDES LES length.
     * @param hybrid Selects the legacy F2 shielding, SST-IDDES or geometric WMLES mode.
     */
    template <int dim, class TU, class TDiffU, class TSource>
    DNDS_DEVICE_CALLABLE void GetSource_SST(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, real lLES,
                                            TSource &source, int mode, const KOmegaSSTConfig &config,
                                            SSTProduction production = SSTProduction::FullStress,
                                            real iddesHMax = 0, real iddesScale = 1,
                                            SSTHybridMode hybrid = SSTHybridMode::F2Shielded)
    {
        const auto I4 = dim + 1;
        const auto floor = std::pow(verySmallReal, 1. / 4);
        constexpr real betaStar = .09, sigmaOmega2 = .856;
        const real rho = UMeanXy(0);
        const Eigen::Matrix<real, dim, 1> velocity = UMeanXy.template segment<dim>(1) / rho;
        const Eigen::Matrix<real, dim, 1> diffRho = DiffUxy.template block<dim, 1>(0, 0);
        const Eigen::Matrix<real, dim, dim> diffU =
            (DiffUxy.template block<dim, dim>(0, 1) - diffRho * velocity.transpose()) / rho;
        const Eigen::Matrix<real, dim, 2> diffKO =
            (DiffUxy.template block<dim, 2>(0, I4 + 1) -
             diffRho * UMeanXy.template segment<2>(I4 + 1).transpose() / rho) /
            rho;
        const Eigen::Matrix<real, dim, dim> twiceStrain = diffU + diffU.transpose();
        const real strainSquared = twiceStrain.squaredNorm() / 2;
        const real divergence = diffU.trace();
        const real rhoK = std::max(UMeanXy(I4 + 1) / rho, floor) * rho;
        const real k = rhoK / rho;
        const real omega = std::max(UMeanXy(I4 + 2) / rho, floor);
        const real gradientProduct = diffKO.col(0).dot(diffKO.col(1));
        const real nu = muf / rho;
        const real F1 = SSTF1(rho, k, omega, nu, d, gradientProduct);
        const real F2 = SSTF2(k, omega, nu, d);
        const real lRANS = std::sqrt(k) / (betaStar * omega);
        const real eddyDenominator = SSTViscosityDenominator(omega, std::sqrt(strainSquared), F2);
        const real modeledMut = rhoK / eddyDenominator;
        const real mut = std::min(modeledMut, config.turbulentViscosityLimit * muf);
        const real FDES = hybrid == SSTHybridMode::F2Shielded
                              ? std::max(1.0, lRANS / (lLES + verySmallReal) * (1 - F2))
                          : iddesScale > 100
                              ? 1
                              : lRANS / SSTIDDESLength(lRANS, F1, d, iddesHMax, iddesScale, mut / rho, diffU.norm(), hybrid);
        const real gamma = (5. / 9.) * F1 + .44 * (1 - F1);
        const real beta = .075 * F1 + .0828 * (1 - F1);
        const real crossDiffusion = 2 * (1 - F1) * rho * sigmaOmega2 / omega * gradientProduct;
        const real cap = config.productionLimit * betaStar * rhoK * omega;
        const bool fullStress = production == SSTProduction::FullStress;
        const real dilatation = (2. / 3.) * divergence;
        const real Pk = fullStress ? mut * (strainSquared - dilatation * divergence) - rhoK * dilatation
                                   : mut * strainSquared;
        if (mode == 0)
        {
            // Divide by nu_t algebraically. The uncapped viscosity yields
            // rho*k/mu_t = denominator even in the small-k limit.
            real omegaProduction = 0;
            if (mut > 0)
            {
                const real rhoKOverMut = mut < modeledMut ? rhoK / mut : eddyDenominator;
                const real productionOverMut = fullStress
                                                   ? strainSquared - dilatation * (divergence + rhoKOverMut)
                                                   : strainSquared;
                omegaProduction = gamma * rho * std::min(productionOverMut, config.productionLimit * betaStar * omega * rhoKOverMut);
            }
            source(I4 + 1) = std::min(Pk, cap) - betaStar * rhoK * omega * FDES;
            source(I4 + 2) = omegaProduction - beta * rho * sqr(omega) + crossDiffusion;
        }
        else
        {
            source(I4 + 1) = betaStar * omega * FDES;
            source(I4 + 2) = 2 * beta * omega;
            if (config.implicitAdditionalSinks)
            {
                // Freeze gradients, mu_t, F1/F2 and DES scaling. Retain
                // only stabilizing diagonal entries. A capped production
                // contributes a nonnegative derivative and stays explicit.
                if (fullStress && Pk < cap)
                {
                    source(I4 + 1) += std::max(dilatation, real(0));
                    // In the omega-controlled viscosity branch rho*k/mu_t
                    // equals omega. The full-stress omega production then
                    // has a local dilatation sink in expansion.
                    if (mut > 0 && mut == modeledMut && eddyDenominator == omega)
                        source(I4 + 2) += gamma * std::max(dilatation, real(0));
                }
                source(I4 + 2) += std::max(crossDiffusion, real(0)) / (rho * omega);
            }
        }
    }

    /**
     * @brief Compute turbulent viscosity mu_t from the Wilcox k-omega model.
     *
     * Evaluates the eddy viscosity mu_t = rho * k / omega_tilde, where omega_tilde
     * depends on the selected model version (@c KW_WILCOX_VER):
     * - Version 0 (original 1988): omega_tilde = omega (no stress limiter).
     * - Version 1 (2006): omega_tilde = max(omega, C_lim * sqrt(S_{ij}S_{ij} / beta*)),
     *   applying the stress limiter with C_lim = 7/8.
     * - Version 2 (simplified): omega_tilde = omega (no stress limiter).
     *
     * Optional upper bound of 1e5 * mu_laminar when @c KW_WILCOX_LIMIT_MUT is enabled.
     *
     * @tparam dim     Spatial dimension (2 or 3).
     * @tparam TU      Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU  Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @param UMeanXy  Conservative state vector [rho, rhoU, ..., rhoE, rho*k, rho*omega].
     * @param DiffUxy  Gradient tensor of conservative variables, size dim × nVars.
     * @param muf      Laminar (molecular) dynamic viscosity.
     * @param d        Wall distance (unused in this model but kept for interface consistency).
     * @return         Turbulent dynamic viscosity mu_t (>= 0).
     */
    template <int dim, class TU, class TDiffU, bool Diagnose = true>
    DNDS_DEVICE_CALLABLE real GetMut_KOWilcox(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, const KOmegaConfig &config)
    {
        const auto I4 = dim + 1;
        const auto verySmallReal_3 = std::pow(verySmallReal, 1. / 3);
        const auto verySmallReal_4 = std::pow(verySmallReal, 1. / 4);

        real CLim = 7. / 8.;
        real betaS = 0.09;
        Eigen::Matrix<real, dim, 1> velo = UMeanXy.template segment<dim>(1) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxy.template block<dim, 1>(0, 0);
        Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy.template block<dim, dim>(0, 1);
        Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, dim> SR2 = diffU + diffU.transpose();
        real rho = UMeanXy(0);
        real k = std::max(UMeanXy(I4 + 1) / rho, sqr(verySmallReal_4));
        real omegaaa = std::max(UMeanXy(I4 + 2) / rho, verySmallReal_4);
#if KW_WILCOX_VER == 0
        real omegaaaTut = omegaaa;
#else
        real omegaaaTut = std::max(omegaaa, CLim * std::sqrt(0.5 * SR2.squaredNorm() / betaS));
#endif
        real mut = k / omegaaaTut * rho;
#if KW_WILCOX_LIMIT_MUT == 1
        mut = std::min(mut, config.turbulentViscosityLimit * muf); // CFL3D
#endif

        if constexpr (Diagnose)
        {
            if (std::isnan(mut) || !std::isfinite(mut))
            {
#ifndef __CUDA_ARCH__
                std::cerr << k << " " << omegaaa << " " << mut << "\n";
#endif
                DNDS_HD_assert(false);
            }
        }
        return mut;
    }

    /**
     * @brief Compute the RANS viscous flux for the Wilcox k-omega transport equations.
     *
     * Evaluates the diffusion (viscous) flux contributions for the k and omega equations
     * projected onto the face normal direction.  The Wilcox model uses constant diffusion
     * coefficients:
     * - sigma_k = 0.5
     * - sigma_omega = 0.5
     *
     * Effective diffusivity: mu_laminar + mu_t * sigma_{k,omega}.
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TN       Eigen-compatible type for the face unit normal vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, primitive variables).
     * @tparam TVFlux   Eigen-compatible type for the output viscous flux vector.
     * @param UMeanXy      Conservative state vector.
     * @param DiffUxyPrim  Gradient tensor of *primitive* variables, size dim × nVars.
     * @param uNorm        Outward-pointing face unit normal vector (length dim).
     * @param mutIn        Turbulent dynamic viscosity (precomputed).
     * @param d            Wall distance (unused here, kept for interface consistency).
     * @param muf          Laminar (molecular) dynamic viscosity.
     * @param[out] vFlux   Output viscous flux vector; entries at I4+1 and I4+2 are set.
     */
    template <int dim, class TU, class TN, class TDiffU, class TVFlux>
    DNDS_DEVICE_CALLABLE void GetVisFlux_KOWilcox(TU &&UMeanXy, TDiffU &&DiffUxyPrim, TN &&uNorm, real mutIn, real d, real muf, TVFlux &vFlux, const KOmegaConfig &config)
    {
        const auto I4 = dim + 1;
        const auto verySmallReal_3 = std::pow(verySmallReal, 1. / 3);
        const auto verySmallReal_4 = std::pow(verySmallReal, 1. / 4);

        real alpha = 13. / 25.;
        real betaS = 0.09;
        real sigK = 0.5;
        real sigO = 0.5;
        real Prt = 0.9;
        real CLim = 7. / 8.;
        Eigen::Matrix<real, dim, 1> velo = UMeanXy.template segment<dim>(1) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxyPrim.template block<dim, 1>(0, 0);
        Eigen::Matrix<real, dim, dim> diffU = DiffUxyPrim.template block<dim, dim>(0, 1);
        Eigen::Matrix<real, dim, dim> SR2 = diffU + diffU.transpose();                                                  // 2 times strain rate
        Eigen::Matrix<real, dim, dim> SS = SR2 - (2. / 3.) * diffU.trace() * Eigen::Matrix<real, dim, dim>::Identity(); // 2 times shear strain rate
        Eigen::Matrix<real, dim, 2> diffKO = DiffUxyPrim.template block<dim, 2>(0, I4 + 1);
        real rho = UMeanXy(0);
        real k = std::max(UMeanXy(I4 + 1) / rho, sqr(verySmallReal_4));
        real omegaaa = std::max(UMeanXy(I4 + 2) / rho, verySmallReal_4);
#if KW_WILCOX_VER == 0
        real omegaaaTut = omegaaa;
#else
        real omegaaaTut = std::max(omegaaa, CLim * std::sqrt(0.5 * SR2.squaredNorm() / betaS));
#endif
        real mut = k / omegaaaTut * rho;
#if KW_WILCOX_LIMIT_MUT == 1
        mut = std::min(mut, config.turbulentViscosityLimit * muf); // CFL3D
#endif

        vFlux(I4 + 1) = diffKO.col(0).dot(uNorm) * (muf + mut * sigK);
        vFlux(I4 + 2) = diffKO.col(1).dot(uNorm) * (muf + mut * sigO);
    }

    /**
     * @brief Compute source terms for the Wilcox k-omega transport equations.
     *
     * Evaluates production, destruction, and cross-diffusion source contributions for
     * the k and omega equations following the Wilcox k-omega model.  The version-dependent
     * behavior is controlled by @c KW_WILCOX_VER:
     *
     * - **Version 0 (1988):** alpha = 5/9, beta = 3/40, no stress limiter, no cross-diffusion.
     * - **Version 1 (2006):** alpha = 13/25, beta = f_beta * beta_0, with the f_beta correction
     *   based on Chi_omega (mean rotation / strain invariant), stress limiter C_lim = 7/8,
     *   and cross-diffusion sigma_d term (sigma_d = 0.125 when grad(k) . grad(omega) > 0).
     * - **Version 2 (simplified):** alpha = 13/25, beta = 0.075, vorticity-based production,
     *   no stress limiter, no cross-diffusion.
     *
     * Production of k is optionally capped at 20 * beta* * rho * k * omega (CFL3D-style)
     * when @c KW_WILCOX_PROD_LIMITS is enabled.
     *
     * When @p mode == 0, the full source vector is returned:
     * - source(I4+1) = P_k - beta* * rho * k * omega
     * - source(I4+2) = P_omega - beta * rho * omega^2 + sigma_d / omega * grad(k) . grad(omega)
     *
     * When @p mode == 1, the implicit diagonal contribution (positive) is returned:
     * - source(I4+1) = beta* * omega
     * - source(I4+2) = 2 * beta * omega
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output source vector.
     * @param UMeanXy   Conservative state vector.
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muf       Laminar (molecular) dynamic viscosity.
     * @param d         Wall distance (unused here, kept for interface consistency).
     * @param[out] source  Output source vector; entries at I4+1 and I4+2 are set.
     * @param mode      Source computation mode: 0 = full source, 1 = implicit diagonal (destruction only).
     */
    template <int dim, class TU, class TDiffU, class TSource>
    DNDS_DEVICE_CALLABLE void GetSource_KOWilcox(TU &&UMeanXy, TDiffU &&DiffUxy, real muf, real d, TSource &source, int mode, const KOmegaConfig &config)
    {
        const auto I4 = dim + 1;
        const auto verySmallReal_3 = std::pow(verySmallReal, 1. / 3);
        const auto verySmallReal_4 = std::pow(verySmallReal, 1. / 4);
#if KW_WILCOX_VER == 0
        real alpha = 5. / 9.;
#else
        real alpha = 13. / 25.;
#endif
        real betaS = 0.09;
        real sigK = 0.5;
        real sigO = 0.5;
        real Prt = 0.9;
        real CLim = 7. / 8.;
        real betaO = 0.0708;
        real kappa = 0.41;

        Eigen::Matrix<real, dim, 1> velo = UMeanXy.template segment<dim>(1) / UMeanXy(0);
        Eigen::Matrix<real, dim, 1> diffRho = DiffUxy.template block<dim, 1>(0, 0);
        Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy.template block<dim, dim>(0, 1);
        Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);
        Eigen::Matrix<real, dim, dim> SR2 = diffU + diffU.transpose();                                                  // 2 times strain rate
        Eigen::Matrix<real, dim, dim> OmegaM2 = diffU.transpose() - diffU;                                              // 2 times rotation
        Eigen::Matrix<real, dim, dim> SS = SR2 - (2. / 3.) * diffU.trace() * Eigen::Matrix<real, dim, dim>::Identity(); // 2 times shear strain rate
        Eigen::Matrix<real, dim, 2> diffRhoKO = DiffUxy.template block<dim, 2>(0, I4 + 1);
        Eigen::Matrix<real, dim, 2> diffKO = (diffRhoKO - 1. / UMeanXy(0) * diffRho * UMeanXy.template segment<2>(I4 + 1).transpose()) / UMeanXy(0);
        real rho = UMeanXy(0);
        real k = std::max(UMeanXy(I4 + 1) / rho, sqr(verySmallReal_4)); // make nu -> 0 when k,O->0
        real omegaaa = std::max(UMeanXy(I4 + 2) / rho, verySmallReal_4);
#if KW_WILCOX_VER == 0 || KW_WILCOX_VER == 2
        real omegaaaTut = omegaaa;
#else
        real omegaaaTut = std::max(omegaaa, CLim * std::sqrt(0.5 * SR2.squaredNorm() / betaS));
#endif
        real mut = k / omegaaaTut * rho;
#if KW_WILCOX_LIMIT_MUT == 1
        mut = std::min(mut, config.turbulentViscosityLimit * muf); // CFL3D
#endif

        real ChiOmega = std::abs(((OmegaM2 * OmegaM2).array() * SR2.array()).sum() * 0.125 / cube(betaS * omegaaa));
        real fBeta = (1 + 85 * ChiOmega) / (1 + 100 * ChiOmega);
#if KW_WILCOX_VER == 0
        real beta = 3. / 40.;
#elif KW_WILCOX_VER == 1
        real beta = fBeta * betaO;
#else
        real beta = 0.075;
#endif
        real crossDiff = diffKO.col(0).dot(diffKO.col(1));
#if KW_WILCOX_VER == 0 || KW_WILCOX_VER == 2
        real SigD = 0;
#else
        real SigD = crossDiff > 0 ? 0.125 : 0;
#endif

        Eigen::Matrix<real, dim, dim> rhoMuiuj = Eigen::Matrix<real, dim, dim>::Identity() * UMeanXy(I4 + 1) * (2. / 3.) - mut * SS;
        real Pk = -(rhoMuiuj.array() * diffU.array()).sum();
        real POmega = alpha * omegaaa / k * Pk;

#if KW_WILCOX_VER == 2
        Pk = OmegaM2.squaredNorm() * 0.5 * mut;
        real gam = beta / betaS - sqr(kappa) / (sigO * std::sqrt(betaS));
        POmega = gam * rho * OmegaM2.squaredNorm() * 0.5; // CFL3D ???
#endif

#if KW_WILCOX_PROD_LIMITS == 1
        // Pk = std::min(Pk, OmegaM2.squaredNorm() * 0.5 * mut); // compare with CFL3D approx

        Pk = std::max(Pk, verySmallReal);
        Pk = std::min(Pk, betaS * rho * k * omegaaa * 20); // CFL3D
#endif

        // POmega = std::min(POmega, beta * rho * sqr(omegaaa) * 20); // CFL3D

        if (mode == 0)
        {
            source(I4 + 1) = Pk - betaS * rho * k * omegaaa;
            source(I4 + 2) = POmega - beta * rho * sqr(omegaaa) + SigD / omegaaa * crossDiff;
        }
        else
        {
            source(I4 + 1) = betaS * omegaaa;
            source(I4 + 2) = 2 * beta * omegaaa;
        }
    }

    /**
     * @brief Compute source terms for the Spalart-Allmaras one-equation turbulence model.
     *
     * Evaluates the full SA source term including production, destruction, diffusion,
     * and optional DES/DDES/IDDES/WMLES length-scale modification.  The SA model solves
     * a single transport equation for the modified kinematic viscosity nuTilde (stored
     * as rho * nuTilde at index I4+1 in the conservative state vector).
     *
     * Key terms computed:
     * - **Vorticity magnitude** S = ||Omega|| * sqrt(2), with optional rotation correction
     *   (SRotCor = c_rot * min(0, SS - S), where SS is strain magnitude) when
     *   @p rotCor is enabled. This is SA-R, acting on production only.
     * - **Modified vorticity** Sh = S + Sbar, where Sbar = nuTilde * f_{v2} / (kappa^2 * d^2).
     * - **Production** P = c_{b1} * (1 - f_{t2}) * (Sh + SRotCor) * nuTilde.
     * - **Destruction** D = (c_{w1} * f_w - c_{b1}/kappa^2 * f_{t2}) * (nuTilde / d)^2.
     * - **Diffusion** term: c_{b2}/sigma * |grad(nuTilde)|^2 (conservative form contribution).
     * - **f_{t2} laminar suppression** term controlled by @c SAConfig::useFt2.
     *
     * DES/DDES/IDDES length-scale modification:
     * - **DESMode 0 (DDES):** Wall-distance shielding with C_DES * hMax * psi.
     * - **DESMode 1 (IDDES):** Blends l_RANS and l_LES using the IDDES shielding functions
     *   f_d, f_B, f_e, with psi correction for grid-induced separation avoidance.
     * - **DESMode 2 (WMLES):** Uses the wall-modeled LES length scale
     *   l_WMLES = f_B * (1 + f_e) * l_RANS + (1 - f_B) * l_LES * psi.
     * - **DESMode 3 (DES97):** min(d, C_DES * hMax), without shielding or psi.
     * - **C_DES > 100, any mode:** Use the physical wall distance (pure RANS).
     *
     * When @p mode == 0, the full source is returned at source(I4+1).
     * When @p mode == 1, the implicit diagonal contribution -dS/dU (positive, suitable for
     * augmenting the implicit operator) is returned at source(I4+1).
     *
     * @tparam dim      Spatial dimension (2 or 3).
     * @tparam TU       Eigen-compatible type for the conservative state vector.
     * @tparam TDiffU   Eigen-compatible type for the gradient tensor (dim × nVars, conservative variables).
     * @tparam TSource  Eigen-compatible type for the output source vector.
     * @param UMeanXy   Conservative state vector [rho, rhoU, ..., rhoE, rho*nuTilde].
     * @param DiffUxy   Gradient tensor of conservative variables, size dim × nVars.
     * @param muRef     Reference viscosity scale used to non-dimensionalise nuTilde
     *                  (nuTilde_physical = UMeanXy(I4+1) * muRef / rho).
     * @param mufPhy    Physical (dimensional) laminar dynamic viscosity.
     * @param gamma     Ratio of specific heats (used for pressure gradient in optional helicity correction).
     * @param d         Wall distance.
     * @param cDES      Dimensionless DES coefficient, applied to the grid scale inside the source; >100 disables DES.
     * @param hMax      Maximum cell size (used in IDDES alpha parameter: alpha = 0.25 - d/hMax).
     * @param DESMode   For C_DES <= 100: 0 = DDES, 1 = IDDES, 2 = WMLES, 3 = DES97; C_DES > 100 selects RANS for every mode.
     * @param[out] source  Output source vector; entry at I4+1 is set.
     * @param rotCor    SA-R rotation correction flag: 0 = disabled, nonzero = enabled.
     * @param mode      Source computation mode: 0 = full source, 1 = implicit diagonal (positive).
     * @param saConfig  SA production limit and runtime ft2 policy (including DES psi).
     * @param SAVersion 0 = current SA-R (c_rot = 2, SS = sqrt(2 S_ij S_ij));
     *                  1 = legacy strain normalization, coefficient 1, and implicit diagonal;
     *                  9001 = historical version-0 reversed rotation correction for reproduction.
     * @param vorticityCorrection Optional additive correction to
     *        0.5*(gradU.transpose()-gradU), in the caller's component frame.
     *        Null means the supplied gradients already use absolute velocity.
     *        Frame policy belongs to the caller, not this constitutive kernel.
     * @param densityCorrection Optional conservative Catris–Aupoix density correction to diffusion.
     */
    template <int dim, class TU, class TDiffU, class TSource, bool Diagnose = true>
    DNDS_DEVICE_CALLABLE void GetSource_SAWithVorticity(TU &&UMeanXy, TDiffU &&DiffUxy, real muRef, real mufPhy, real gamma,
                                                        real d,
                                                        real cDES,
                                                        real hMax,
                                                        SAHybridMode DESMode,
                                                        TSource &source, int rotCor, int mode,
                                                        const SAConfig &saConfig,
                                                        int SAVersion, const Eigen::Matrix<real, dim, dim> *vorticityCorrection,
                                                        SADensityCorrection densityCorrection = SADensityCorrection::None)
    {
        const auto I4 = dim + 1;

        const real cb1 = 0.1355;
        const real cb2 = 0.622;
        const real sigma = SA::sigma;
        const real cnu1 = SA::cnu1;
        const real cnu2 = 0.7;
        const real cnu3 = 0.9;
        const real cw2 = 0.3;
        const real cw3 = 2;
        const real kappa = 0.41;
        const real rlim = 10;
        const real cw1 = cb1 / sqr(kappa) + (1 + cb2) / sigma;

        const real ct3 = 1.2;
        const real ct4 = 0.5;

        const real nuh = UMeanXy(I4 + 1) * muRef / UMeanXy(0);

        const real Chi = (UMeanXy(I4 + 1) * muRef / mufPhy);
        const real Chi3 = cube(Chi);
        const real fnu1 = Chi > 0 ? Chi3 / (Chi3 + cube(cnu1)) : 0.0;
        const real fnu2 = 1 - Chi / (1 + Chi * fnu1);

        const Eigen::Matrix<real, dim, 1> velo = UMeanXy.template segment<dim>(1) / UMeanXy(0);
        const Eigen::Matrix<real, dim, 1> diffRhoNu = DiffUxy.template block<dim, 1>(0, I4 + 1) * muRef;
        const Eigen::Matrix<real, dim, 1> diffRho = DiffUxy.template block<dim, 1>(0, 0);
        const Eigen::Matrix<real, dim, 1> diffNu = (diffRhoNu - nuh * diffRho) / UMeanXy(0);
        const Eigen::Matrix<real, dim, dim> diffRhoU = DiffUxy.template block<dim, dim>(0, 1);
        const Eigen::Matrix<real, dim, dim> diffU = (diffRhoU - diffRho * velo.transpose()) / UMeanXy(0);

        Eigen::Matrix<real, dim, dim> Omega = 0.5 * (diffU.transpose() - diffU);
        if (vorticityCorrection)
            Omega += *vorticityCorrection;
        const real S = Omega.norm() * std::sqrt(2.0); // is omega's magnitude
        const bool currentSAVersion = SAVersion == 0 || SAVersion == 9001;
        const real SS = currentSAVersion
                            ? (diffU + diffU.transpose()).norm() * (1. / std::sqrt(2.0)) // corrected strain rate magnitude
                            : (diffU + diffU.transpose()).norm();                        // legacy (Frobenius of 2*S_ij)
        real SRotCor = 0.0;
        if (rotCor)
        {
            const real cRot = currentSAVersion ? 2.0 : 1.0;
            // SA-R suppresses production when vorticity S exceeds strain SS.
            // Keep the legacy version's normalization and coefficient unchanged.
            // Version 9001 deliberately reproduces the old version-0 sign error.
            SRotCor = cRot * std::min(0.0, SAVersion == 9001 ? S - SS : SS - S);
        }
        real diffUNorm = diffU.norm();

        const real ft2 = saConfig.useFt2 ? ct3 * std::exp(-ct4 * sqr(Chi)) : 0.0;
        // {
        //     Eigen::Matrix<real, dim, dim> sHat = 0.5 * (diffU.transpose() + diffU);
        //     real sHatSqr = 2 * sHat.squaredNorm();
        //     real rStar = std::sqrt(sHatSqr) / S;
        //     real DD = 0.5 * (sHatSqr + sqr(S));
        // !    // need second derivatives for rotation term !(CFD++ user manual)
        // }

        real lDES = d;
        // Preserve the disabled-DES RANS path without evaluating hybrid functions.
        if (cDES <= 100)
        {
            const real nuTur = Chi > 0 ? mufPhy / UMeanXy(0) * (Chi * fnu1) : 0.0;
            const real nufPhy = mufPhy / UMeanXy(0);
            const real psi = SADESPsi(Chi, fnu1, fnu2, ft2);
            lDES = GetLength_SA_DES(d, hMax, cDES, DESMode, nuTur, nufPhy, diffUNorm, psi);
        }
        d = lDES; //! super subs

        const real Sbar = nuh / (sqr(kappa) * sqr(d)) * fnu2;

        real Sh = 0.;

        { // Lee, K., Wilson, M., and Vahdati, M. (April 16, 2018). "Validation of a Numerical Model for Predicting Stalled Flows in a Low-Speed Fan—Part I: Modification of Spalart–Allmaras Turbulence Model." ASME. J. Turbomach. May 2018; 140(5): 051008.
          // real betaSCor = 1;
          // real ch1 = 0.5;
          // real ch2 = 0.7;
          // real a1 = 3; //! is this good?
          // real a2 = 3;
          // Eigen::Vector<real, dim> diffP = (DiffUxy(Seq012, I4) - diffRhoU * velo - UMeanXy(0) * diffU * velo) * (gamma - 1);
          // real veloN = velo.norm();
          // Eigen::Vector<real, dim> uN = velo / (veloN + verySmallReal);
          // real pStar = diffP.dot(uN) / (sqr(UMeanXy(0)) * sqr(veloN) * veloN) * mufPhy;
          // Geom::tPoint omegaV = Geom::CrossMatToVec(Omega);
          // real HStar = omegaV.dot(velo) / (veloN * omegaV.norm() + verySmallReal);
          // real Cs = ch1 * std::tanh(a1 * sqr(pStar)) / std::tanh(1.0) + 1;
          // real Cvh = ch2 * std::tanh(a2 * sqr(HStar)) / std::tanh(1.0) + 1;
          // betaSCor = Cs * Cvh;

            // S *= betaSCor;
        }
#ifdef USE_NS_SA_NEGATIVE_MODEL
        if (Sbar < -cnu2 * S)
            Sh = S + S * (sqr(cnu2) * S + cnu3 * Sbar) / ((cnu3 - 2 * cnu2) * S - Sbar);
        else //*negative fix
#endif
            Sh = S + Sbar;
        // here r is used for fw, we use real d instead of lDES
        const real r = std::min(nuh / (Sh * sqr(kappa * d) + verySmallReal), rlim);
        const real g = r + cw2 * (std::pow(r, 6) - r);
        const real fw = g * std::pow((1 + std::pow(cw3, 6)) / (std::pow(g, 6) + std::pow(cw3, 6)), 1. / 6.);

        // if (d < 0.01)
        //     std::cout << d << " " << lDES << " " << lLES << std::endl;
        // DDES

#ifdef USE_NS_SA_NEGATIVE_MODEL
        real D = (cw1 * fw - cb1 / sqr(kappa) * ft2) * sqr(nuh / lDES); //! modified >>
        real P = cb1 * (1 - ft2) * (Sh + SRotCor) * nuh;                //! modified >>
#else
        real D = (cw1 * fw - cb1 / sqr(kappa) * ft2) * sqr(nuh / lDES);
        real P = cb1 * (1 - ft2) * (Sh + SRotCor) * nuh;
#endif
        real fn = 1;
#ifdef USE_NS_SA_NEGATIVE_MODEL
        if (UMeanXy(I4 + 1) < 0)
        {
            // Keep the SA-neg recovery coefficient even with positive-branch SA-noft2.
            // Setting ct3=0 here reverses the recovery production for negative nuTilde.
            real Chi = UMeanXy(I4 + 1) * muRef / mufPhy;
            fn = (SA::cn1 + std::pow(Chi, 3)) / (SA::cn1 - std::pow(Chi, 3));
            D = -cw1 * sqr(nuh / lDES);
            P = cb1 * (1 - ct3) * std::abs(S + SRotCor) * nuh;
        }
#endif

        // ! production limit
        P = std::min(P, saConfig.productionLimit * std::abs(D));

        if (mode == 0)
        {
            if (UseSACatrisAupoix(densityCorrection, UMeanXy(I4 + 1)))
            {
                // The nonlinear diffusion is |grad(sqrt(rho)*nuTilde)|^2.
                // Its conservative form replaces the legacy density-gradient source.
                const real rho = UMeanXy(0);
                const Eigen::Matrix<real, dim, 1> correctedGradient = diffNu + (.5 * nuh / rho) * diffRho;
                source(I4 + 1) = rho * (P - D + correctedGradient.squaredNorm() * cb2 / sigma) / muRef;
            }
            else
                source(I4 + 1) = UMeanXy(0) * (P - D + diffNu.squaredNorm() * cb2 / sigma) / muRef -
                                 (UMeanXy(I4 + 1) * fn * muRef + mufPhy) / (UMeanXy(0) * sigma) * diffRho.dot(diffNu) / muRef;
        }
        else
            source(I4 + 1) = currentSAVersion
                                 ? -std::min(UMeanXy(0) * (std::min(P, 0.0) * 1 - D * 2) / muRef / (std::abs(UMeanXy(I4 + 1)) + verySmallReal), -verySmallReal)
                                 : -std::min(UMeanXy(0) * (P * 0 - D * 2) / muRef / (std::abs(UMeanXy(I4 + 1)) + verySmallReal), -verySmallReal);

        if constexpr (Diagnose)
        {
            if (!source.allFinite())
            {
#ifndef __CUDA_ARCH__
                std::cout << P << std::endl;
                std::cout << D << std::endl;
                std::cout << UMeanXy(0) << std::endl;
                std::cout << Sh << std::endl;
                std::cout << nuh << std::endl;
                std::cout << g << std::endl;
                std::cout << r << std::endl;
                std::cout << S << std::endl;
                std::cout << d << std::endl;
                std::cout << fnu2 << std::endl;
                std::cout << mufPhy << std::endl;
#endif
                DNDS_HD_assert(false);
            }
        }
    }

    /// Absolute-velocity gradients need no additional frame correction.
    /// Accept the legacy Euler integer at this boundary and route by enum.
    template <int dim, class TU, class TDiffU, class TSource, bool Diagnose = true, class DESSelection>
    DNDS_DEVICE_CALLABLE void GetSource_SA(TU &&state, TDiffU &&gradient, real muRef, real viscosity, real gamma,
                                           real wallDistance, real cDES, real hMax, DESSelection desMode,
                                           TSource &source, int rotationCorrection, int mode,
                                           const SAConfig &config, int version = 0,
                                           SADensityCorrection densityCorrection = SADensityCorrection::None)
    {
        static_assert(std::is_same_v<DESSelection, SAHybridMode> || std::is_same_v<DESSelection, int>);
        GetSource_SAWithVorticity<dim, TU, TDiffU, TSource, Diagnose>(std::forward<TU>(state), std::forward<TDiffU>(gradient),
                                                                      muRef, viscosity, gamma, wallDistance, cDES, hMax, static_cast<SAHybridMode>(desMode),
                                                                      source, rotationCorrection, mode, config, version, nullptr, densityCorrection);
    }
}
