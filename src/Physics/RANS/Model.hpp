#pragma once

#include "Physics/RANS/Point.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include <Eigen/Core>
#include <array>

namespace DNDS::Physics::RANS
{
    NLOHMANN_JSON_SERIALIZE_ENUM(SADensityCorrection,
                                 {{SADensityCorrection::Unknown, nullptr}, {SADensityCorrection::None, "None"}, {SADensityCorrection::CatrisAupoixCons, "CatrisAupoixCons"}})
    NLOHMANN_JSON_SERIALIZE_ENUM(SAHybridMode,
                                 {{SAHybridMode::Unknown, nullptr}, {SAHybridMode::DDES, "DDES"}, {SAHybridMode::IDDES, "IDDES"}, {SAHybridMode::WMLES, "WMLES"}, {SAHybridMode::DES97, "DES97"}, {SAHybridMode::DDES, 0}, {SAHybridMode::IDDES, 1}, {SAHybridMode::WMLES, 2}, {SAHybridMode::DES97, 3}})
    NLOHMANN_JSON_SERIALIZE_ENUM(SSTHybridMode,
                                 {{SSTHybridMode::Unknown, nullptr}, {SSTHybridMode::F2Shielded, "F2Shielded"}, {SSTHybridMode::IDDES, "IDDES"}, {SSTHybridMode::WMLES, "WMLES"}})

    /// Physical closure controls, independent of mesh, equation allocation and
    /// nonlinear iteration. Existing kernel configurations retain their defaults.
    struct ModelSettings
    {
        std::string model = "none";
        real viscosityReference = 1, turbulentPrandtl = .9, turbulentSchmidt = .9;
        real desScale = veryLargeReal;
        SAHybridMode desMode = SAHybridMode::IDDES;
        int saVersion = 0;
        bool saRotationCorrection = true, useQCR = false;
        SADensityCorrection saDensityCorrection = SADensityCorrection::None;
        SAConfig sa;
        KOmegaConfig kOmega;
        KOmegaSSTConfig sst;
        SSTHybridMode sstHybridMode = SSTHybridMode::F2Shielded;
        RKEConfig realizableKE;
        DNDS_DECLARE_CONFIG(ModelSettings)
        {
            DNDS_FIELD(model, "none, SA, KOmegaWilcox, KOmegaSST, or RealizableKE");
            DNDS_FIELD(viscosityReference, "SA conservative variable scale: nuTilde = rhoNuTilde * viscosityReference / rho, in code units");
            DNDS_FIELD(turbulentPrandtl, "Turbulent heat conductivity uses cp*mu_t/Pr_t");
            DNDS_FIELD(turbulentSchmidt, "Turbulent species diffusivity uses mu_t/(rho*Sc_t)");
            DNDS_FIELD(desScale, "SA DES coefficient, legacy SST cell-length multiplier, or multiplier on the published SST-IDDES LES length. Above 100 disables SA DES and the SST IDDES and WMLES branches");
            config.field_schema(&T::desMode, "desMode", "SA hybrid mode; legacy integers 0 through 3 use the same order",
                                []() -> nlohmann::ordered_json
                                {
                                    return {{"default", "IDDES"},
                                            {"oneOf", {{{"type", "string"}, {"enum", {"DDES", "IDDES", "WMLES", "DES97"}}}, {{"type", "integer"}, {"minimum", 0}, {"maximum", 3}}}}};
                                });
            DNDS_FIELD(saVersion, "Euler SA variant: 0 current, 1 oldest legacy, 9001 historical sign-error reproduction");
            DNDS_FIELD(saRotationCorrection, "Euler SA-R production correction; supplied velocity is absolute");
            config.field_schema(&T::saDensityCorrection, "saDensityCorrection",
                                "SA density correction: None retains the original equations; CatrisAupoixCons applies conservative Catris–Aupoix diffusion on the nonnegative branch",
                                []() -> nlohmann::ordered_json
                                { return {{"type", "string"}, {"enum", {"None", "CatrisAupoixCons"}}, {"default", "None"}}; });
            DNDS_FIELD(useQCR, "Euler QCR correction of turbulent stress; disabled by default");
            config.field_section(&T::sa, "sa", "Spalart-Allmaras kernel controls");
            config.field_section(&T::kOmega, "kOmega", "Wilcox kernel controls");
            config.field_section(&T::sst, "sst", "Menter SST kernel controls");
            config.field_schema(&T::sstHybridMode, "sstHybridMode", "SST hybrid length: legacy F2 shielding, simplified SST-IDDES, or its geometric WMLES branch",
                                []() -> nlohmann::ordered_json
                                { return {{"type", "string"}, {"enum", {"F2Shielded", "IDDES", "WMLES"}}, {"default", "F2Shielded"}}; });
            config.field_section(&T::realizableKE, "realizableKE", "Realizable k-epsilon kernel controls");
        }
    };

    /// Setup-selected CPU closure. Calls the same source/diffusion functions as
    /// Euler, with no EOS, quadrature, wall search, MPI, clipping or allocation.
    /// Caller validates finite/admissible point inputs and positive molecular
    /// viscosity, density and wall distance before kernel execution. DES/SST
    /// sources additionally require positive mesh cellLength; transport and
    /// diffusion do not consume that metadata and permit zero for it.
    /// Numerical reconstruction, final state repair and wall BCs remain outside.
    /// This adapter is CPU-only; it is not an implicit device fallback.
    class Model
    {
        ModelSettings _settings;
        ModelKind _kind;
        PointParameters _parameters;
        std::array<real, 2> EvaluateSource(const Point &point, int mode) const;

    public:
        explicit Model(ModelSettings settings = {}, SSTProduction sstProduction = SSTProduction::FullStress);
        ModelKind Kind() const { return _kind; }
        const ModelSettings &Settings() const { return _settings; }
        /// Setup-frozen numeric payload. CUDA wrappers reject unsupported kinds
        /// before enqueuing; copying this value never retains a host model.
        const PointParameters &KernelParameters() const { return _parameters; }
        /// Status-returning point calls for numerical kernels. Supported SA and
        /// k-omega profiles share the device math; RealizableKE remains CPU-only.
        /// A nonnegative prepared viscosity overrides the pointwise closure.
        NumericalResult<TurbulentTransport> TryTransport(const Point &point, real preparedViscosity = -1) const noexcept;
        NumericalResult<std::array<real, 2>> TryDiffusionFlux(const Point &point, const Eigen::Vector3d &normal, real turbulentViscosity) const noexcept;
        NumericalResult<std::array<real, 2>> TrySource(const Point &point, int mode = 0) const noexcept;
        int ComponentNumber() const { return _kind == ModelKind::None ? 0 : _kind == ModelKind::SA ? 1
                                                                                                   : 2; }
        /// Stable logical component names; this metadata does not prescribe an
        /// Array grouping, storage layout or position relative to species.
        std::array<const char *, 2> ComponentNames() const;
        TurbulentTransport Transport(const Point &point) const;
        /// Positive molecular+turbulent normal diffusion of the RANS variables.
        /// Computes specific-variable gradients by the conservative chain rule.
        /// Normal is unit length. Flow stress/heat/species transport is separate.
        std::array<real, 2> DiffusionFlux(const Point &point, const Eigen::Vector3d &normal,
                                          real turbulentViscosity) const;
        std::array<real, 2> Source(const Point &point) const { return EvaluateSource(point, 0); }
        /// Euler's positive -dS/dU destruction approximation. It is not a full
        /// numerical derivative; do not negate it again when adding to a matrix.
        std::array<real, 2> ImplicitSourceDiagonal(const Point &point) const { return EvaluateSource(point, 1); }
    };
}
