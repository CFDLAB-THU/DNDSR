#pragma once

#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Implicit/PositivityReduction.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"

namespace DNDS::Cauchy
{
    struct RankLinearGeometry;
    struct CorrectionInput;
    class PolynomialVisit;
    class LocalNorm;
    class NonlinearOperators;

    /// Local kernels for one full-system correction. The controller owns the
    /// agreement between forecast and assembly, and between trial and commit.
    /// No trial may change accepted means before every candidate passes.
    struct LocalCorrection
    {
        NonlinearOperators &operators;
        std::array<real, 4> controls;
        bool forecastLimited, incrementLimited;
        std::function<AlphaStatistics()> forecast;
        std::function<void(AlphaStatistics)> acceptForecast;
        std::function<AlphaStatistics(const EquationDofs &)> trial;
        std::shared_ptr<LocalNorm> pressure;
        std::function<void()> validate;
        std::function<void(AlphaStatistics)> commit;
        std::shared_ptr<CorrectionInput> auxiliary = {};
    };

    /// Borrowed operands of an independent system. A held slot submits
    /// no matrix or increments. Exclusion is retained by the enclosing
    /// nonlinear and linear sessions through publication.
    struct IndependentRows
    {
        LinearProblemContext &matrix;
        DofLinearSolver &solver;
        OptionalRef<IterationChecks> checks;
        std::shared_ptr<LocalNorm> scaling;
        std::function<std::vector<real>()> observe;
    };

    /// One immutable linearization, valid through the group correction.
    /// Held domains still provide the physical means for remote donor rows.
    struct DomainLinearRows
    {
        const FiniteVolume &fv;
        const EquationDofs &state, &defect;
        const AuxiliaryValues &auxiliary;
        const ImplicitSettings &settings;
        real residualScale;
        std::function<void(LinearProblemContext &, JacobianAssemblyMap)> assemble;
        std::function<void(const EquationDofs &, const Linear::LinearIterationReport &)> apply;
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = {};
        Runtime::ExecutionStream stream{};
        std::shared_ptr<LocalCorrection> correction = {};
        std::optional<IndependentRows> independent = {};
        std::shared_ptr<PolynomialVisit> cycle = {};
        /// Preserve the simulation slot while this domain has no pending
        /// work at the current level. No solver, ticket or callback is copied.
        DomainLinearRows Held() const
        {
            return {fv, state, defect, auxiliary, settings, residualScale, {}, {}, workers, stream};
        }
    };

    /// Static row permutation, interface incidence and persistent increment halo.
    /// The standard LinearSolver owns all provider-specific setup and iteration.
    class RankLinearSystem
    {
        struct Data;
        std::unique_ptr<Data> _data;
        std::unique_ptr<Data> _endpoint;

    public:
        RankLinearSystem(const SimulationConfig &, const DomainPlacement &, std::vector<InterfaceDonorRow>, real stageTime = 0, std::shared_ptr<RankExecution> rank = {});
        ~RankLinearSystem();
        void SetGeometry(index domain, std::shared_ptr<const RankLinearGeometry> geometry);
        /// Prepare an independent graph with the current collective solve controls.
        /// The old graph remains usable until the caller publishes the replacement.
        std::unique_ptr<RankLinearSystem> WithDonors(const SimulationConfig &, std::vector<InterfaceDonorRow>, real time) const;
        /// A moving DITR endpoint can change both donor addresses and frames.
        void SetEndpoint(const SimulationConfig &, std::vector<InterfaceDonorRow>, real time);
        void UpdateTolerances(const ImplicitLinearSettings &);
        LinearWork Work() const;
        void Correct(const std::vector<DomainLinearRows> &, int coupledStage = 0);
    };
}
