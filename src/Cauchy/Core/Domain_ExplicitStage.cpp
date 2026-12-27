#include "Cauchy/Core/Domain.hpp"
#include "DNDS/Diagnostics/CommunicationAudit.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Cauchy/Core/TimeStageOperators.hpp"
namespace DNDS::Cauchy
{
    namespace R = Runtime;
    DNDS_LOCAL_OPERATOR ExplicitStageStatistics Domain::MeasureExplicit(const ExplicitStageCoefficients &coefficients)
    {
#ifdef DNDS_COMMUNICATION_AUDIT
        const Diagnostics::CommunicationAudit::Scope audit(Diagnostics::CommunicationAudit::Owner::Local, "Cauchy/SSPRK/MeasureExplicit");
#endif
        DNDS_check_throw_info(_state.coordinatedPrepared && !_state.stageGroup, "expected a prepared SSPRK stage");
        ExplicitStageStatistics result;
        result.faceFallbacks = _problem.finiteVolume.LocalFaceFallbacks(*_execution.workspace);
        if (!_execution.timeStages)
            _execution.timeStages.emplace(_problem.finiteVolume.Metrics(), _execution.ComputeStream().Context());
        if (_positivity && !_problem.equation.HasMixture() && !_problem.equation.HasRANS())
        {
            std::tie(result.reconstructedLimited, result.beta) = _problem.finiteVolume.LocalPositivityStats(*_execution.workspace);
            result.blend = _execution.timeStages->MeasureBlend({_execution.Engine(), _execution.ComputeStream()},
                                                               _state.initial, _state.trial, _state.residual, _problem.finiteVolume.LowOrderResidual(*_execution.workspace),
                                                               _problem.finiteVolume.ThermalConstraints(), coefficients);
        }
        return result;
    }

    DNDS_LOCAL_OPERATOR StepResult Domain::ApplyExplicit(const ExplicitStageCoefficients &coefficients, real stageTime, const ExplicitStageStatistics &decision)
    {
#ifdef DNDS_COMMUNICATION_AUDIT
        const Diagnostics::CommunicationAudit::Scope audit(Diagnostics::CommunicationAudit::Owner::Local, "Cauchy/SSPRK/ApplyExplicit");
#endif
        _lastFallbacks += decision.faceFallbacks;
        _lastCharacteristicFallbacks += _problem.finiteVolume.LastCharacteristicFallbacks(*_execution.workspace);
        if (_problem.equation.HasMixture() || _problem.equation.HasRANS())
        {
            _execution.timeStages->UpdateExtended({_execution.Engine(), _execution.ComputeStream()},
                                                  _state.initial, _state.residual, _state.trial, _problem.admissibility->RANS(), coefficients);
        }
        else
        {
            const auto &blend = decision.blend;
            if (!blend.safe[0] && !blend.safe[1])
                return StepResult::Rejected("global conservative PP blend requires admissible low-order stage; reduce dt");
            // A globally safe high endpoint uses no low-order correction.
            const real alpha = blend.safe[0] ? 1 : blend.alpha;
            _lastAlpha = std::min(_lastAlpha, alpha);
            _lastAlphaCells += blend.safe[0] ? 0 : blend.limited;
            _lastBetaCells += decision.reconstructedLimited;
            _lastBeta = std::min(_lastBeta, decision.beta);
            const auto low = _positivity ? OptionalRef<const EquationDofs>(_problem.finiteVolume.LowOrderResidual(*_execution.workspace))
                                         : OptionalRef<const EquationDofs>{};
            _execution.timeStages->UpdateFlow({_execution.Engine(), _execution.ComputeStream()},
                                              _state.initial, _state.residual, _state.trial, low, alpha, coefficients);
        }
        if (_problem.finiteVolume.HasRANSWallFunctionTargets())
            _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(), _state.trial, stageTime);
        if (!LocalAdmissible(_state.trial))
            return StepResult::Rejected("Cauchy SSPRK3 stage is inadmissible; accepted state unchanged");
        return {};
    }

}
