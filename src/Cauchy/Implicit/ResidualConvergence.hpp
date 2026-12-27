#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "Cauchy/Physics/EquationSchema.hpp"

namespace DNDS::Cauchy
{
    /// Small rank-local policy over already globally reduced component norms.
    /// All components remain observable; selection only controls acceptance.
    /// One instance belongs to one solve, including a finest FAS solve. It
    /// performs no MPI and never changes residuals, corrections or tolerances.
    template <class Norms>
    class BasicResidualConvergence
    {
        const ImplicitSettings &_settings;
        Norms _initial{}, _reference{};
        struct Term
        {
            std::vector<index> components;
            std::optional<real> relative, absolute;
            bool disjunction = false;
        };
        std::vector<Term> _terms;
        bool _started = false, _accepted = false;
        real _ratio = 0, _relativeRatio = 0;

    public:
        /// Settings must be validated and outlive this policy.
        explicit BasicResidualConvergence(const ImplicitSettings &settings, const EquationSchema &schema, Norms prototype = {})
            : _settings(settings), _initial(prototype), _reference(prototype)
        {
            index width = 0;
            for (const auto &block : schema.blocks)
                width += index(block.components.size());
            DNDS_check_throw_info(width == index(prototype.size()), "residual norms differ from equation schema");
            for (const auto &term : settings.convergenceConditions)
                _terms.push_back({schema.ResolveComponents(term.components), term.relativeTolerance, term.absoluteTolerance, term.combine == "or"});
            if (_terms.empty())
            {
                const auto names = settings.ResolveResidualComponents(schema.AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure);
                _terms.push_back({schema.ResolveComponents(names), {}, {}, false});
                if (_terms.front().components.empty())
                    for (index i = 0; i < width; ++i)
                        _terms.front().components.push_back(i);
            }
        }
        void Observe(const Norms &residual, OptionalRef<const Norms> precedingStageMax = {})
        {
            DNDS_check_throw_info(residual.size() == _initial.size(), "residual component count changed");
            for (auto value : residual)
                DNDS_check_throw_info(std::isfinite(value) && value >= 0, "invalid global residual norm");
            if (!_started)
            {
                _initial = _reference = residual;
                if (precedingStageMax && _settings.residualReference == "stepRunningMaximum")
                {
                    DNDS_check_throw_info(precedingStageMax->size() == residual.size(), "preceding stage residual reference shape differs");
                    for (auto value : *precedingStageMax)
                        DNDS_check_throw_info(std::isfinite(value) && value >= 0, "invalid preceding stage residual reference");
                    _reference = *precedingStageMax;
                }
            }
            if (_settings.residualReference != "initial")
                for (index j = 0; j < index(residual.size()); ++j)
                    _reference[j] = std::max(_reference[j], residual[j]);
            _started = true;
            _accepted = true;
            _ratio = _relativeRatio = 0;
            // A condition is the intersection of its component tests. Fold
            // left, without precedence, using the same operations on ratios.
            for (const auto &term : _terms)
            {
                const auto absolute = term.absolute.value_or(_settings.absoluteTolerance);
                const auto relative = term.relative.value_or(_settings.relativeTolerance);
                bool accepted = true;
                real worst = 0;
                for (const auto j : term.components)
                {
                    const real target = std::max(absolute, relative * _reference[j]);
                    accepted = accepted && residual[j] <= target;
                    const auto ratio = [value = residual[j]](real denominator)
                    {
                        constexpr real limit = std::numeric_limits<real>::max();
                        if (denominator > 0)
                            return std::min(value / denominator, limit);
                        return value == 0 ? real(0) : limit;
                    };
                    worst = std::max(worst, ratio(target));
                    _relativeRatio = std::max(_relativeRatio, ratio(_reference[j]));
                }
                _accepted = term.disjunction ? (_accepted || accepted) : (_accepted && accepted);
                _ratio = term.disjunction ? std::min(_ratio, worst) : std::max(_ratio, worst);
            }
        }
        void Restore(const Norms &initial, const Norms &reference)
        {
            DNDS_check_throw_info(initial.size() == _initial.size() && reference.size() == _reference.size(),
                                  "restored residual reference shape differs");
            for (index j = 0; j < index(initial.size()); ++j)
                DNDS_check_throw_info(std::isfinite(initial[j]) && initial[j] >= 0 &&
                                          std::isfinite(reference[j]) && reference[j] >= initial[j],
                                      "invalid restored residual reference");
            _initial = initial;
            _reference = reference;
            _started = true;
            _accepted = false;
            _ratio = _relativeRatio = 0;
        }
        const Norms &Initial() const { return _initial; }
        const Norms &Reference() const { return _reference; }
        bool Accepted() const { return _started && _accepted; }
        real TargetRatio() const { return _ratio; }
        /// Maximum current/reference norm ratio over the acceptance components.
        real RelativeRatio() const { return _relativeRatio; }
    };
    using ResidualConvergence = BasicResidualConvergence<FlowState>;
}
