#pragma once

#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/Core/PackedSums.hpp"

namespace DNDS::Cauchy
{
    class SpatialBatch;
    /// One table per linear graph. Index by the common domain ordinal even
    /// for disjoint groups. Held rows and absent members contribute identities.
    /// The numerical provider handles payload ranks only. Candidate admission
    /// always includes control-only ranks, before any local copies are issued.
    class CorrectionBatch final
    {
        std::shared_ptr<RankExecution> _rank;
        DomainPlacement _placement;
        std::vector<index> _local;
        std::shared_ptr<Runtime::CommunicationContext> _control;
        std::unique_ptr<PackedSums> _pressure;
        std::vector<bool> _forecast{false};
        bool _increment = false, _freeGauge = false, _refreshAuxiliary = false;
        std::shared_ptr<Runtime::CommunicationContext> _transfers;
        Runtime::Array<index> _zero, _counts, _limited;
        Runtime::Array<real> _one, _minima, _alpha;
        std::vector<std::shared_ptr<const Runtime::GlobalReductionBinding>> _statistics;

        void CheckControls(const std::vector<DomainLinearRows> &) const;
        void Combine(const std::vector<DomainLinearRows> &, bool forecast, std::vector<AlphaStatistics> &);

    public:
        CorrectionBatch(const SimulationConfig &, const DomainPlacement &, std::shared_ptr<RankExecution>);
        void Bind(const NumericalParticipants &);
        void Forecast(const std::vector<DomainLinearRows> &, index level = 0);
        void Apply(const std::vector<DomainLinearRows> &, const std::vector<const EquationDofs *> &increments);
    };

    /// Controller for separate matrices. Row numbers, preconditioners,
    /// convergence and reports stay independent. The controller groups
    /// requests at dependency boundaries, including disjoint memberships.
    class IndependentLinearSystems final
    {
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        IndependentLinearSystems(const SimulationConfig &, const DomainPlacement &, std::shared_ptr<RankExecution>, std::vector<index> components);
        ~IndependentLinearSystems();
        void SetLimits(const ImplicitSettings &settings);
        void Correct(const std::vector<DomainLinearRows> &, SpatialBatch &);

    private:
        void CorrectLevel(const std::vector<DomainLinearRows> &, index level);
    };
}
