#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"

namespace DNDS::Cauchy
{
    /// One component datum per free pressure mode, shared by every domain
    /// and both linear routes. Only component fragments on this rank persist.
    class ConnectedPressureGauge
    {
        struct Data;
        std::shared_ptr<Data> _data;
        enum class Phase
        {
            Initial,
            Transferred,
            Stage,
            Probe,
            Means,
            Resume
        };
        using Candidates = std::vector<std::optional<Domain::CheckpointCandidate>>;
        void Project(Phase phase, int stage, OptionalRef<Candidates> candidates = {});
        ConnectedPressureGauge() = default;

    public:
        ConnectedPressureGauge(const SimulationConfig &, const DomainPlacement &,
                               const std::vector<std::unique_ptr<Domain>> &, const std::vector<InterfaceDonorRow> &,
                               OptionalRef<const ConnectedPressureGauge> previous = {});
        void ProjectStage(int stage) { Project(Phase::Stage, stage); }
        /// Project unpublished trial means before rebuilding their traces.
        void ProjectProbe() { Project(Phase::Probe, 0); }
        bool Enabled() const { return bool(_data); }
        /// Verify the stage graph without changing the accepted gauge.
        void ValidateStage(const SimulationConfig &, const std::vector<std::unique_ptr<Domain>> &,
                           const std::vector<InterfaceDonorRow> &) const;
        std::unique_ptr<ConnectedPressureGauge> PrepareRestart(Candidates &, bool resume) const;
        std::unique_ptr<ConnectedPressureGauge> Rebound(const std::vector<std::unique_ptr<Domain>> &) const;
    };
}
