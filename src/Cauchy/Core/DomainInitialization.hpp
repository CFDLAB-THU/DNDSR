#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"

namespace DNDS::Cauchy
{
    struct DomainSetupTimings;
    /// Controller for the boundary between construction and numerical use.
    /// Only local groups construct domains. All control ranks finish the
    /// same initial-state admission, including ranks without a domain.
    class DomainInitialization final
    {
        friend class CheckpointBatch;
        /// A restart stages only the new stepper's midpoint. Its endpoint
        /// continues to use the already admitted trial buffers and solver.
        struct DetachedMiddle
        {
            EquationTimeStepper &stepper;
            std::optional<DomainCoupledStageOperator> &destination;
        };
        struct Input
        {
            size_t slot;
            Domain &domain;
            Diagnostics::SetupProgress progress;
            OptionalRef<real> seconds;
            std::optional<DetachedMiddle> restore{};
        };
        static void BindImmersed(Domain &);
        static bool BindStatistics(const MPIInfo &, const std::vector<Input> &);
        friend class Domain;
        static void ResetStatistics(Domain &);
        static bool RequiresMiddle(const EquationTimeStepper &, const DomainSettings &);
        static DomainCoupledStageOperator BuildMiddle(Domain &, EquationDofs &, const DomainSettings &);
        static void BindSpatial(const MPIInfo &, const std::vector<Input> &, size_t);
        /// One ordered set of endpoint and midpoint slots across control.
        /// Restored slots leave every published operator untouched.
        static void BindImplicit(const std::shared_ptr<Runtime::CommunicationContext> &, RankExecution &,
                                 const std::vector<Input> &, size_t,
                                 OptionalRef<const std::vector<std::optional<DomainSettings>>> migration = {});
        static void Complete(const std::shared_ptr<Runtime::CommunicationContext> &, RankExecution &,
                             const std::vector<Input> &, const std::vector<index> &membership, bool gauges, bool nccl);

    public:
        /// The admitted moving IBM tree may require collective preparation
        /// of a new operator. Only its stage controller may enter this path.
        static void BindMovingStage(Domain &);
        /// Local identity check shared by stage admission and migration.
        /// Never allocate or bind a replacement while visiting domains.
        static void CheckStage(Domain &);
        static void Standalone(Domain &, const Diagnostics::SetupProgress &);
        /// Migrate a set of detached, already placed domain candidates.
        /// All control ranks participate, including ranks with no candidates.
        static void Migrate(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                            const std::vector<std::unique_ptr<Domain>> &sources,
                            std::vector<std::unique_ptr<Domain>> &candidates,
                            const std::vector<OptionalRef<CFV::DerivedDataTransfer>> &transfers,
                            OptionalRef<const InterfaceCoupling> oldInterfaces, OptionalRef<InterfaceCoupling> newInterfaces);
        /// Joint initial and replacement construction. Resolve physical
        /// inputs on each rank before admitting any mesh provider. Keep all
        /// candidates private until initial means and bindings are accepted.
        static std::vector<std::unique_ptr<Domain>> Build(
            const SimulationConfig &, const DomainPlacement &, const std::shared_ptr<RankExecution> &,
            std::vector<std::optional<PreparedDomainGeometry>> sources,
            const std::vector<std::optional<Diagnostics::SetupProgress>> &progress = {},
            OptionalRef<std::vector<DomainSetupTimings>> timings = {});
    };
}
