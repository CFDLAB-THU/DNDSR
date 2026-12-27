#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    class RankExecution;
    /// Internal controller for unpublished spatial plans. Slots are ordered
    /// as in DomainPlacement, including omissions on nonmember ranks. The
    /// equation and optional transfer sources live through Build.
    class FiniteVolumePreparation
    {
    public:
        /// The source and detached transfer remain live until all new plans
        /// have been admitted. Only the migrate policy may read source caches.
        struct Redistribution
        {
            const FiniteVolume &source;
            CFV::DerivedDataTransfer &transfer;
            CFV::DerivedDataPolicy policy;
            Runtime::ExecutionContext context;
            Diagnostics::SetupProgress progress;
        };
        static std::vector<std::optional<FiniteVolume>> Redistribute(
            const Runtime::CommunicationContext &control, const std::shared_ptr<RankExecution> &rank,
            std::vector<std::optional<Redistribution>> requests);

        struct Input
        {
            PreparedDomainGeometry geometry;
            DomainSettings settings;
            const EquationSystem &equation;
            Diagnostics::SetupProgress progress;
            std::shared_ptr<Runtime::CommunicationWorker> worker;
            /// An immersed stage can reuse metrics on the same support.
            /// Reconstruction always comes from the common operator phase.
            std::optional<CFV::FiniteVolumePlan> preparedMetrics{};
            OptionalRef<const Redistribution> redistribution;
            OptionalRef<real> seconds = nullptr; ///< Owner's setup time, excluding shared agreement.
        };
        static std::vector<std::optional<FiniteVolume>> Build(
            const MPIInfo &control, std::vector<std::optional<Input>> inputs);
        static std::vector<std::optional<FiniteVolume>> Build(
            const Runtime::CommunicationContext &control, RankExecution &rank, std::vector<std::optional<Input>> inputs);

        /// Only the local zone IDs and physical condition table are
        /// needed. A settled mask may remove a complete configured zone.
        struct BoundaryUsage
        {
            const BoundarySystem &conditions;
            const std::vector<int> &local;
            bool masked;
        };
        /// One sparse union for all slots, retaining the original slot
        /// indices on nonmembers. Returns the pressure-anchor predicate.
        static std::vector<uint8_t> AdmitBoundaries(
            const MPIInfo &control, const std::vector<std::optional<BoundaryUsage>> &inputs);

    private:
        struct Candidate;
        struct Execution
        {
            const Runtime::CommunicationContext &control;
            RankExecution &rank;
        };
        static std::vector<std::optional<FiniteVolume>> BuildImpl(
            const MPIInfo &control, std::vector<std::optional<Input>> inputs, std::optional<Execution> execution);
    };
}
