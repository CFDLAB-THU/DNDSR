#pragma once

#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"

namespace DNDS::Cauchy
{
    /// Geometry uses control ranks. A control-only process has no CUDA
    /// context, numerical rows or NCCL communicator. Compress peer lists
    /// once at setup, preserving the order of each peer's requests.
    class NumericalParticipants
    {
        std::shared_ptr<Runtime::CommunicationContext> _control, _payload;
        std::vector<int> _peers;
        std::shared_ptr<Runtime::TransferProvider> _provider;
        bool _cuda = false;

    public:
        NumericalParticipants(std::shared_ptr<Runtime::CommunicationContext> control,
                              std::optional<Runtime::Device> local, bool nccl);
        bool UsesCUDA() const { return _cuda; }
        bool Participates() const { return bool(_payload); }
        int Owner(uint64_t hash) const { return _peers.at(hash % _peers.size()); }
        const auto &Context() const { return _payload; }
        const auto &Provider() const { return _provider; }
        std::optional<Runtime::RowTransferPlan> Compact(const Runtime::RowTransferPlan &route) const;
        /// Compress independent routes in one peer-count exchange. Control-only
        /// ranks join admission with empty endpoints and receive no payload plans.
        std::vector<Runtime::RowTransferPlan> CompactBatch(std::vector<Runtime::RowTransferPlan> routes) const;
    };
}
