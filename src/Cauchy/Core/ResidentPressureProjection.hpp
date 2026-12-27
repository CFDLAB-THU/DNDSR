#pragma once
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Core/NumericalParticipants.hpp"
#include "Cauchy/State/EquationDofs.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy
{
    /// One slot per local component. Each rank contributes one pair of
    /// scalars per slot, independently of its number of cells or domains.
    class ResidentPressureProjection
    {
        std::shared_ptr<RankExecution> _rank;
        Runtime::EagerEngine &_engine;
        Runtime::ExecutionStream _stream;
        std::shared_ptr<Runtime::CommunicationContext> _transfers;
        Runtime::Array<index> _slots;
        Runtime::Array<real> _local, _inbox, _sums, _delta;
        Runtime::Array<int> _error;
        std::optional<Runtime::TransferBinding> _gather, _scatter;

    public:
        template <class T>
        Runtime::Array<T> Upload(const std::vector<T> &values) const
        {
            Runtime::Array<T> host(Runtime::RowLayout::Dense(values.size(), 1));
            if (!values.empty())
            {
                auto lease = host.Write();
                std::copy(values.begin(), values.end(), lease.BorrowData());
            }
            return host.To(_stream.Context().device, _stream.Context());
        }
        ResidentPressureProjection(Runtime::Device device, const NumericalParticipants &participants,
                                   const Runtime::RowTransferPlan &route, const std::vector<index> &slots, index count, std::shared_ptr<RankExecution> rank);
        void Clear();
        void Accumulate(const CFV::FiniteVolumePlan &metrics, const EquationDofs &field,
                        const Runtime::Array<index> &keys, const Runtime::ExecutionStream &producer);
        /// Used only when choosing or validating a target at setup/restart.
        Runtime::Array<real> InitialSums() const;
        void Exchange();
        void Compute(const Runtime::Array<real> &target);
        void Offset(EquationDofs &state, const Runtime::Array<index> &keys, Runtime::EagerEngine &engine,
                    const Runtime::ExecutionStream &lane);
    };
}
