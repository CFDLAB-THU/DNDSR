#pragma once
#include "Cauchy/Core/RankExecution.hpp"
#include "RankLinearSystem.hpp"
#include "Cauchy/Core/NumericalParticipants.hpp"
#include "CUDA/RankAssembly.hpp"

namespace DNDS::Cauchy
{
    /// Retain the relocated slot pointers and the packed incidence order
    /// throughout all solves in a static epoch.
    class ResidentRankAssembly
    {
        struct Domain
        {
            Runtime::MetadataBuffer<index> rows, slots;
            Runtime::MetadataBuffer<const index *> starts;
            Runtime::MetadataBuffer<CUDA::Combined::Sample> samples;
            Runtime::MetadataBuffer<CUDA::Combined::Group> local, remote;
            InterfacePhysics physics;
        };
        std::vector<Domain> _domains;
        std::shared_ptr<RankExecution> _rank;
        Runtime::EagerEngine &_engine;
        Runtime::ExecutionStream _compute, _communication;
        Runtime::Array<int> _held, _error;
        Runtime::Array<real> _empty;
        using Field = LinearSolver::Field;

    public:
        ResidentRankAssembly(Runtime::Device device, index count, index owned, index width, std::shared_ptr<RankExecution> rank);
        void Place(index k, const std::vector<index> &rows, const std::vector<std::vector<index>> &slots,
                   std::vector<CUDA::Combined::Sample> samples, const DomainLinearRows &input);
        auto Context() const { return _compute.Context(); }
        auto Rows(index k) const { return _domains.at(k).rows.View(Context().device).data(); }
        auto Slots(index k) const { return _domains.at(k).starts.View(Context().device).data(); }
        LinearExecution Execution(const NumericalParticipants &participants, bool overlap, bool checks);
        void Gather(const std::vector<DomainLinearRows> &domains, Field &means, Field &rhs, LinearProblemContext &problem);
        void Accumulate(const std::vector<DomainLinearRows> &domains, Field &means, LinearProblemContext &problem, bool dependent);
        void Check();
        void Scatter(index k, const Field &solution, EquationDofs &increment, const Runtime::ExecutionStream &consumer);
    };
}
