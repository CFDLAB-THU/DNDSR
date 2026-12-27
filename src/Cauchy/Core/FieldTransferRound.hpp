#pragma once

#include "Cauchy/Core/RankExecution.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include <exception>

namespace DNDS::Cauchy
{
    /// Submit every independent field across all local domain memberships.
    /// Drain all sends before discarding the temporary checkpoint or migration
    /// bindings. Control-only ranks join admission and completion with no fields.
    inline void ExchangeFieldRound(const Runtime::CommunicationContext &control, RankExecution &rank,
                                   const Runtime::FixedBindingBatch::Bindings &bindings)
    {
        std::vector<const Runtime::TransferBinding *> members;
        Runtime::StreamEvent producer;
        std::exception_ptr failure;
        try
        {
            for (const auto &slot : bindings)
                for (const auto &binding : slot)
                    members.push_back(&binding);
            producer = rank.Compute().Record();
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("field transfer preparation failed");
            failure = std::current_exception();
        }
        auto posted = Runtime::TransferBatch::SubmitAfter(control, rank.Engine(), rank.Communication(),
                                                          std::move(producer), members, failure);
        // All portable payloads here are Direct or HostPacked. Their sends
        // have been posted together. Retire MPI before waiting on native
        // events, and observe the entire round even on a completion error.
        for (bool portable : {true, false})
            for (auto &operation : posted)
            {
                if (operation.RequiresHostProgress() != portable)
                    continue;
                try
                {
                    operation.Wait();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("field transfer completion failed");
                    if (!failure)
                        failure = std::current_exception();
                }
            }
        control.LocalStage([&]
                           {
            if (failure)
                std::rethrow_exception(failure); }, "field transfer failed on another rank");
    }
}
