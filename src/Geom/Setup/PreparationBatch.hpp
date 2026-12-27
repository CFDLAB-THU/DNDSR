#pragma once

#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <exception>

namespace DNDS::Geom::Setup
{
    /// Retain the first failure while completing every other scheduled
    /// membership. Each independent operation must already have coordinated
    /// failure within its own group. Call Agree once at the common boundary,
    /// even on a rank with no participating groups. No communication occurs
    /// when an error is recorded.
    class PreparationFailures final
    {
        std::exception_ptr _failure;

    public:
        void Record()
        {
            if (!_failure)
                _failure = std::current_exception();
        }
        /// Standalone mesh controllers may borrow an existing communicator
        /// without constructing a second Runtime communication context.
        template <size_t N>
        void Agree(const MPIInfo &control, const char (&message)[N]) const
        {
            MPI::LocalStage(control, [&]
                            { if(_failure) std::rethrow_exception(_failure); }, message);
        }
        template <size_t N>
        void Agree(const std::shared_ptr<Runtime::CommunicationContext> &coupling, const char (&message)[N]) const
        {
            coupling->LocalStage([&]
                                 { if(_failure) std::rethrow_exception(_failure); }, message);
        }
    };

    /// Controller boundary for independent setup providers. Every local
    /// subgroup follows the same global slot order. Each provider must
    /// establish its own group outcome and must not use the enclosing
    /// communicator between slots. Continue a later overlapping membership
    /// even when an earlier provider rejected its candidate.
    template <class Control, class Slots, class Prepare, size_t N>
    void PrepareGroups(const Control &control,
                       const Slots &slots, Prepare &&prepare, const char (&message)[N])
    {
        PreparationFailures failures;
        for (const auto &slot : slots)
        {
            try
            {
                prepare(slot);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure(message);
                failures.Record();
            }
        }
        failures.Agree(control, message);
    }
}
