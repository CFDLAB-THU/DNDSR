#pragma once

#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/Runtime/Communication/PreparedContextBatch.hpp"
#include <climits>
#include <array>
#include <map>

namespace DNDS::Runtime
{
    /// Prepare policy aliases in one agreed slot order. Earlier work must
    /// be drained. Members with zero owned rows still participate. Reuse
    /// existing namespaces and tag reservations. Only raw input groups
    /// without a managed context require a new namespace.
    struct CommunicationPolicies
    {
        struct Setting
        {
            std::shared_ptr<CommunicationContext> context;
            bool collectivePreflight = true;
            /// Set only for an admitted raw intracommunicator. A slot with
            /// neither a context nor a source excludes this rank.
            MPI_Comm duplicate = MPI_COMM_NULL;
            /// Optional bounded setup controls agreed with the policy.
            std::string protocol{};
        };

        static std::vector<std::shared_ptr<CommunicationContext>> Prepare(
            const MPIInfo &control, const std::vector<Setting> &settings)
        {
            const int count = settings.size() <= size_t(INT_MAX) ? int(settings.size()) : -1;
            std::array<int, 2> extent{count, -count};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, control.comm);
            DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1], "communication policy slot counts differ");
            std::vector<MPI::GroupDescription> descriptions;
            PreparedContextBatch copies(control.comm);
            MPI::LocalStage(control, [&]
                            {
                descriptions.resize(settings.size());
                copies.Prepare(settings.size());
                std::map<MPI_Comm, size_t> namespaces;
                for (size_t i=0; i<settings.size(); ++i)
                {
                    const auto &entry=settings[i];
                    if (!entry.context && entry.duplicate == MPI_COMM_NULL) continue;
                    DNDS_check_throw_info(!entry.context || entry.duplicate == MPI_COMM_NULL,
                                          "communication policy has two sources");
                    const MPIInfo mpi(entry.context ? entry.context->Communicator() : entry.duplicate);
                    int inter = 0;
                    DNDS_check_throw_info(MPI_Comm_test_inter(mpi.comm, &inter) == MPI_SUCCESS && !inter,
                                          "communication policy requires an intracommunicator");
                    auto &desc=descriptions[i];
                    desc.members=mpi.size;
                    desc.leader=mpi.rank==0;
                    desc.bytes=entry.collectivePreflight ? "checked/" : "local/";
                    // Repeated sources must agree on collective posting order.
                    desc.bytes+=entry.context ? "alias/" : "copy/";
                    desc.bytes+=std::to_string(namespaces.emplace(mpi.comm,i).first->second)+"/";
                    for (auto rank:MPI::ControlRanks(mpi.comm,mpi.size,control.comm))
                        desc.bytes+=std::to_string(rank)+",";
                    desc.bytes+="/"+entry.protocol;
                } });
            MPI::AgreeGroupDescriptions(control, descriptions);
            for (size_t i = 0; i < settings.size(); ++i)
                copies.Post(i, settings[i].duplicate);
            copies.Wait();
            std::vector<std::shared_ptr<CommunicationContext>> result;
            MPI::LocalStage(control, [&]
                            {
                result.resize(settings.size());
                for(size_t i=0; i<settings.size(); ++i)
                    if (const auto &entry=settings[i]; entry.context || entry.duplicate != MPI_COMM_NULL)
                    {
                        auto alias=entry.context ? std::make_shared<CommunicationContext>(*entry.context) : copies.Take(i);
                        alias->_collectivePreflight=entry.collectivePreflight;
                        result[i]=std::move(alias);
                    } });
            return result;
        }
    };
}
