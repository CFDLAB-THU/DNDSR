#include "Cauchy/Core/DomainPlacement.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Runtime/Communication/PreparedContextBatch.hpp"
#include <nlohmann/json.hpp>
#include <climits>
#include <deque>
#include <map>

namespace DNDS::Cauchy
{
    namespace
    {
        struct Membership
        {
            DNDS_RAW_POINTER(abi, "ordered group retained through MPI_Comm_create_group")
            MPI_Group members = MPI_GROUP_NULL;
            DNDS_RAW_POINTER(abi, "first domain communicator retained through duplication")
            MPI_Comm first = MPI_COMM_NULL;
            std::vector<size_t> domains;

            Membership() = default;
            Membership(const Membership &) = delete;
            Membership &operator=(const Membership &) = delete;
            ~Membership()
            {
                if (first != MPI_COMM_NULL)
                    MPI_Comm_free(&first);
                if (members != MPI_GROUP_NULL)
                    MPI_Group_free(&members);
            }
        };

        /// Blocking MPI provider boundary. Each member visits distinct
        /// groups in order of first appearance. The control communicator
        /// is private and a rank never overlaps calls using the same tag.
        void CreateGroups(DNDS_RAW_POINTER(abi, "private simulation control communicator") MPI_Comm control, std::deque<Membership> &groups)
        {
            for (auto &group : groups)
                if (MPI_Comm_create_group(control, group.members, 0, &group.first) != MPI_SUCCESS || group.first == MPI_COMM_NULL)
                    MPI::Abort(control, "failed to create domain communicator");
        }

        /// Each existing communicator produces at most one new namespace in
        /// a round. Double the available parents only after every independent
        /// membership has posted and completed. Slot numbers are local batch
        /// storage. Domain order within each membership determines matching.
        void DuplicateGroups(const std::deque<Membership> &groups, Runtime::PreparedContextBatch &copies,
                             std::vector<size_t> &slots)
        {
            size_t next = 0;
            for (size_t width = 1; width < slots.size(); width *= 2)
            {
                const size_t start = next;
                for (const auto &group : groups)
                {
                    const auto &domains = group.domains;
                    for (size_t i = width; i < std::min(domains.size(), 2 * width); ++i)
                    {
                        slots[domains[i]] = next;
                        if (i == width)
                            copies.Post(next, group.first);
                        else
                            copies.PostFromCompleted(next, slots[domains[i - width]]);
                        ++next;
                    }
                }
                if (next == start)
                    break;
                copies.Wait();
            }
        }
    }

    struct DomainPlacement::State
    {
        std::shared_ptr<Runtime::CommunicationContext> control;
        std::vector<DomainRankGroup> groups;
        std::vector<std::shared_ptr<Runtime::CommunicationContext>> contexts;
        int rank = 0, size = 0;
    };
    DomainPlacement::DomainPlacement(MPI_Comm simulation, std::vector<DomainRankGroup> groups)
    {
        DNDS_check_throw_info(simulation != MPI_COMM_NULL, "Cauchy needs a simulation communicator");
        auto state = std::make_shared<State>();
        state->control = Runtime::CommunicationContext::Duplicate(simulation);
        MPI_Comm_rank(simulation, &state->rank);
        MPI_Comm_size(simulation, &state->size);
        const auto control = state->control->Communicator();
        static constexpr auto invalid = "Cauchy domain groups are invalid or differ across simulation ranks";
        std::string serialized, reference;
        state->control->LocalStage([&]
                                   {
            DNDS_check_throw_info(ValidDomainRankGroups(groups, state->size), invalid);
            nlohmann::ordered_json description = nlohmann::ordered_json::array();
            for (const auto &group : groups)
                description.push_back({group.name, group.ranks});
            serialized = description.dump();
            DNDS_check_throw_info(serialized.size() <= INT_MAX, invalid); }, invalid);
        int length = int(serialized.size());
        MPI_Bcast(&length, 1, MPI_INT, 0, control);
        std::deque<Membership> local;
        std::vector<size_t> slots;
        Runtime::PreparedContextBatch copies(control);
        state->control->LocalStage([&]
                                   {
            DNDS_check_throw_info(length == int(serialized.size()), invalid);
            reference = serialized;
            state->contexts.resize(groups.size());
            Membership parent;
            DNDS_check_throw_info(MPI_Comm_group(control, &parent.members) == MPI_SUCCESS, "failed to inspect simulation membership");
            std::map<std::vector<int>, size_t> membership;
            size_t count = 0;
            for (size_t i = 0; i < groups.size(); ++i)
            {
                const auto &group = groups[i];
                if (RankInGroup(group, state->rank) < 0)
                    continue;
                const auto [entry, added] = membership.emplace(group.ranks, local.size());
                if (added)
                {
                    auto &record = local.emplace_back();
                    DNDS_check_throw_info(MPI_Group_incl(parent.members, int(group.ranks.size()), group.ranks.data(), &record.members) == MPI_SUCCESS,
                                          "failed to select domain membership");
                }
                local[entry->second].domains.push_back(i);
                ++count;
            }
            if (count > local.size())
            {
                slots.resize(groups.size());
                copies.Prepare(count - local.size());
            } }, invalid);
        MPI_Bcast(reference.data(), length, MPI_CHAR, 0, control);
        state->control->Preflight(serialized == reference, invalid);
        CreateGroups(control, local);
        DuplicateGroups(local, copies, slots);
        state->control->LocalStage([&]
                                   {
            for (auto &group : local)
            {
                state->contexts[group.domains.front()] = Runtime::CommunicationContext::AdoptPreparedChecked(group.first);
                for (size_t i = 1; i < group.domains.size(); ++i)
                    state->contexts[group.domains[i]] = copies.Take(slots[group.domains[i]]);
            } }, "Cauchy domain communicator publication failed");
        state->groups = std::move(groups);
        _state = std::move(state);
    }
    MPI_Comm DomainPlacement::Control() const { return _state->control->Communicator(); }
    std::shared_ptr<Runtime::CommunicationContext> DomainPlacement::ControlContext() const { return _state->control; }
    int DomainPlacement::Rank() const { return _state->rank; }
    int DomainPlacement::Size() const { return _state->size; }
    index DomainPlacement::DomainNumber() const { return index(_state->groups.size()); }
    const DomainRankGroup &DomainPlacement::Group(index domain) const
    {
        DNDS_check_throw_info(domain >= 0 && domain < DomainNumber(), "Cauchy domain index out of range");
        return _state->groups[domain];
    }
    int DomainPlacement::DomainRank(index domain) const
    {
        return RankInGroup(Group(domain), Rank());
    }
    int DomainPlacement::SimulationRank(index domain, int rank) const
    {
        const auto &ranks = Group(domain).ranks;
        DNDS_check_throw_info(rank >= 0 && rank < int(ranks.size()), "Cauchy domain rank out of range");
        return ranks[rank];
    }
    std::shared_ptr<Runtime::CommunicationContext> DomainPlacement::Context(index domain) const
    {
        Group(domain);
        DNDS_check_throw_info(_state->contexts[domain], "rank is not a member of this Cauchy domain");
        return _state->contexts[domain];
    }
    std::vector<index> DomainPlacement::LocalDomains() const
    {
        std::vector<index> result;
        for (index domain = 0; domain < DomainNumber(); ++domain)
            if (_state->contexts[domain])
                result.push_back(domain);
        return result;
    }
}
