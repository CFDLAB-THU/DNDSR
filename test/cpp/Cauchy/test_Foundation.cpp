#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Algebra/DofBundle.hpp"
#include <atomic>
#include <numeric>
#include <thread>

namespace C = DNDS::Cauchy;
namespace A = DNDS::Algebra;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static int rank, size;
namespace
{
    struct PlacementProbe
    {
        bool enabled = false, repeatedParent = false;
        int created = 0;
        std::vector<MPI_Comm> pending;
        std::vector<int> widths;
    };
    thread_local PlacementProbe placementProbe;
}
extern "C" int MPI_Comm_create_group(MPI_Comm comm, MPI_Group group, int tag, MPI_Comm *result)
{
    if (placementProbe.enabled)
        ++placementProbe.created;
    return PMPI_Comm_create_group(comm, group, tag, result);
}
extern "C" int MPI_Comm_idup(MPI_Comm comm, MPI_Comm *copy, MPI_Request *request)
{
    if (placementProbe.enabled)
    {
        auto &parents = placementProbe.pending;
        placementProbe.repeatedParent |= std::find(parents.begin(), parents.end(), comm) != parents.end();
        parents.push_back(comm);
    }
    return PMPI_Comm_idup(comm, copy, request);
}
extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (placementProbe.enabled)
    {
        placementProbe.widths.push_back(count == int(placementProbe.pending.size()) ? count : -1);
        placementProbe.pending.clear();
    }
    return PMPI_Waitall(count, requests, statuses);
}

static std::vector<int> AllRanks()
{
    std::vector<int> result(size);
    std::iota(result.begin(), result.end(), 0);
    return result;
}
TEST_CASE("Cauchy configuration preflight coordinates invalid or differing rank inputs")
{
    const auto config = C::SimulationConfig::ResolveCollective(C::Json::object(), MPI_COMM_WORLD);
    REQUIRE(config.Domains().size() == 1);
    CHECK(config.Domains()[0].placement.ranks == AllRanks());
    C::Json bad = C::Json::object();
    if (rank == 0)
        bad["defaults"]["execution"]["device"] = "cuda";
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(bad, MPI_COMM_WORLD));
    if (size > 1)
    {
        C::Json different = C::Json::object();
        different["defaults"]["equation"]["gamma"] = rank == 0 ? 1.4 : 1.5;
        CHECK_THROWS(C::SimulationConfig::ResolveCollective(different, MPI_COMM_WORLD));
    }
    CHECK_NOTHROW(C::SimulationConfig::ResolveCollective(C::Json::object(), MPI_COMM_WORLD));
}
TEST_CASE("Domain execution contexts retain named lanes and backend lifetime")
{
    for (const int workers : {0, 2})
    {
        C::ExecutionSettings settings;
        settings.hostThreads = workers;
        settings.checkAccess = true;
        std::optional<C::DomainExecutionContext> retained;
        {
            C::DomainExecutionContext context(settings);
            CHECK(context.Engine().Owns(context.ComputeStream()));
            CHECK(context.Engine().Owns(context.CommunicationStream()));
            CHECK(context.Engine().ChecksAccess());
            retained.emplace(context);
        }
        std::atomic<int> state{0};
        retained->Engine().Submit(retained->ComputeStream(),
                                  [&](R::ExecutionContext)
                                  { state = 1; });
        retained->CommunicationStream().WaitFor(
            retained->ComputeStream().Record());
        retained->Engine().Submit(retained->CommunicationStream(),
                                  [&](R::ExecutionContext)
                                  { state = state == 1 ? 2 : -1; });
        retained->ComputeStream().WaitFor(
            retained->CommunicationStream().Record());
        retained->Engine().Submit(retained->ComputeStream(),
                                  [&](R::ExecutionContext)
                                  { state = state == 2 ? 3 : -2; });
        retained->Synchronize();
        CHECK(state.load() == 3);
    }
    C::ExecutionSettings settings;
    settings.device = "unavailable-backend";
    CHECK_THROWS(C::DomainExecutionContext(settings));
}
TEST_CASE("Prepared operator records retain their owners through execution retirement")
{
    struct Prepared
    {
        std::shared_ptr<std::atomic<int>> result;
        std::vector<R::ScheduledBufferAccess> Accesses() const { return {}; }
        void Launch(R::ExecutionContext context)
        {
            DNDS_assert(context.device == R::Device::Host());
            result->store(1);
        }
        void Retire(std::exception_ptr error) noexcept
        {
            result->store(error ? -1 : result->load() == 1 ? 2
                                                           : -2);
        }
    };
    for (const int workers : {0, 2})
    {
        R::EagerEngine engine(workers, std::make_shared<R::AccessTrackingContext>());
        C::OperatorSchedule schedule(engine, engine.CreateCPUStream(), engine.CreateCPUStream(), true);
        auto result = std::make_shared<std::atomic<int>>(0);
        auto prepared = std::make_shared<Prepared>(Prepared{result});
        std::weak_ptr<Prepared> retained = prepared;
        schedule.SubmitPrepared(std::move(prepared));
        schedule.Join();
        CHECK(result->load() == 2);
        CHECK(retained.expired());
    }
}
TEST_CASE("Imported interface completions progress on the controller and retain receiver resources")
{
    struct ControllerCompletion final : R::StreamEvent::State
    {
        const std::thread::id controller = std::this_thread::get_id();
        std::atomic<bool> allowed{false};
        mutable std::atomic<bool> done{false};
        bool Ready() const override
        {
            if (allowed && std::this_thread::get_id() == controller)
                done = true;
            return done;
        }
        void Wait() const override
        {
            DNDS_check_throw_info(Ready(), "mock completion needs controller progress");
        }
    };
    for (const int workers : {0, 2})
        for (const bool consume : {false, true})
            for (const bool closeFirst : {false, true})
            {
                CAPTURE(workers);
                CAPTURE(consume);
                CAPTURE(closeFirst);
                C::ExecutionSettings settings;
                settings.hostThreads = workers;
                auto event = std::make_shared<ControllerCompletion>();
                auto value = std::make_shared<int>(17);
                const std::weak_ptr<int> lifetime = value;
                std::atomic<int> published{0};
                std::atomic<int> publications{0};
                {
                    C::DomainExecutionContext context(settings);
                    C::QueuedEvaluationDependency dependency;
                    dependency.completion = R::StreamEvent(event);
                    dependency.owner = value;
                    dependency.publish = [value, &published, &publications]
                    { published = *value; ++publications; };
                    context.SetEvaluationDependency(std::move(dependency));
                    value.reset();
                    CHECK_FALSE(lifetime.expired());
                    if (consume)
                    {
                        auto incoming = context.AcquireEvaluationDependency();
                        REQUIRE(incoming);
                        const auto record = std::make_shared<C::QueuedEvaluationDependency>(std::move(*incoming));
                        context.ComputeStream().WaitFor(record->completion);
                        context.Engine().Submit(context.ComputeStream(),
                                                [record](R::ExecutionContext)
                                                { record->publish(); });
                    }
                    CHECK(published == 0);
                    event->allowed = true;
                    if (consume)
                    {
                        context.Synchronize();
                        CHECK(published == 17);
                        // A nested finest evaluation obtains the same latest
                        // packet without rerunning its publication side effects.
                        const auto again = context.AcquireEvaluationDependency();
                        REQUIRE(again);
                        again->publish();
                        CHECK(publications == 1);
                    }
                    // An explicitly drained engine is closed to new stream events.
                    // Pending receiver publication still belongs to this context.
                    if (closeFirst)
                    {
                        context.Engine().Close();
                        CHECK(context.Engine().IsClosed());
                    }
                    // Unconsumed accepted work is completed by context teardown.
                }
                CHECK(published == 17);
                CHECK(publications == 1);
                CHECK(lifetime.expired());
            }
}
TEST_CASE("Cauchy domain placement preserves rank namespaces and isolates shared groups")
{
    auto reverse = AllRanks();
    std::reverse(reverse.begin(), reverse.end());
    C::DomainPlacement placement(MPI_COMM_WORLD, {{"flow", AllRanks()}, {"reverse", reverse}});
    CHECK(placement.LocalDomains() == std::vector<I>{0, 1});
    CHECK(placement.DomainRank(0) == rank);
    CHECK(placement.DomainRank(1) == size - rank - 1);
    for (int r = 0; r < size; ++r)
        CHECK(placement.SimulationRank(1, r) == size - r - 1);
    int relation;
    MPI_Comm_compare(placement.Context(0)->Communicator(), placement.Context(1)->Communicator(), &relation);
    CHECK(relation != MPI_IDENT);
    CHECK_THROWS(placement.Group(-1));
    CHECK_THROWS(placement.SimulationRank(0, size));
    CHECK_THROWS(C::DomainPlacement(MPI_COMM_WORLD, {{"bad", {size}}}));
    CHECK_THROWS(C::DomainPlacement(MPI_COMM_WORLD, {{"duplicate", {0, 0}}}));
    CHECK_THROWS(C::DomainPlacement(MPI_COMM_WORLD, {{"same", {0}}, {"same", {0}}}));
    if (size > 1)
        CHECK_THROWS(C::DomainPlacement(MPI_COMM_WORLD, {{rank == 0 ? "left" : "right", AllRanks()}}));
}
TEST_CASE("Placement doubles isolated contexts for repeated ordered memberships in shared rounds")
{
    if (size < 2)
        return;
    MPI_Comm reversed = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, 0, -rank, &reversed);
    {
        const int parent = size - 1 - rank;
        // A and C have the same members in opposite orders. B is a singleton.
        // Ranks after the first two have no domain and enter no subgroup.
        const std::vector<C::DomainRankGroup> groups{
            {"A1", {1, 0}}, {"A2", {1, 0}}, {"B1", {0}}, {"A3", {1, 0}}, {"C1", {0, 1}}, {"B2", {0}}, {"A4", {1, 0}}, {"B3", {0}}, {"C2", {0, 1}}};
        auto invalid = groups;
        if (parent == 0)
            invalid[1].ranks = {0, 1};
        placementProbe = {};
        placementProbe.enabled = true;
        CHECK_THROWS(C::DomainPlacement(reversed, invalid));
        CHECK(placementProbe.created == 0);
        CHECK(placementProbe.pending.empty());
        CHECK(placementProbe.widths.empty());
        C::DomainPlacement placement(reversed, groups);
        placementProbe.enabled = false;
        const int expected = parent == 0 ? 3 : parent == 1 ? 2
                                                           : 0;
        CHECK(placementProbe.created == expected);
        CHECK_FALSE(placementProbe.repeatedParent);
        CHECK(placementProbe.pending.empty());
        // First duplicate A, B and C together. Then duplicate both existing
        // A handles alongside B's first handle, without a same-parent pair.
        CHECK(placementProbe.widths == std::vector<int>(expected ? 2 : 0, expected));
        std::vector<MPI_Comm> contexts;
        std::vector<std::shared_ptr<const int>> tags;
        std::vector<MPI_Request> requests(groups.size(), MPI_REQUEST_NULL);
        std::vector<int> sums(groups.size());
        for (size_t i = 0; i < groups.size(); ++i)
        {
            const int member = C::RankInGroup(groups[i], parent);
            if (member < 0)
            {
                CHECK_THROWS(placement.Context(i));
                continue;
            }
            const auto context = placement.Context(i);
            CHECK(context->ChecksCollectivePreflight());
            const DNDS::MPIInfo mpi(context->Communicator());
            CHECK(mpi.rank == member);
            CHECK(mpi.size == int(groups[i].ranks.size()));
            CHECK(std::find(contexts.begin(), contexts.end(), mpi.comm) == contexts.end());
            contexts.push_back(mpi.comm);
            tags.push_back(context->Reserve(7));
            sums[i] = int(i + 1);
            MPI_Iallreduce(MPI_IN_PLACE, &sums[i], 1, MPI_INT, MPI_SUM, mpi.comm, &requests[i]);
        }
        MPI_Waitall(int(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
        for (const auto domain : placement.LocalDomains())
            CHECK(sums[domain] == int((domain + 1) * groups[domain].ranks.size()));
    }
    MPI_Comm_free(&reversed);
}
TEST_CASE("Named coupled DOF blocks preserve layout independence subset algebra and owned norms")
{
    auto context = std::make_shared<R::CommunicationContext>(MPI_COMM_WORLD);
    A::DofSpace space(context, size > 1 && rank == 0 ? 0 : 7, 3, "cells");
    A::DofBundle state(space);
    state.Add("flow", A::DofField<double>(space, R::RowLayout::Dense(0, 5)));
    state.Add("species", A::DofField<double>(space, R::RowLayout::ColMajor(0, 11, {8, 1})));
    state.Fill(2);
    auto copy = state.Clone();
    copy.Fill(9, {"species"});
    copy.Axpy(3, state, {"flow"});
    const double cells = 7 * (size > 1 ? size - 1 : 1);
    CHECK(copy.DotGlobal(state, {"flow"}) == doctest::Approx(cells * 5 * 8 * 2));
    CHECK(copy.DotGlobal(state, {"species"}) == doctest::Approx(cells * 11 * 9 * 2));
    // Poison ghost values numerically; owned norms must remain unchanged.
    {
        auto w = copy.Block("flow").Ghost().Write();
        for (I iRow = 0; iRow < 3; ++iRow)
            for (I j = 0; j < 5; ++j)
                w.View()(iRow, j) = 1e30;
    }
    CHECK(copy.DotGlobal(state, {"flow"}) == doctest::Approx(cells * 5 * 8 * 2));
    CHECK_THROWS(copy.Fill(0, {"flow", "missing"}));
    CHECK_THROWS(copy.Fill(0, {"flow", "flow"}));
    CHECK_THROWS(copy.Add("flow", A::DofField<double>(space, 5)));
    CHECK_THROWS(copy.Add("alias", copy.Block("flow")));
    CHECK(copy.DotGlobal(state, {"flow"}) == doctest::Approx(cells * 5 * 8 * 2));
}
int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int result = context.run();
    DNDS::MPI::Finalize();
    return result;
}
