#include "StaticTreeSizing.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        using Construction = DyadicTree::ConstructionBatch;
        using Contacts = DyadicTree::LeafContacts;
        using Clock = std::chrono::steady_clock;

        template <int dim>
        struct Scan
        {
            const StaticTreeSizing::Input<dim> &input;
            RootQueryGeometry<dim> geometry;
            std::vector<DyadicTree::DyadicNodeKey<dim>> keys;
            std::optional<SizeEvaluation<dim>> prepared;
            std::optional<SizeEnvelope> constant;
            std::vector<uint8_t> marks;
            bool settled = false;

            explicit Scan(const StaticTreeSizing::Input<dim> &in)
                : input(in), geometry(in.root, in.tree.Topology().Height())
            {
                const auto &r = input;
                SizeDetail::ValidateLimits(r.tree, r.root, r.settings);
                DNDS_check_throw_info(r.field, "missing static size field");
                if (!r.preparation)
                {
                    constant = Sizing::ConstantEnvelope<dim>(r.field);
                    if (constant)
                        (void)geometry.CellBounds(r.tree.Topology().Root());
                }
                r.contacts = {};
                r.counters = {};
                r.counters.peakLocalLeaves = uint64_t(r.tree.OwnedCount());
                r.counters.balance.mode = r.settings.balanceMode;
            }

            /// Only distributed support providers need the actual key list.
            DNDS_LOCAL_OPERATOR void Select()
            {
                keys.clear();
                const auto &tree = input.tree;
                keys.reserve(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    keys.push_back(tree.OwnedNode(row));
            }

            void Prepare(SizeEvaluationPhase phase)
            {
                const auto &r = input;
                auto lookup = r.preparation(r.tree, r.root, phase, keys, r.field, 1);
                prepared.emplace(r.tree, r.root, 1, std::move(lookup));
                ++r.counters.preparationBatches;
                r.counters.preparedKeys += keys.size();
            }

            // The owner has already finished any distributed support
            // query. Only the returned local box lookup is valid here.
            DNDS_LOCAL_OPERATOR void Evaluate(bool final)
            {
                const auto &r = input;
                if (prepared)
                    prepared->ValidateFor(r.tree, r.root, 1);
                const auto &field = prepared ? prepared->Field() : r.field;
                DNDS_check_throw_info(field, "missing prepared size field");
                auto &measured = r.counters;
                marks.assign(size_t(r.tree.OwnedCount()), 0);
                if (!final)
                    measured.localScannedLeaves += marks.size();
                for (index row = 0; row < r.tree.OwnedCount(); ++row)
                {
                    const auto node = r.tree.OwnedNode(row);
                    SizeEnvelope value;
                    if (constant)
                    {
                        ++measured.localConstantEvaluations;
                        value = *constant;
                    }
                    else
                    {
                        ++measured.localWorldBoxes;
                        ++measured.localProviderCalls;
                        const auto bounds = geometry.CellBounds(node);
                        Box<dim> box;
                        std::copy_n(bounds.lower.data(), dim, box.lower.begin());
                        std::copy_n(bounds.upper.data(), dim, box.upper.begin());
                        value = field(box);
                    }
                    DNDS_check_throw_info(value.version == 1 && value.lower >= r.settings.minimumSide &&
                                              value.upper >= value.lower && std::isfinite(value.upper),
                                          "size provider version/bounds/floor contract failed");
                    if (std::ldexp(r.root.side, -int(node.level)) <= value.lower)
                        continue;
                    DNDS_check_throw_info(!final, "final size support does not certify the balanced tree");
                    DNDS_check_throw_info(node.level < r.settings.maximumLevel,
                                          "requested BG size cannot satisfy depth and floor simultaneously");
                    marks[row] = 1;
                }
                prepared.reset();
            }

            DNDS_LOCAL_OPERATOR void Accept(Construction::Result &result, bool balance)
            {
                const auto &r = input;
                auto &measured = r.counters;
                auto &b = measured.balance;
                const auto &round = result.report;
                settled = !round.splits;
                if (settled)
                {
                    if (balance)
                    {
                        SizeDetail::ValidateLeafLevels(r.tree, r.settings.maximumLevel);
                        measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, b.peakLocalLeaves);
                    }
                    return;
                }
                r.contacts = {};
                r.tree = std::get<DyadicTree::DistributedDyadicTree<dim>>(std::move(result.tree));
                measured.migration += result.migration;
                measured.constructionRounds.push_back(round);
                if (balance)
                {
                    DNDS_check_throw_info(b.rounds < r.settings.balanceRoundLimit, "tree balance did not converge");
                    ++b.rounds;
                    b.localRefinements += std::count(marks.begin(), marks.end(), uint8_t(1));
                    b.migration += result.migration;
                    b.constructionRounds.push_back(round);
                    b.peakLocalLeaves = std::max({b.peakLocalLeaves, uint64_t(r.tree.OwnedCount()), round.peak});
                }
                else
                {
                    ++measured.refinementRounds;
                    measured.repartitionSeconds += round.migrationSeconds;
                    measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(r.tree.OwnedCount()));
                    if (!round.precut)
                        measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, round.peak);
                }
            }
        };

        struct SizingRounds
        {
            using Local = std::optional<std::variant<Scan<2>, Scan<3>>>;
            const std::shared_ptr<Runtime::CommunicationContext> &context;
            MPIInfo control;
            std::vector<Local> scans;
            std::vector<size_t> providers;
            std::vector<Construction::Slot> splits;
            std::vector<Contacts::Slot> contacts;

            explicit SizingRounds(const std::shared_ptr<Runtime::CommunicationContext> &ctx)
                : context(ctx), control(ctx->Communicator()) {}

            void Initialize(const std::vector<StaticTreeSizing::Slot> &slots)
            {
                MPI::LocalStage(control, [&]
                                {
                    scans.resize(slots.size());
                    splits.resize(slots.size());
                    contacts.resize(slots.size());
                    for (size_t i = 0; i < slots.size(); ++i)
                        if (slots[i])
                            std::visit([&](const auto &r)
                                       { scans[i].emplace(std::in_place_type<Scan<std::decay_t<decltype(r)>::dimension>>, r); }, *slots[i]); });
            }

            /// Only the import-specific field adapters enter this boundary.
            /// Local analytical fields do not communicate even on empty owners.
            void EvaluateFields(bool final)
            {
                MPI::LocalStage(control, [&]
                                {
                    providers.clear();
                    for (size_t i = 0; i < scans.size(); ++i)
                        if (scans[i])
                            std::visit([&](auto &s)
                                       {
                                if (!s.input.preparation || (!final && s.settled)) return;
                                s.Select();
                                providers.push_back(i); }, *scans[i]); });
                Setup::PrepareGroups(control, providers, [&](size_t i)
                                     { std::visit([&](auto &s)
                                                  { s.Prepare(final ? SizeEvaluationPhase::FinalLeaves : SizeEvaluationPhase::Leaves); }, *scans[i]); }, "distributed sizing provider failed on another group");
                MPI::LocalStage(control, [&]
                                {
                    for (auto &lane : scans)
                        if (lane)
                            std::visit([&](auto &s)
                                       { if (final ? bool(s.input.preparation) : !s.settled) s.Evaluate(final); }, *lane); });
            }

            void FindContacts()
            {
                MPI::LocalStage(control, [&]
                                {
                    for (size_t i = 0; i < scans.size(); ++i)
                    {
                        contacts[i].reset();
                        if (scans[i])
                            std::visit([&](auto &s)
                                       {
                                if (s.settled) return;
                                const auto &r = s.input;
                                constexpr int dim = std::decay_t<decltype(r)>::dimension;
                                contacts[i].emplace(Contacts::Input<dim>{r.tree, r.settings.balanceMode, r.periodic.Mask(),
                                                   65536, r.counters.balance.queries, s.marks, std::ref(r.contacts)}); }, *scans[i]);
                    } });
                Contacts::Build(context, contacts);
            }

            bool Split(bool balance)
            {
                MPI::LocalStage(control, [&]
                                {
                    for (size_t i = 0; i < scans.size(); ++i)
                    {
                        splits[i].reset();
                        if (scans[i])
                            std::visit([&](auto &s)
                                       {
                                if (s.settled) return;
                                const auto &r = s.input;
                                constexpr int dim = std::decay_t<decltype(r)>::dimension;
                                splits[i].emplace(Construction::Request<dim>{r.tree, s.marks, r.settings.construction}); }, *scans[i]);
                    } });
                auto results = Construction::Split(context, splits);
                int pending = 0;
                MPI::LocalStage(control, [&]
                                {
                    for (size_t i = 0; i < results.size(); ++i)
                        if (results[i])
                            std::visit([&](auto &s)
                                       {
                                s.Accept(*results[i], balance);
                                pending |= !s.settled; }, *scans[i]); });
                return MPI::AllreduceValue<MPI::Reduction::Max>(pending, control.comm) != 0;
            }

            void BeginBalance()
            {
                for (auto &lane : scans)
                    if (lane)
                        std::visit([](auto &s)
                                   {
                            s.settled = false;
                            s.input.counters.balance.peakLocalLeaves = uint64_t(s.input.tree.OwnedCount()); }, *lane);
            }
        };
    }

    void StaticTreeSizing::Run(const std::shared_ptr<Runtime::CommunicationContext> &context,
                               const std::vector<Slot> &slots)
    {
        SizingRounds rounds(context);
        rounds.Initialize(slots);
        do
        {
            rounds.EvaluateFields(false);
        } while (rounds.Split(false));
        const auto start = Clock::now();
        rounds.BeginBalance();
        do
        {
            rounds.FindContacts();
        } while (rounds.Split(true));
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        for (const auto &slot : slots)
            if (slot)
                std::visit([&](const auto &r)
                           { r.counters.balanceSeconds = elapsed; }, *slot);
        rounds.EvaluateFields(true);
    }
}
