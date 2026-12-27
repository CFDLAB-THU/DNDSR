#include "StaticTreeSizing.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "WallContactBatch.hpp"
#include "SizeContributionBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        using Construction = DyadicTree::ConstructionBatch;
        using Contacts = DyadicTree::LeafContacts;
        using Clock = std::chrono::steady_clock;

        /// A span may cross a construction recut. Route to exactly the
        /// current nonempty owners. The wire uses the inclusive last index
        /// so a height-21 octree may end at the exclusive value 2^63.
        struct Intervals : Setup::MeshMember
        {
            using Span = StaticTreeSizing::Imports::Span;
            struct Input
            {
                const Runtime::CommunicationContext &context;
                const std::vector<uint64_t> &cuts;
                const std::vector<Span> &source;
                std::vector<Span> &local;
            };
            const Input &in;
            std::vector<Setup::MeshRecord> outgoing, received;
            explicit Intervals(const Input &input) : MeshMember(MPIInfo(input.context.Communicator())), in(input) {}
            std::string Describe() const { return "certified-interior"; }
            DNDS_LOCAL_OPERATOR void Route()
            {
                const auto &cuts = in.cuts;
                for (const auto &span : in.source)
                {
                    DNDS_check_throw_info(span[0] < span[1] && span[1] <= cuts.back(), "invalid certified SFC interval");
                    auto peer = std::upper_bound(cuts.begin(), cuts.end(), span[0]) - cuts.begin() - 1;
                    for (; peer < mpi.size && cuts[peer] < span[1]; ++peer)
                        if (cuts[peer] < cuts[peer + 1])
                            outgoing.push_back({int(peer), index(span[0]), index(span[1] - 1)});
                }
            }
            DNDS_LOCAL_OPERATOR void Accept()
            {
                auto &local = in.local;
                local.clear();
                for (const auto &r : received)
                    local.push_back({uint64_t(r.key), uint64_t(r.value) + 1});
                // Mesh ranks can be permuted relative to the control order.
                std::sort(local.begin(), local.end());
            }
        };
        using InteriorSlot = std::optional<Intervals::Input>;

        template <int dim>
        struct Scan
        {
            const StaticTreeSizing::Input<dim> &input;
            RootQueryGeometry<dim> geometry;
            std::vector<StaticTreeSizing::Imports::Span> interior;
            std::vector<real> materialCaps, wallCaps;
            std::vector<uint8_t> touched;
            WallDetail::ContactCounters bands, surface;
            std::optional<SizeEnvelope> constant;
            std::vector<uint8_t> marks;
            bool settled = false;

            explicit Scan(const StaticTreeSizing::Input<dim> &in)
                : input(in), geometry(in.root, in.tree.Topology().Height())
            {
                const auto &r = input;
                SizeDetail::ValidateLimits(r.tree, r.root, r.settings);
                DNDS_check_throw_info(r.field, "missing static size field");
                if (!r.imports.Distributed())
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

            /// Describe local support without submitting a transfer. A
            /// contact-only seed and a wider sizing band are independent
            /// tests. Their two radius policies share a transport round.
            DNDS_LOCAL_OPERATOR void Select(SizeContributionBatch::Slot &volume, WallContactBatch::Slot &band,
                                            WallContactBatch::Slot &seed, InteriorSlot &spans)
            {
                const auto &r = input;
                const auto &in = r.imports;
                const auto &tree = r.tree;
                const auto n = size_t(tree.OwnedCount());
                ++r.counters.preparationBatches;
                r.counters.preparedKeys += n;
                if (in.material)
                    volume.emplace(SizeContributionBatch::Input<dim>{tree, r.root, in.contributions, in.background,
                                                                     bool(r.periodic.Mask()), r.settings.sizingRoute, materialCaps});
                if (!in.wall)
                    return;
                if (!in.rules.empty())
                {
                    wallCaps.assign(n, in.background);
                    band.emplace(WallContactBatch::Input<dim>{tree, r.root, *in.wall, in.facets, in.budget, false,
                                                              [&in](index id, real error) -> std::optional<real>
                                                              {
                                                                  const auto it = in.rules.find(id);
                                                                  if (it == in.rules.end())
                                                                      return {};
                                                                  return ElementsGeometry::NonnegativeSumUpper(it->second.band, error);
                                                              },
                                                              [this, &in](index row, index body, bool, real)
                                                              {
                                                                  wallCaps[row] = std::min(wallCaps[row], in.rules.at(body).cap);
                                                              },
                                                              bands});
                }
                if (in.seed)
                {
                    touched.assign(n, 0);
                    seed.emplace(WallContactBatch::Input<dim>{tree, r.root, *in.wall, in.facets, in.budget, false,
                                                              [](index, real error) -> std::optional<real>
                                                              { return error; },
                                                              [this](index row, index, bool, real)
                                                              { touched[row] = 1; }, surface});
                }
                else if (in.exclude)
                    spans.emplace(Intervals::Input{*tree.Context(), tree.Directory().Cuts(), in.spans, interior});
            }

            /// Evaluate only completed owner rows. A certified interior
            /// overrides all volume and band caps. Analytical contacts
            /// still apply when seed cells miss the imported surface.
            DNDS_LOCAL_OPERATOR void Evaluate(bool final)
            {
                const auto &r = input;
                const auto &in = r.imports;
                const auto &field = r.field;
                size_t span = 0;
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
                        if (in.material)
                            value.lower = std::min(value.lower, materialCaps.at(row));
                        if (!wallCaps.empty())
                            value.lower = std::min(value.lower, wallCaps.at(row));
                        if (in.seed && !touched.at(row))
                            value = {in.background, in.background, 1};
                        if (!interior.empty())
                        {
                            const auto cell = r.tree.Codec().Interval(node);
                            while (span < interior.size() && interior[span][1] <= cell.begin)
                                ++span;
                            if (span < interior.size() && interior[span][0] <= cell.begin && cell.end <= interior[span][1])
                                value = {in.background, in.background, 1};
                        }
                        if (in.exclude && (in.wall || in.material))
                            for (const auto &body : r.analytical)
                            {
                                const auto relation = SolidDetail::Query(body, bounds);
                                if (relation == RegionBoxRelation::Inside)
                                {
                                    value = {in.background, in.background, 1};
                                    break;
                                }
                                if (in.contact > 0 && relation == RegionBoxRelation::Uncertain)
                                    value.lower = std::min(value.lower, in.contact);
                                value.upper = in.background;
                            }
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
            std::array<int, 3> providers{};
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
                                       {
                        scans[i].emplace(std::in_place_type<Scan<std::decay_t<decltype(r)>::dimension>>, r);
                        providers[0]|=r.imports.material;
                        providers[1]|=bool(r.imports.wall);
                        providers[2]|=bool(r.imports.wall) && r.imports.exclude && !r.imports.seed;
                    }, *slots[i]); });
                MPI::AllreduceInPlace<MPI::Reduction::Max>(providers, control.comm);
            }

            /// Transactions are scoped to this exact tree generation.
            /// All nonmembers participate in the control rounds. No
            /// domain-local callback may coordinate a remote lookup.
            void EvaluateFields(bool final)
            {
                std::vector<SizeContributionBatch::Slot> volume;
                std::vector<WallContactBatch::Slot> walls;
                std::vector<InteriorSlot> spans;
                if (providers[0] || providers[1])
                {
                    MPI::LocalStage(control, [&]
                                    {
                        volume.resize(scans.size());
                        walls.resize(CheckedSize::Multiply(scans.size(),size_t(2)));
                        spans.resize(scans.size());
                        for(size_t i=0;i<scans.size();++i)
                            if(scans[i])
                                std::visit([&](auto &s){
                                    if(s.input.imports.Distributed() && (final || !s.settled))
                                        s.Select(volume[i],walls[2*i],walls[2*i+1],spans[i]);
                                },*scans[i]); });
                    if (providers[0])
                        SizeContributionBatch::Run(context, volume);
                    if (providers[1])
                        WallContactBatch::Run(context, walls);
                    if (providers[2])
                    {
                        Setup::MeshGroup<Intervals> group(control, context, spans);
                        using Route = Setup::MeshPhase<&Intervals::Route, Setup::MeshRecords<Intervals>, &Intervals::Accept>;
                        Setup::RunMeshPhases<Route>(group);
                    }
                }
                MPI::LocalStage(control, [&]
                                {
                    for(auto &lane:scans)
                        if(lane) std::visit([&](auto &s){
                            if(final?s.input.imports.Distributed():!s.settled) s.Evaluate(final);
                        },*lane); });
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
