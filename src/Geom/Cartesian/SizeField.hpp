#pragma once

#include "RootQueryGeometry.hpp"
#include "RootAgreement.hpp"
#include "PeriodicAxes.hpp"
#include "Geom/SizeField/SizeField.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include <chrono>
#include <functional>
#include <map>

namespace DNDS::Geom::Cartesian
{
    using SizeEnvelope = Sizing::SizeEnvelope;
    template <int dim>
    using SizeField = Sizing::SizeField<dim>;

    enum class SizeEvaluationPhase : uint8_t
    {
        Leaves,
        CandidateParents,
        FinalLeaves
    };

    /// Matching collective preparation OUTSIDE the local provider callback.
    /// Keys are the deduplicated, rank-local leaf/parent batch consumed by this
    /// phase. Return an immutable pure-local field covering every supplied box.
    /// The callback coordinates its own local failures through the context;
    /// it must not publish mesh/controller state during preparation.
    template <int dim>
    using SizePreparation = std::function<SizeField<dim>(
        const DyadicTree::DistributedDyadicTree<dim> &, const CartesianRoot<dim> &,
        SizeEvaluationPhase, const std::vector<DyadicTree::DyadicNodeKey<dim>> &,
        const SizeField<dim> &, uint64_t)>;

    /// Optional final prepared field, bound to the post-balance tree/root and
    /// mathematical provider version. The field retains its immutable support;
    /// ValidateFor is local and must precede reuse on a proposed target.
    template <int dim>
    class SizeEvaluation
    {
        DyadicTree::DistributedDyadicTree<dim> _tree;
        CartesianRoot<dim> _root;
        uint64_t _version;
        SizeField<dim> _field;

    public:
        SizeEvaluation(DyadicTree::DistributedDyadicTree<dim> tree, CartesianRoot<dim> root,
                       uint64_t version, SizeField<dim> field)
            : _tree(std::move(tree)), _root(root), _version(version), _field(std::move(field))
        {
            DNDS_check_throw_info(_field, "empty prepared size evaluation");
        }
        void ValidateFor(const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root, uint64_t version) const
        {
            DNDS_check_throw_info(_tree.PublicationIdentity() == tree.PublicationIdentity() &&
                                      _root.origin == root.origin && _root.axes == root.axes && _root.side == root.side && _version == version,
                                  "prepared size evaluation belongs to another tree/root/provider revision");
        }
        const SizeField<dim> &Field() const { return _field; }
        uint64_t Version() const { return _version; }
    };

    /// Compatibility names: pure providers are independent of tree adaptation.
    template <int dim>
    SizeField<dim> ConstantSize(double size, uint64_t version = 1)
    {
        return Sizing::ConstantSize<dim>(size, version);
    }
    template <int dim>
    SizeField<dim> BoxSize(Box<dim> region, double inside, double outside, uint64_t version = 1)
    {
        return Sizing::BoxSize<dim>(std::move(region), inside, outside, version);
    }
    template <int dim>
    SizeField<dim> MinimumSizeField(std::vector<SizeField<dim>> providers, uint64_t version)
    {
        return Sizing::MinimumSizeField<dim>(std::move(providers), version);
    }

    enum class SizingRoute : uint8_t
    {
        Source,
        BackgroundOwner
    };

    struct SizeUpdateSettings
    {
        double minimumSide = 0;
        unsigned maximumLevel = 0;
        bool allowCoarsening = true;
        /// With redistribution the provider must be available on every new
        /// owner and a full scan overrides this flag.
        bool fullScan = true;
        unsigned balanceRoundLimit = 0;
        bool redistributeRefinement = false;
        DyadicTree::BalanceMode balanceMode = DyadicTree::BalanceMode::Face;
        DyadicTree::ConstructionPolicy construction;
        SizingRoute sizingRoute = SizingRoute::BackgroundOwner;
    };

    struct SizeUpdateCounters
    {
        uint64_t localScannedLeaves = 0, localProviderCalls = 0;
        unsigned refinementRounds = 0, coarseningRounds = 0;
        DyadicTree::BalanceCounters balance;
        Setup::ExchangeCounters coarseningExchange;
        Setup::ExchangeCounters migration;
        uint64_t peakLocalLeaves = 0;
        uint64_t preparationBatches = 0, preparedKeys = 0;
        uint64_t localWorldBoxes = 0, localConstantEvaluations = 0;
        double repartitionSeconds = 0, balanceSeconds = 0;
        std::vector<DyadicTree::ConstructionRound> constructionRounds;
    };

    namespace SizeDetail
    {
        inline void Accumulate(DyadicTree::TreeQueryCounters &to, const DyadicTree::TreeQueryCounters &from)
        {
            to.routeNodeVisits += from.routeNodeVisits;
            to.localNodeVisits += from.localNodeVisits;
            to.servedQueries += from.servedQueries;
            to.exchange += from.exchange;
        }

        /// Validate the requested depth and floor independently of the current
        /// leaves. The analytic provider may coarsen a finer source tree.
        template <int dim>
        void ValidateLimits(const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
                            const SizeUpdateSettings &settings)
        {
            DNDS_check_throw_info(unsigned(settings.balanceMode) >= 1 && unsigned(settings.balanceMode) <= 3,
                                  "invalid size update balance connectivity");
            DNDS_check_throw_info(std::isfinite(settings.minimumSide) && settings.minimumSide > 0 &&
                                      settings.maximumLevel <= tree.Topology().Height(),
                                  "invalid size update limits");
            DNDS_check_throw_info(std::ldexp(root.side, -int(settings.maximumLevel)) >= settings.minimumSide,
                                  "maximum level violates BG side floor");
        }

        template <int dim>
        void ValidateLeafLevels(const DyadicTree::DistributedDyadicTree<dim> &tree, unsigned maximumLevel)
        {
            for (index row = 0; row < tree.OwnedCount(); ++row)
                DNDS_check_throw_info(tree.OwnedNode(row).level <= maximumLevel,
                                      "BG tree exceeds admitted depth");
        }

        /// Collective. Reject parents that balance would immediately split.
        template <int dim>
        DyadicTree::DistributedDyadicTree<dim> Coarsen(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                                       std::vector<uint8_t> &eligible, const SizeUpdateSettings &settings,
                                                       SizeUpdateCounters &measured, const PeriodicAxes<dim> &periodic = {})
        {
            std::vector<DyadicTree::DyadicNodeKey<dim>> parents;
            std::map<DyadicTree::DyadicNodeKey<dim>, size_t> parentIndices;
            const auto context = tree.Context();
            context->LocalStage([&]
                                {
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    if (eligible[size_t(row)])
                    {
                        const auto parent = *tree.Topology().Parent(tree.OwnedNode(row));
                        if (parentIndices.emplace(parent, parents.size()).second)
                            parents.push_back(parent);
                    } });
            const auto neighbors = tree.BoundaryLeafNeighbors(parents, settings.balanceMode);
            Accumulate(measured.balance.queries, neighbors.counters);
            std::vector<uint8_t> compatible;
            context->LocalStage([&]
                                {
                const auto read = neighbors.leaves.Read();
                compatible.assign(parents.size(), 1);
                for (size_t query = 0; query < parents.size(); ++query)
                    for (const auto &neighbor : read.BorrowRow(index(query)))
                        if (neighbor.key.level > parents[query].level + 1)
                            compatible[query] = 0; });
            if (periodic.Mask())
                Accumulate(measured.balance.queries, periodic.Contacts(tree, parents, settings.balanceMode,
                                                                       [&](size_t query, const auto &neighbor, const auto &, unsigned)
                                                                       { if (neighbor.key.level > parents[query].level + 1) compatible[query] = 0; }));
            context->LocalStage([&]
                                {
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    if (eligible[size_t(row)])
                    {
                        const auto parent = *tree.Topology().Parent(tree.OwnedNode(row));
                        eligible[size_t(row)] = compatible[parentIndices.at(parent)];
                    } });
            return tree.CoarsenOwned(eligible, nullptr, &measured.coarseningExchange);
        }

        /// Collective if redistribution is enabled. Count both peak populations.
        template <int dim>
        auto Split(const DyadicTree::DistributedDyadicTree<dim> &tree, const std::vector<uint8_t> &marks,
                   const SizeUpdateSettings &settings, SizeUpdateCounters &measured)
        {
            auto next = settings.redistributeRefinement ? DyadicTree::ConstructionSplit(tree, marks, settings.construction, measured.migration, measured.constructionRounds) : tree.RefineOwned(marks);
            if (next.Generation() != tree.Generation())
            {
                measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(next.OwnedCount()));
                if (settings.redistributeRefinement)
                {
                    const auto &round = measured.constructionRounds.back();
                    if (!round.precut)
                        measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, round.peak);
                    measured.repartitionSeconds += round.migrationSeconds;
                }
            }
            return next;
        }

        /// Collective. Preserve the coarsening admission queries in the totals.
        template <int dim>
        void FinishBalance(DyadicTree::DistributedDyadicTree<dim> &tree, const SizeUpdateSettings &settings,
                           SizeUpdateCounters &measured, const PeriodicAxes<dim> &periodic = {},
                           DyadicTree::LeafFaceContacts<dim> *faces = nullptr)
        {
            const auto admission = measured.balance.queries;
            tree = tree.Balance(settings.balanceMode, settings.balanceRoundLimit, &measured.balance, settings.redistributeRefinement,
                                periodic.Mask(), faces, 65536, settings.construction);
            measured.constructionRounds.insert(measured.constructionRounds.end(), measured.balance.constructionRounds.begin(),
                                               measured.balance.constructionRounds.end());
            Accumulate(measured.balance.queries, admission);
            measured.migration += measured.balance.migration;
            measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, measured.balance.peakLocalLeaves);
            tree.Context()->LocalStage([&]
                                       { ValidateLeafLevels(tree, settings.maximumLevel); });
        }
    }

    /// Matching collective. With retained placement each owner must supply
    /// dirty support for every changed leaf and candidate parent it evaluates.
    /// Redistribution uses a full scan because children can acquire new owners.
    /// All modes scan local rows and perform complete balance scans.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> PrepareSizeUpdate(
        DyadicTree::DistributedDyadicTree<dim> tree, const CartesianRoot<dim> &root,
        const SizeField<dim> &field, uint64_t providerVersion, const SizeUpdateSettings &settings,
        const std::vector<Box<dim>> &dirty = {}, SizeUpdateCounters *counters = nullptr,
        const std::function<bool(const DyadicTree::DyadicNodeKey<dim> &)> &coarseningAllowed = {},
        const SizePreparation<dim> &preparation = {}, std::optional<SizeEvaluation<dim>> *finalEvaluation = nullptr,
        const PeriodicAxes<dim> &periodic = {}, DyadicTree::LeafFaceContacts<dim> *faces = nullptr)
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 11>{dim, tree.Generation(), providerVersion,
                                                              settings.maximumLevel, settings.allowCoarsening, settings.fullScan, settings.balanceRoundLimit, settings.redistributeRefinement, uint64_t(settings.balanceMode), bool(preparation), periodic.Mask()});
        double floor = settings.minimumSide;
        const auto minFloor = MPI::AllreduceValue<MPI::Reduction::Min>(floor, context->Communicator());
        const auto maxFloor = MPI::AllreduceValue<MPI::Reduction::Max>(floor, context->Communicator());
        const bool fullScan = settings.fullScan || settings.redistributeRefinement;
        const auto constant = preparation ? std::nullopt : Sizing::ConstantEnvelope<dim>(field);
        context->LocalStage([&]
                            {
            SizeDetail::ValidateLimits(tree, root, settings);
            DNDS_check_throw_info(field && minFloor == maxFloor, "invalid size provider or inconsistent floor");
            // Preserve representability checks when the scan skips every leaf box.
            if ((constant && fullScan) || (!fullScan && dirty.empty()))
                (void)RootQueryGeometry<dim>(root, tree.Topology().Height()).CellBounds(tree.Topology().Root());
            for (const auto &box : dirty)
                for (int axis = 0; axis < dim; ++axis)
                    DNDS_check_throw_info(std::isfinite(box.lower[axis]) && std::isfinite(box.upper[axis]) && box.lower[axis] <= box.upper[axis], "invalid dirty size region"); });
        AgreeRoot(context, root);
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        SizeUpdateCounters measured;
        measured.peakLocalLeaves = uint64_t(tree.OwnedCount());
        const auto worldBounds = [&](const DyadicTree::DyadicNodeKey<dim> &key)
        {
            ++measured.localWorldBoxes;
            const auto enclosure = geometry.CellBounds(key);
            Box<dim> box;
            std::copy_n(enclosure.lower.data(), dim, box.lower.begin());
            std::copy_n(enclosure.upper.data(), dim, box.upper.begin());
            return box;
        };
        // Only dirty scans need an enclosure before collective preparation.
        // Keep exactly the selected boxes, in the same order as their keys.
        auto select = [&](const auto &key, std::vector<Box<dim>> &boxes)
        {
            if (fullScan)
                return true;
            if (dirty.empty())
                return false;
            const auto box = worldBounds(key);
            if (std::none_of(dirty.begin(), dirty.end(), [&](const auto &region)
                             { return region.Intersects(box); }))
                return false;
            boxes.push_back(box);
            return true;
        };
        auto evaluate = [&](const SizeField<dim> &prepared, const auto &key, const Box<dim> *selected = nullptr)
        {
            SizeEnvelope result;
            if (constant)
            {
                ++measured.localConstantEvaluations;
                result = *constant;
            }
            else
            {
                ++measured.localProviderCalls;
                result = prepared(selected ? *selected : worldBounds(key));
            }
            DNDS_check_throw_info(result.version == providerVersion && result.lower >= floor &&
                                      result.upper >= result.lower && std::isfinite(result.upper),
                                  "size provider version/bounds/floor contract failed");
            return result;
        };
        auto prepare = [&](SizeEvaluationPhase phase, const std::vector<DyadicTree::DyadicNodeKey<dim>> &keys)
        {
            SizeField<dim> prepared;
            if (preparation)
            {
                Setup::AgreeControl(context, std::array<uint64_t, 3>{uint64_t(phase), tree.Generation(), providerVersion});
                prepared = preparation(tree, root, phase, keys, field, providerVersion);
            }
            context->LocalStage([&]
                                {
                if (!preparation) prepared = field;
                DNDS_check_throw_info(prepared, "collective size preparation returned an empty local field");
                if (preparation)
                {
                    ++measured.preparationBatches;
                    measured.preparedKeys += keys.size();
                } });
            return prepared;
        };
        // First release obsolete refinement. Every sibling contributes an
        // eligibility vote; cross-rank families use the tree's bounded protocol.
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                std::vector<uint8_t> eligible;
                std::vector<Box<dim>> boxes;
                std::vector<DyadicTree::DyadicNodeKey<dim>> keys;
                std::vector<index> queries;
                context->LocalStage([&]
                                    {
                    eligible.assign(size_t(tree.OwnedCount()), 0);
                    queries.assign(eligible.size(), -1);
                    std::map<DyadicTree::DyadicNodeKey<dim>, index> unique;
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                    {
                        ++measured.localScannedLeaves;
                        const auto parent = tree.Topology().Parent(tree.OwnedNode(row));
                        if (!parent) continue;
                        const auto inserted = unique.emplace(*parent, -1);
                        if (inserted.second && select(*parent, boxes))
                        {
                            if (coarseningAllowed && !coarseningAllowed(*parent))
                            {
                                if (!fullScan) boxes.pop_back();
                                continue;
                            }
                            inserted.first->second = index(keys.size());
                            keys.push_back(*parent);
                        }
                        queries[size_t(row)] = inserted.first->second;
                    } });
                const auto prepared = prepare(SizeEvaluationPhase::CandidateParents, keys);
                context->LocalStage([&]
                                    {
                    std::vector<uint8_t> admitted(keys.size());
                    for (size_t query = 0; query < keys.size(); ++query)
                        admitted[query] = std::ldexp(root.side, -int(keys[query].level)) <= evaluate(prepared, keys[query], fullScan ? nullptr : &boxes[query]).lower;
                    for (size_t row = 0; row < queries.size(); ++row)
                        if (queries[row] >= 0) eligible[row] = admitted[size_t(queries[row])]; });
                auto next = SizeDetail::Coarsen(tree, eligible, settings, measured, periodic);
                if (next.Generation() == tree.Generation())
                    break;
                ++measured.coarseningRounds;
                tree = std::move(next);
            }
        for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
        {
            std::vector<uint8_t> refine;
            std::vector<Box<dim>> boxes;
            std::vector<DyadicTree::DyadicNodeKey<dim>> keys;
            std::vector<index> rows;
            context->LocalStage([&]
                                {
                refine.assign(size_t(tree.OwnedCount()), 0);
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    ++measured.localScannedLeaves;
                    const auto node = tree.OwnedNode(row);
                    if (!select(node, boxes)) continue;
                    rows.push_back(row);
                    keys.push_back(node);
                } });
            const auto prepared = prepare(SizeEvaluationPhase::Leaves, keys);
            context->LocalStage([&]
                                {
                for (size_t query = 0; query < keys.size(); ++query)
                {
                    const auto node = keys[query];
                    if (std::ldexp(root.side, -int(node.level)) > evaluate(prepared, node, fullScan ? nullptr : &boxes[query]).lower)
                    {
                        DNDS_check_throw_info(node.level < settings.maximumLevel, "requested BG size cannot satisfy depth and floor simultaneously");
                        refine[size_t(rows[query])] = 1;
                    }
                } });
            auto next = SizeDetail::Split(tree, refine, settings, measured);
            if (next.Generation() == tree.Generation())
                break;
            ++measured.refinementRounds;
            tree = std::move(next);
        }
        const auto balanceStart = std::chrono::steady_clock::now();
        DyadicTree::LeafFaceContacts<dim> completedFaces;
        SizeDetail::FinishBalance(tree, settings, measured, periodic, faces ? &completedFaces : nullptr);
        measured.balanceSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - balanceStart).count();
        SizeField<dim> finalField;
        context->LocalStage([&]
                            { finalField = field; });
        if (preparation)
        {
            std::vector<DyadicTree::DyadicNodeKey<dim>> keys;
            context->LocalStage([&]
                                {
                keys.reserve(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row) keys.push_back(tree.OwnedNode(row)); });
            finalField = prepare(SizeEvaluationPhase::FinalLeaves, keys);
            context->LocalStage([&]
                                {
                for (const auto &key : keys)
                    DNDS_check_throw_info(std::ldexp(root.side, -int(key.level)) <= evaluate(finalField, key).lower,
                                          "final size support does not certify the balanced tree"); });
        }
        std::optional<SizeEvaluation<dim>> completed;
        context->LocalStage([&]
                            {
            if (finalEvaluation) completed.emplace(tree, root, providerVersion, std::move(finalField)); });
        if (finalEvaluation)
            *finalEvaluation = std::move(completed);
        if (faces)
            *faces = std::move(completedFaces);
        if (counters)
            *counters = measured;
        return tree;
    }

    /// Distributed initialization from one root. Re-evaluate the construction
    /// policy after each split, including balance repairs.
    /// The callback must already cover every visited query on its current
    /// owner. The initial analytic primitives meet this contract. A static
    /// partition-local FG cache alone does not: it needs a collective support
    /// preparation service before it can be used across changing owners.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> InitializeTree(
        std::shared_ptr<Runtime::CommunicationContext> context, unsigned height,
        DyadicTree::SfcOrdering ordering, const CartesianRoot<dim> &root,
        const SizeField<dim> &field, uint64_t providerVersion, SizeUpdateSettings settings,
        SizeUpdateCounters *counters = nullptr, const SizePreparation<dim> &preparation = {},
        std::optional<SizeEvaluation<dim>> *finalEvaluation = nullptr, const PeriodicAxes<dim> &periodic = {},
        DyadicTree::LeafFaceContacts<dim> *faces = nullptr)
    {
        settings.allowCoarsening = false;
        settings.fullScan = true;
        settings.redistributeRefinement = true;
        auto tree = DyadicTree::DistributedDyadicTree<dim>::Uniform(context, height, 0, ordering);
        return PrepareSizeUpdate<dim>(std::move(tree), root, field, providerVersion, settings, {}, counters, {}, preparation, finalEvaluation, periodic, faces);
    }
}
