#pragma once

#include "Geom/DyadicTree/DistributedDyadicTree.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Transfer the previous committed age only for surviving geometric leaves.
    /// Both trees use the same root, height and SFC. A split or a merge starts
    /// a new lifetime, even if a child and its parent share their first code.
    template <int dim>
    Runtime::Array<uint32_t> MatchBackgroundAges(const DyadicTree::DistributedDyadicTree<dim> &oldTree,
                                                 const Runtime::Array<uint32_t> &ages,
                                                 const DyadicTree::DistributedDyadicTree<dim> &tree)
    {
        const bool identical = oldTree.PublicationIdentity() == tree.PublicationIdentity();
        Setup::AgreeControl(tree.Context(), std::array<uint64_t, 1>{identical});
        if (identical)
            return ages;
        using Record = std::array<uint64_t, 3>;
        const bool migrate = oldTree.Directory().Cuts() != tree.Directory().Cuts();
        std::vector<Record> records;
        std::vector<std::vector<index>> peers;
        tree.Context()->LocalStage([&]
                                   {
            if (migrate) peers.resize(size_t(tree.Size()));
            const auto prior = ages.Read();
            for (index row = 0; row < oldTree.OwnedCount(); ++row)
            {
                const uint32_t age = prior.View()(row, 0);
                if (!age) continue;
                const auto leaf = oldTree.OwnedNode(row);
                const auto begin = tree.Codec().Interval(leaf).begin;
                if (migrate) peers[tree.Directory().Owner(begin)].push_back(index(records.size()));
                records.push_back({begin, leaf.level, age});
            } });
        if (migrate)
        {
            const auto incoming = Setup::ExchangeRecords(tree.Context(), records, peers);
            tree.Context()->LocalStage([&]
                                       {
                const auto read = incoming.rows.Read();
                records.resize(size_t(incoming.rows.RowCount()));
                for (size_t i = 0; i < records.size(); ++i)
                    std::copy_n(read.View()[i].begin(), 3, records[i].begin()); });
        }
        Runtime::Array<uint32_t> matched;
        tree.Context()->LocalStage([&]
                                   {
            // Incoming batches concatenate the old owners' sorted SFC intervals.
            size_t prior = 0;
            matched = Runtime::BuildArrayRows<uint32_t>(size_t(tree.OwnedCount()), [](size_t) { return 1; },
                [&](size_t i, auto out)
                {
                    const auto key = tree.OwnedNode(index(i));
                    const auto begin = tree.Codec().Interval(key).begin;
                    while (prior < records.size() && records[prior][0] < begin) ++prior;
                    out[0] = (prior < records.size() && records[prior][0] == begin && records[prior][1] == key.level)
                        ? uint32_t(records[prior][2]) : 0;
                }, 1); });
        return matched;
    }
}
