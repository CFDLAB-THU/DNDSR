#pragma once

#include "Geom/Access/EntitySpace.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "Geom/Setup/PartitionRows.hpp"

namespace DNDS::Geom::Setup
{
    /// A sparse pull, in mesh rank order. Sorted global requests are
    /// contiguous by owner. Multiple payload columns can share one pull.
    /// No ghost map is attached to the mesh during traversal.
    struct GhostRows
    {
        std::vector<index> sendOffsets, sendRows, incoming;

        void Request(const EntitySpace &space, const std::vector<index> &globals, int peers,
                     index key, std::vector<MeshRecord> &requests)
        {
            const auto numbering = space.ReadNumbering();
            incoming.assign(size_t(peers) + 1, 0);
            sendOffsets.assign(incoming.size(), 0);
            sendRows.clear();
            index previous = -1;
            for (index global : globals)
            {
                DNDS_check_throw_info(global > previous, "ghost requests must be sorted and unique");
                const auto [peer, row] = numbering.OwnerRow(global);
                ++incoming.at(size_t(peer) + 1);
                requests.push_back({peer, key, row});
                previous = global;
            }
            std::partial_sum(incoming.begin(), incoming.end(), incoming.begin());
        }

        /// Restore the domain peer order after a possibly permuted control
        /// exchange. Keep the within-peer request order exactly.
        static void Resolve(std::vector<GhostRows> &routes, const std::vector<MeshRecord> &received)
        {
            for (const auto &[peer, key, row] : received)
                ++routes.at(size_t(key)).sendOffsets.at(size_t(peer) + 1);
            for (auto &route : routes)
            {
                auto &offsets = route.sendOffsets;
                if (offsets.empty())
                    continue;
                std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
                route.sendRows.resize(size_t(offsets.back()));
            }
            // The offsets serve as insertion cursors in reverse, then shift
            // one position back to their prefix representation.
            for (auto it = received.rbegin(); it != received.rend(); ++it)
            {
                auto &route = routes[size_t(it->key)];
                route.sendRows[size_t(--route.sendOffsets[size_t(it->peer) + 1])] = it->value;
            }
            for (auto &route : routes)
                if (!route.sendOffsets.empty())
                {
                    auto &offsets = route.sendOffsets;
                    std::move(offsets.begin() + 1, offsets.end(), offsets.begin());
                    offsets.back() = index(route.sendRows.size());
                }
        }

        /// Publish a resolved pull as the canonical bidirectional ghost
        /// map. Reuse exactly the request order from the sparse round.
        std::shared_ptr<OffsetAscendIndexMapping> Publish(index first, index owned, std::vector<index> globals) const
        {
            DNDS_check_throw_info(!incoming.empty() && incoming.size() == sendOffsets.size() &&
                                      incoming.back() == index(globals.size()) && sendOffsets.back() == index(sendRows.size()),
                                  "inconsistent resolved ghost rows");
            const auto peers = CheckedSize::Cast<int>(incoming.size() - 1);
            auto map = std::make_shared<OffsetAscendIndexMapping>(first, owned,
                                                                  OffsetAscendIndexMapping::OwnedOnly{peers});
            map->ghostIndex = std::move(globals);
            for (int r = 0; r < peers; ++r)
            {
                map->ghostStart[r + 1] = CheckedSize::Cast<int>(incoming[r + 1]);
                map->pushIndexStarts[r + 1] = CheckedSize::Cast<int>(sendOffsets[r + 1]);
                map->ghostSizes[r] = map->ghostStart[r + 1] - map->ghostStart[r];
                map->pushIndexSizes[r] = map->pushIndexStarts[r + 1] - map->pushIndexStarts[r];
            }
            map->pushingIndexGlobal.reserve(sendRows.size());
            for (auto row : sendRows)
            {
                DNDS_check_throw_info(row >= 0 && row < owned, "invalid ghost owner row");
                map->pushingIndexGlobal.push_back(first + row);
            }
            return map;
        }

        bool Empty() const
        {
            DNDS_check_throw_info(!incoming.empty(), "missing ghost request map");
            return sendRows.empty() && incoming.back() == 0;
        }

        /// Prepare a companion on the same numbering as the relation.
        /// A rank with no receives can still have values to send.
        template <class T, class Columns>
        void Append(Runtime::ArrayPair<T> &pair, const Runtime::Array<T> &values, Columns &payloads) const
        {
            pair.owned = values;
            if (Empty())
                pair.ghost = Runtime::Array<T>(Runtime::TransferLayout{}.Apply(values.Layout(), std::vector<size_t>{}));
            else
                std::get<std::vector<PartitionColumn<T>>>(payloads).push_back(Column(values, pair.ghost));
        }

        template <class T>
        PartitionColumn<T> Column(const Runtime::Array<T> &values, Runtime::Array<T> &output) const &
        {
            return {values, output, sendOffsets, sendRows, incoming};
        }
        template <class T>
        PartitionColumn<T> Column(const Runtime::Array<T> &, Runtime::Array<T> &) const && = delete;
    };
}
