#pragma once

#include "Geom/Setup/GhostRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Setup
{
    /// Pin the source numbering for request construction. Local row
    /// discovery only needs the extent and owner lookup, never a route.
    struct PullSource
    {
        const index owned;
        EntitySpace::NumberingRead numbering;
        explicit PullSource(const EntitySpace &space)
            : owned(space.NumOwned()), numbering(space.ReadNumbering()) {}
    };

    /// A local setup stage requests arbitrary rows from one or more mesh
    /// families. The membership description must agree on the ordered list
    /// of sources and columns, including on ranks with no requests. Global
    /// row numbers refer to the supplied source space. A request can be
    /// repeated and can be in any order. Column outputs must remain stable
    /// until the payload round completes.
    template <class T>
    struct TypedMeshPulls : MeshMember
    {
        using PullBase = TypedMeshPulls<T>;
        using Payload = T;
        using Array = Runtime::Array<T>;
        struct Field
        {
            Array values;
            Array &target;
        };
        using MeshMember::MeshMember;
        std::vector<MeshRecord> outgoing, received;
        std::tuple<std::vector<PartitionColumn<T>>> payloads;

        DNDS_LOCAL_OPERATOR void Pull(const PullSource &source, const std::vector<index> &globals,
                                      std::vector<Field> fields)
        {
            const auto key = index(_routes.size());
            auto &route = _routes.emplace_back();
            route.incoming.assign(size_t(mpi.size) + 1, 0);
            route.sendOffsets.assign(route.incoming.size(), 0);
            for (const auto &field : fields)
                DNDS_check_throw_info(index(field.values.RowCount()) == source.owned, "mesh pull requires owned source rows");
            const auto base = outgoing.size();
            for (auto global : globals)
            {
                const auto [peer, row] = source.numbering.OwnerRow(global);
                ++route.incoming.at(size_t(peer) + 1);
                outgoing.push_back({peer, key, row});
            }
            std::partial_sum(route.incoming.begin(), route.incoming.end(), route.incoming.begin());
            auto cursor = route.incoming;
            auto &order = _order.emplace_back(globals.size());
            for (size_t i = 0; i < globals.size(); ++i)
                order[size_t(cursor[outgoing[base + i].peer]++)] = index(i);
            _columns.push_back(std::move(fields));
        }

        DNDS_LOCAL_OPERATOR void ResolveRequests()
        {
            GhostRows::Resolve(_routes, received);
            for (size_t k = 0; k < _routes.size(); ++k)
                for (auto &field : _columns[k])
                {
                    if (_routes[k].Empty())
                    {
                        field.target = Array(Runtime::TransferLayout{}.Apply(field.values.Layout(), std::vector<size_t>{}));
                        continue;
                    }
                    auto column = _routes[k].Column(field.values, field.target);
                    column.receiveRows.Emplace(_order[k]);
                    std::get<0>(payloads).push_back(std::move(column));
                }
        }

        DNDS_LOCAL_OPERATOR void RetirePulls()
        {
            payloads = {};
            _routes.clear();
            _order.clear();
            _columns.clear();
            outgoing.clear();
            received.clear();
        }

    private:
        std::vector<GhostRows> _routes;
        std::vector<std::vector<index>> _order;
        std::vector<std::vector<Field>> _columns;
    };

    struct MeshPulls : TypedMeshPulls<index>
    {
        using TypedMeshPulls<index>::TypedMeshPulls;
    };

    template <auto Prepare, class Lane>
    void RunMeshPulls(MeshGroup<Lane> &batch)
    {
        using Request = MeshPhase<Prepare, MeshRecords<Lane>>;
        using Base = typename Lane::PullBase;
        using Reply = MeshPhase<&Base::ResolveRequests, PayloadRound<typename Lane::Payload>, &Base::RetirePulls>;
        RunMeshPhases<Request, Reply>(batch);
    }
}
