#pragma once

#include "RootQueryGeometry.hpp"
#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "Geom/Setup/ReceiverCredits.hpp"

namespace DNDS::Geom::Cartesian::WallDetail
{
    struct ContactCounters
    {
        uint64_t routedFacets = 0, servedFacets = 0, rounds = 0;
        uint64_t peakPending = 0, peakReceived = 0, exactTests = 0;
        /// Bytes in the gathered one-count-per-rank request directory,
        /// including the local record; not an MPI wire-traffic estimate.
        uint64_t rankRequestMetadataBytes = 0;
        DyadicTree::TreePredicateQueryCounters tree;
        Setup::ExchangeCounters credits, facets;
    };
    template <class T>
    Runtime::Array<T> Transfer(const Runtime::RowTransferPlan &route, const Runtime::Array<T> &source)
    {
        const Runtime::PayloadPlan payload(route, source.Layout(), Runtime::ElementSchema::For<T>());
        Runtime::Array<T> result;
        route.Context()->LocalStage([&]
                                    { result = Runtime::Array<T>(payload.DestinationLayout()); });
        Runtime::TransferOptions options;
        options.mode = Runtime::TransferMode::Transient;
        auto binding = payload.Bind(source, result, Runtime::TransferTransport::Direct, options);
        binding.Begin().Wait();
        return result;
    }

    /// Shared bounded contact pass, independent of mask/size controllers. The
    /// immutable exact facet table is source-owned. padding(body,error) returns
    /// the explicit box inflation, or nullopt for an unused body. emit receives
    /// an owned leaf row and its tested leaf/parent key; callers immediately
    /// reduce to their requested rows. No remote facet table is retained.
    ///
    /// Parent(node) boxes conservatively contain every descendant's queried
    /// parent box. Root uses itself. Starting at the full logical root preserves
    /// the overhanging world-AABB contacts of rotated affine cells.
    template <int dim, class Padding, class Emit>
    ContactCounters VisitBoundaryTreeContacts(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const BoundaryGeometry &source, const std::vector<std::optional<ElementsGeometry::PreparedSimplex>> &facets,
        bool parents, size_t budget, size_t requestedKeys, bool computeNominal, Padding &&padding, Emit &&emit)
    {
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        context->LocalStage([&]
                            { DNDS_check_throw_info(budget > 0 && budget <= size_t(INT64_MAX) && facets.size() == size_t(source.Size()),
                                                    "invalid bounded wall contact source or budget"); });
        Setup::AgreeControl(context, std::array<uint64_t, 4>{tree.Generation(), parents, budget, computeNominal});
        const auto requests = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{requestedKeys});
        ContactCounters measured;
        measured.rankRequestMetadataBytes = uint64_t(requests.size()) * sizeof(uint64_t);
        if (std::none_of(requests.begin(), requests.end(), [](const auto &value)
                         { return value[0] != 0; }))
            return measured;
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        const auto latticeRoot = tree.Bounds(tree.Topology().Root());
        const auto queryKey = [&](const auto &node)
        {
            if (parents)
                if (const auto parent = tree.Topology().Parent(node))
                    return *parent;
            return node;
        };
        struct Packet
        {
            index row;
            int peer;
        };
        size_t nextFacet = 0, nextPeer = 0;
        std::vector<int> peers;
        std::vector<Packet> pending;
        for (;;)
        {
            context->LocalStage([&]
                                {
                while (pending.size() < budget)
                {
                    if (nextPeer == peers.size())
                    {
                        std::optional<real> gap;
                        while (nextFacet < facets.size())
                        {
                            if (facets[nextFacet])
                                gap = padding(source.Primitive(index(nextFacet)).bodyId, source.RepresentationError(index(nextFacet)));
                            if (gap) break;
                            ++nextFacet;
                        }
                        if (nextFacet == facets.size()) break;
                        peers.clear();
                        nextPeer = 0;
                        const auto &facet = *facets[nextFacet];
                        tree.VisitIntersectingRanks(latticeRoot, [&](const auto &node)
                        {
                            ++measured.exactTests;
                            return facet.HasBoxContact(RootQueryGeometry<dim>::Expand(geometry.CellBounds(queryKey(node)), *gap));
                        }, [&](int rank)
                        {
                            if (requests[size_t(rank)][0]) peers.push_back(rank);
                        }, &measured.tree);
                        ++nextFacet;
                    }
                    if (nextPeer < peers.size())
                    {
                        pending.push_back({index(nextFacet - 1), peers[nextPeer++]});
                        ++measured.routedFacets;
                    }
                }
                measured.peakPending = std::max(measured.peakPending, uint64_t(pending.size())); });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(!pending.empty()), mpi.comm))
                break;
            std::vector<size_t> proposals;
            context->LocalStage([&]
                                {
                proposals.assign(size_t(mpi.size), 0);
                for (const auto &packet : pending) ++proposals[size_t(packet.peer)]; });
            auto credits = Setup::AllocateReceiverCredits(context, proposals, budget, measured.rounds++, measured.credits);
            std::vector<std::vector<index>> destinations;
            context->LocalStage([&]
                                {
                destinations.resize(size_t(mpi.size));
                std::vector<Packet> waiting;
                for (const auto &packet : pending)
                    if (credits[size_t(packet.peer)])
                    {
                        --credits[size_t(packet.peer)];
                        destinations[size_t(packet.peer)].push_back(packet.row);
                        measured.facets.sentRows += packet.peer != mpi.rank;
                        ++measured.facets.issuedRows;
                    }
                    else waiting.push_back(packet);
                pending = std::move(waiting);
                measured.facets.countMetadataBytes += 2 * uint64_t(mpi.size) * sizeof(index); });
            const auto route = Runtime::SparseBatchExchange::Build(context, source.Size(), std::move(destinations));
            context->LocalStage([&]
                                {
                const uint64_t count = uint64_t(route.Route().DestinationRows());
                DNDS_check_throw_info(count <= budget, "wall facet receiver credit bound failed");
                measured.peakReceived = std::max(measured.peakReceived, count);
                measured.servedFacets += count;
                const auto &offsets = route.ReceiveOffsets();
                measured.facets.receivedRows += count - uint64_t(offsets[size_t(mpi.rank) + 1] - offsets[size_t(mpi.rank)]); });
            const auto records = Transfer(route.Route(), source.Records());
            const auto coordinates = Transfer(route.Route(), source.Coordinates());
            const auto errors = Transfer(route.Route(), source.RepresentationErrors());
            context->LocalStage([&]
                                {
                const auto rec = records.Read();
                const auto xyz = coordinates.Read();
                const auto err = errors.Read();
                for (index row = 0; row < records.RowCount(); ++row)
                {
                    const index body = rec.View()(row, 4);
                    const auto gap = padding(body, err.View()(row, 0));
                    DNDS_check_throw_info(gap, "wall facet receiver has no matching body padding");
                    const auto facet = ElementsGeometry::PreparedSimplex::Prepare(ElementsGeometry::P1GeometryView(
                        dim == 2 ? Elem::Line2 : Elem::Tri3, xyz.View()[row].data(), dim));
                    tree.VisitOwnedLeaves(latticeRoot, [&](const auto &node)
                    {
                        ++measured.exactTests;
                        return facet.HasBoxContact(RootQueryGeometry<dim>::Expand(geometry.CellBounds(queryKey(node)), *gap));
                    }, [&](index leaf)
                    {
                        const auto key = queryKey(tree.OwnedNode(leaf));
                        bool nominal = false;
                        if (computeNominal)
                        {
                            ++measured.exactTests;
                            nominal = facet.HasBoxContact(geometry.CellBounds(key));
                        }
                        emit(leaf, key, body, nominal, *gap);
                    }, &measured.tree);
                } });
        }
        const uint64_t rowBytes = 7 * sizeof(index) + uint64_t(3 * dim + 1) * sizeof(real);
        measured.facets.sentBytes = measured.facets.sentRows * rowBytes;
        measured.facets.receivedBytes = measured.facets.receivedRows * rowBytes;
        return measured;
    }
}
