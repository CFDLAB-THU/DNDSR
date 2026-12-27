#pragma once

#include "RootQueryGeometry.hpp"
#include "DNDS/Core/OMP.hpp"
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
    using Setup::Transfer;

    /// Shared bounded contact pass, independent of mask/size controllers. The
    /// immutable exact facet table is source-owned. padding(body,error) returns
    /// the explicit box inflation, or nullopt for an unused body. emit receives
    /// an owned leaf row and its tested leaf/parent key; callers immediately
    /// reduce to their requested rows. A support visitor receives geometry
    /// once per facet and rank as soon as one owned leaf needs the facet.
    ///
    /// Parent(node) boxes conservatively contain every descendant's queried
    /// parent box. Root uses itself. Starting at the full logical root preserves
    /// the overhanging world-AABB contacts of rotated affine cells.
    template <int dim, class Padding, class Emit>
    ContactCounters VisitBoundaryTreeContacts(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const BoundaryGeometry &source, const std::vector<std::optional<ElementsGeometry::PreparedSimplex>> &facets,
        bool parents, size_t budget, size_t requestedKeys, bool computeNominal, Padding &&padding, Emit &&emit,
        unsigned supportSides = 0)
    {
        const auto context = tree.Context();
        const MPIInfo mpi(context->Communicator());
        context->LocalStage([&]
                            { DNDS_check_throw_info(budget > 0 && budget <= size_t(INT64_MAX) && facets.size() == size_t(source.Size()),
                                                    "invalid bounded wall contact source or budget"); });
        Setup::AgreeControl(context, std::array<uint64_t, 5>{tree.Generation(), parents, budget, computeNominal, supportSides});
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
        // Both ancestor pruning and leaf checks use the same side-dependent
        // extension. A descendant cannot have a larger support radius.
        const auto supportBox = [&](const auto &node, real gap)
        {
            const auto key = queryKey(node);
            if (supportSides)
                gap = ElementsGeometry::NonnegativeSumUpper(gap, supportSides * std::ldexp(root.side, -int(key.level)));
            return RootQueryGeometry<dim>::Expand(geometry.CellBounds(key), gap);
        };
        struct Packet
        {
            index row;
            int peer;
        };
        struct SearchCounters
        {
            uint64_t exactTests = 0;
            DyadicTree::TreePredicateQueryCounters tree;
        };
        const auto mergeSearch = [&](const SearchCounters &local)
        {
            measured.exactTests += local.exactTests;
            measured.tree.tree.routeNodeVisits += local.tree.tree.routeNodeVisits;
            measured.tree.tree.localNodeVisits += local.tree.tree.localNodeVisits;
            measured.tree.tree.servedQueries += local.tree.tree.servedQueries;
            measured.tree.rankPredicateTests += local.tree.rankPredicateTests;
            measured.tree.localPredicateTests += local.tree.localPredicateTests;
            measured.tree.emittedRanks += local.tree.emittedRanks;
            measured.tree.emittedLeaves += local.tree.emittedLeaves;
        };
        struct FacetRoute
        {
            std::optional<real> gap;
            std::vector<int> peers;
            SearchCounters counters;
        };
        const size_t routeCapacity = std::min(budget, size_t(64) * size_t(OMP::DistributedThreads()));
        std::vector<FacetRoute> routes;
        size_t firstFacet = 0, routeCount = 0, nextRoute = 0, nextPeer = 0;
        std::vector<Packet> pending;
        for (;;)
        {
            context->LocalStage([&]
                                {
                while (pending.size() < budget)
                {
                    if (nextRoute == routeCount)
                    {
                        firstFacet += routeCount;
                        routeCount = nextRoute = nextPeer = 0;
                        if (firstFacet == facets.size()) break;
                        routeCount = std::min(routeCapacity, facets.size() - firstFacet);
                        routes.resize(routeCount);
                        for (size_t i = 0; i < routeCount; ++i)
                        {
                            const index row = index(firstFacet + i);
                            auto &route = routes[i];
                            route.gap = facets[size_t(row)] ? padding(source.Primitive(row).bodyId, source.RepresentationError(row)) : std::nullopt;
                            route.peers.clear();
                            if (!route.peers.capacity()) route.peers.reserve(size_t(std::min(mpi.size, 8)));
                            route.counters = {};
                        }
                        OMP::ForSetupRows(0, index(routeCount), [&](index i)
                                          {
                            auto &route = routes[size_t(i)];
                            if (!route.gap) return;
                            const auto &facet = *facets[firstFacet + size_t(i)];
                            const auto bounds = facet.Bounds();
                                tree.VisitIntersectingRanks(latticeRoot, [&](const auto &node)
                                {
                                    const auto box = supportBox(node, *route.gap);
                                    if (!geometry.Intersects(bounds, box)) return false;
                                    ++route.counters.exactTests;
                                    return facet.HasBoxContact(box);
                                }, [&](int rank)
                                {
                                    if (requests[size_t(rank)][0]) route.peers.push_back(rank);
                                }, &route.counters.tree);
                        });
                        for (const auto &route : routes) mergeSearch(route.counters);
                    }
                    const auto &peers = routes[nextRoute].peers;
                    if (nextPeer < peers.size())
                    {
                        pending.push_back({index(firstFacet + nextRoute), peers[nextPeer++]});
                        ++measured.routedFacets;
                    }
                    else
                    {
                        ++nextRoute;
                        nextPeer = 0;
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
            const auto coordinates = source.ExchangeCoordinates(route.Route());
            const auto errors = Transfer(route.Route(), source.RepresentationErrors());
            context->LocalStage([&]
                                {
                const auto rec = records.Read();
                const auto xyz = coordinates.Read();
                const auto err = errors.Read();
                const auto recordRows = ReadGeometryRows<7>(rec);
                const auto coordinateRows = ReadGeometryRows<3 * dim>(xyz);
                const auto errorRows = ReadGeometryRows<1>(err);
                const auto search = [&](index row, real gap, auto &counts, auto &&onHit)
                {
                    // Keep the received physical coordinates for quadrature. Both
                    // ends of the pruning test use the same logical seam.
                    const real *points = coordinateRows[row].data();
                    std::array<real, 3 * dim> logical;
                    if (const auto &plane = source.Symmetry(); plane && recordRows(row, 4) >= 0)
                    {
                        for (int node = 0; node < dim; ++node)
                        {
                            const tPoint x = plane->Snap(tPointConstMap(points + 3 * node));
                            std::copy_n(x.data(), 3, logical.data() + 3 * node);
                        }
                        points = logical.data();
                    }
                    const auto facet = ElementsGeometry::PreparedSimplex::Prepare(ElementsGeometry::P1GeometryView(
                        dim == 2 ? Elem::Line2 : Elem::Tri3, points, dim));
                    const auto bounds = facet.Bounds();
                    bool retained = false;
                    tree.VisitOwnedLeaves(latticeRoot, [&](const auto &node)
                    {
                        if (retained) return false;
                        const auto box = supportBox(node, gap);
                        if (!geometry.Intersects(bounds, box)) return false;
                        // Prune long oblique facets on coarse nodes. Small
                        // facets need exact clipping only on actual leaves.
                        if (supportSides || (bounds.upper - bounds.lower).maxCoeff() <=
                                            2 * std::ldexp(root.side, -int(node.level))) return true;
                        ++counts.exactTests;
                        return facet.HasBoxContact(box);
                    }, [&](index leaf)
                    {
                        const auto node = tree.OwnedNode(leaf);
                        ++counts.exactTests;
                        if (!facet.HasBoxContact(supportBox(node, gap))) return;
                        const auto key = queryKey(node);
                        bool nominal = computeNominal;
                        if (computeNominal && (gap || supportSides))
                        {
                            ++counts.exactTests;
                            nominal = facet.HasBoxContact(geometry.CellBounds(key));
                        }
                        retained = onHit(leaf, key, nominal);
                    }, &counts.tree);
                    return retained;
                };
                const auto gapFor = [&](index row)
                {
                    const auto gap = padding(recordRows(row, 4), errorRows(row, 0));
                    DNDS_check_throw_info(gap, "wall facet receiver has no matching body padding");
                    return *gap;
                };
                if constexpr (std::is_invocable_v<Emit, index, DyadicTree::DyadicNodeKey<dim>, index, bool, real>)
                {
                    for (index row = 0; row < records.RowCount(); ++row)
                    {
                        const real gap = gapFor(row);
                        search(row, gap, measured, [&](index leaf, const auto &key, bool nominal)
                               {
                            emit(leaf, key, recordRows(row, 4), nominal, gap);
                            return false;
                        });
                    }
                }
                else
                {
                    const index rows = records.RowCount();
                    const auto publish = [&](index row)
                    { emit(rec.BorrowRow(row), xyz.BorrowRow(row), errorRows(row, 0)); };
                    // Search workers keep their own counters and a one-byte
                    // result per facet. Publish through the original ordered
                    // receiver callback after the team and before any MPI.
                    const index parts = std::min(index(OMP::DistributedThreads()), std::max(rows, index(1)));
                    const index stride = rows / parts, remainder = rows % parts;
                    std::vector<SearchCounters> work(static_cast<size_t>(parts));
                    std::vector<uint8_t> keep(size_t(rows), 0);
                    std::vector<real> gaps(static_cast<size_t>(rows));
                    for (index row = 0; row < rows; ++row) gaps[size_t(row)] = gapFor(row);
                    OMP::ForSetupRows(0, parts, [&](index part)
                                      {
                        const index first = part * stride + std::min(part, remainder);
                        const index last = first + stride + (part < remainder);
                        auto &local = work[size_t(part)];
                        for (index row = first; row < last; ++row)
                            keep[size_t(row)] = search(row, gaps[size_t(row)], local, [](index, const auto &, bool) { return true; });
                    });
                    for (const auto &local : work) mergeSearch(local);
                    for (index row = 0; row < rows; ++row)
                        if (keep[size_t(row)]) publish(row);
                } });
        }
        const uint64_t rowBytes = 7 * sizeof(index) + uint64_t(3 * dim + 1) * sizeof(real);
        measured.facets.sentBytes = measured.facets.sentRows * rowBytes;
        measured.facets.receivedBytes = measured.facets.receivedRows * rowBytes;
        return measured;
    }
}
