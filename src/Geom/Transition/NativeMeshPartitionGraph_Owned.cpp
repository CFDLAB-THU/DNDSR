#include "Geom/Unstructured/NativeMeshPreparation.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/Transition/NativeMeshPartitionGraph.hpp"
#include "Geom/Connectivity/NativeMeshClosure.hpp"
#include "Geom/Connectivity/TopologySubEntityQuery.hpp"
#include "Geom/Connectivity/ConnectivityInterpolateRows.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Unstructured/OwnedPartition.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include <cmath>

namespace DNDS::Geom::detail
{
    namespace
    {
        NativePartitionGraph PrimaryGraph(const NativeOwnedMeshData &source)
        {
            NativePartitionGraph graph;
            const auto found = source.relations[size_t(MeshRelation::CellCells)];
            const auto cones = source.relations[size_t(MeshRelation::CellNodes)];
            DNDS_check_throw_info(found && cones && source.cellInfo, "primary owned partition requires cell nodes, types and Cell2Cell rows");
            const auto cells = source.spaces.at(EntityKind::Cell);
            DNDS_check_throw_info(cells.Valid() && cells.NumGhost() == 0, "primary owned partition requires owned cells");
            auto neighborRows = found->Read();
            auto nodeRows = cones->Read();
            auto metadata = source.cellInfo->Read();
            const auto numbering = cells.ReadNumbering();
            std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> nodeBits;
            if (source.periodic)
            {
                DNDS_check_throw_info(source.cellNodesPbi, "periodic primary partition requires cell-node frame bits");
                nodeBits.emplace(source.cellNodesPbi->Read());
            }
            const size_t cellCount = size_t(cells.NumOwned());
            constexpr size_t maxVertices = size_t(Elem::CellNumNodeMax);
            DNDS_check_throw_info(cellCount == 0 || maxVertices <= SIZE_MAX / cellCount,
                                  "primary partition vertex scratch exceeds address space");
            std::vector<index> vertices(cellCount * maxVertices);
            std::vector<uint8_t> frames;
            if (nodeBits)
                frames.resize(cellCount * maxVertices);
            std::vector<uint8_t> vertexCounts(cellCount);
            OMP::ForSetupRows(0, cells.NumOwned(), [&](index cellIdx)
                              {
                const size_t cell = size_t(cellIdx);
                const auto element = Elem::Element{metadata.View()(cell, 0).getElemType()};
                const auto nodeCount = nodeRows.View().RowSize(cell);
                DNDS_check_throw_info(element.GetNumVertices() > 0 &&
                                          size_t(element.GetNumVertices()) <= maxVertices &&
                                          nodeCount == size_t(element.GetNumNodes()),
                                      "primary partition cell has an invalid element cone");
                vertexCounts[cell] = uint8_t(element.GetNumVertices());
                auto *sorted = vertices.data() + cell * maxVertices;
                std::copy_n(nodeRows.View().Row(cell), element.GetNumVertices(), sorted);
                if (nodeBits)
                {
                    auto *frame = frames.data() + cell * maxVertices;
                    for (int vertex = 0; vertex < element.GetNumVertices(); ++vertex)
                        frame[vertex] = uint8_t(nodeBits->View()(cell, size_t(vertex)));
                    std::array<size_t, maxVertices> order{};
                    for (int vertex = 0; vertex < element.GetNumVertices(); ++vertex)
                        order[size_t(vertex)] = size_t(vertex);
                    std::sort(order.begin(), order.begin() + element.GetNumVertices(), [&](size_t left, size_t right)
                              { return std::pair(sorted[left], frame[left]) < std::pair(sorted[right], frame[right]); });
                    std::array<index, maxVertices> sortedCopy{};
                    std::array<uint8_t, maxVertices> frameCopy{};
                    for (int slot = 0; slot < element.GetNumVertices(); ++slot)
                    {
                        sortedCopy[size_t(slot)] = sorted[order[size_t(slot)]];
                        frameCopy[size_t(slot)] = frame[order[size_t(slot)]];
                    }
                    std::copy_n(sortedCopy.begin(), element.GetNumVertices(), sorted);
                    std::copy_n(frameCopy.begin(), element.GetNumVertices(), frame);
                }
                else
                    std::sort(sorted, sorted + element.GetNumVertices()); });
            const auto fillNeighbors = [&](index cell, std::vector<index> &cellNeighbors)
            {
                const auto *current = vertices.data() + size_t(cell) * maxVertices;
                const size_t currentSize = vertexCounts[size_t(cell)];
                for (auto neighborGlobal : neighborRows.BorrowRow(size_t(cell)))
                {
                    if (neighborGlobal == UnInitIndex)
                        continue;
                    DNDS_check_throw_info(neighborGlobal >= 0 && neighborGlobal < cells.NumGlobal(),
                                          "primary partition cell neighbor is outside the mesh domain");
                    const auto neighbor = numbering.GlobalToLocal(neighborGlobal);
                    if (!neighbor || *neighbor >= cells.NumOwned() || *neighbor == cell)
                        continue;
                    const auto *other = vertices.data() + size_t(*neighbor) * maxVertices;
                    const size_t otherSize = vertexCounts[size_t(*neighbor)];
                    const uint8_t *currentFrames = nodeBits ? frames.data() + size_t(cell) * maxVertices : nullptr;
                    const uint8_t *otherFrames = nodeBits ? frames.data() + size_t(*neighbor) * maxVertices : nullptr;
                    if (NativePeriodicFacialMatch(current, currentFrames, currentSize, other, otherFrames, otherSize, size_t(source.dimension)))
                        cellNeighbors.push_back(neighborGlobal);
                }
            };
            const int workers = cellCount >= 4096 ? OMP::DistributedThreads() : 1;
            const auto cellBegin = [&](index worker)
            { return cells.NumOwned() * worker / workers; };
            graph.offsets.resize(cellCount + 1);
            std::vector<std::vector<idx_t>> adjacencyByWorker(static_cast<size_t>(workers));
            OMP::ForSetupRowsWithThreads(0, workers, workers, [&](index worker)
                                         {
                auto &adjacency = adjacencyByWorker[size_t(worker)];
                std::vector<index> cellNeighbors;
                for (index cell = cellBegin(worker); cell < cellBegin(worker + 1); ++cell)
                {
                    graph.offsets[size_t(cell)] = METIS::indexToIdx(adjacency.size());
                    cellNeighbors.clear();
                    fillNeighbors(cell, cellNeighbors);
                    CompactAdjacencyRow(cellNeighbors);
                    for (auto neighbor : cellNeighbors)
                        adjacency.push_back(METIS::indexToIdx(neighbor));
                } });
            std::vector<size_t> starts(size_t(workers) + 1, 0);
            for (int worker = 0; worker < workers; ++worker)
                starts[size_t(worker) + 1] = CheckedSize::Add(starts[size_t(worker)], adjacencyByWorker[size_t(worker)].size());
            graph.offsets.back() = METIS::indexToIdx(starts.back());
            graph.adjacency.resize(starts.back());
            OMP::ForSetupRowsWithThreads(0, workers, workers, [&](index worker)
                                         {
                const auto first = starts[size_t(worker)];
                auto &adjacency = adjacencyByWorker[size_t(worker)];
                std::copy(adjacency.begin(), adjacency.end(), graph.adjacency.begin() + first);
                for (index cell = cellBegin(worker); cell < cellBegin(worker + 1); ++cell)
                    graph.offsets[size_t(cell)] += METIS::indexToIdx(first); });
            return graph;
        }
    }

    NativePartitionGraph BuildOwnedPrimaryCellGraph(const NativeOwnedMeshData &source, const MPIInfo &mpi)
    {
        NativePartitionGraph graph;
        source.LocalStage(mpi, [&]
                          { graph = PrimaryGraph(source); });
        return graph;
    }

    namespace
    {
        NativePartitionGraph FacialGraph(const NativeOwnedMeshData &source, const NativeCellClosure &closure,
                                         const Runtime::ArrayPair<real>::ReadLease *points, std::vector<real> &diameters)
        {
            NativePartitionGraph graph;
            auto cone = closure.cellNodes.Read();
            const auto cells = cone.Source().ReadNumbering();
            auto metadata = closure.cellInfo.ReadCombined();
            std::optional<RelationPeriodicBits> periodic;
            if (closure.cellNodesPbi)
                periodic.emplace(cone, closure.cellNodesPbi->owned, closure.cellNodesPbi->ghost);
            auto query = Query(metadata.View(), cone, false, periodic ? &*periodic : nullptr);
            auto rows = ConnectivityRows::EnumerateSubEntities(
                [&](index cell, int slot)
                { return cone.ConvertedIndex(cell, size_t(slot), Adj_PointToLocal, false); },
                query, cone.RowCount(), cone.Target().NumLocal());
            std::vector<std::vector<NativeNeighborWeight>> neighbors(size_t(cone.NumOwned()));
            for (size_t entity = 0; entity < rows.entity2parent.size(); ++entity)
            {
                const auto &parents = rows.entity2parent[entity];
                if (std::none_of(parents.begin(), parents.end(), [&](index cell)
                                 { return cell < cone.NumOwned(); }))
                    continue;
                DNDS_check_throw_info(!parents.empty() && parents.size() <= 2 &&
                                          (source.periodic || parents.size() == 1 || parents[0] != parents[1]),
                                      "owned partition face has missing, repeated or nonmanifold incidences");
                if (parents.size() != 2 || parents[0] == parents[1])
                    continue;
                real diameter = 0;
                if (points)
                {
                    const auto parent = parents[0];
                    const auto &subs = rows.parent2entity[size_t(parent)];
                    const auto sub = std::find(subs.begin(), subs.end(), index(entity)) - subs.begin();
                    DNDS_check_throw_info(sub < subs.size(), "owned partition face has no parent slot");
                    const auto &nodes = rows.entity2node[entity];
                    std::vector<NodePeriodicBits> bits(nodes.size());
                    if (periodic)
                        query.extractPbi(parent, int(sub), [&](int slot)
                                         { return (*periodic)(parent, size_t(slot)); }, bits.data());
                    std::vector<tPoint> facePoints;
                    for (size_t slot = 0; slot < nodes.size(); ++slot)
                    {
                        auto row = points->BorrowRow(size_t(nodes[slot]));
                        DNDS_check_throw_info(row.size() == 3, "owned partition coordinate width differs");
                        tPoint point{row[0], row[1], row[2]};
                        if (periodic)
                            point = source.periodicInfo.GetCoordByBits(point, bits[slot]);
                        DNDS_check_throw_info(point.allFinite(), "owned partition face coordinate is not finite");
                        for (const auto &other : facePoints)
                            diameter = std::max(diameter, (point - other).norm());
                        facePoints.push_back(point);
                    }
                    DNDS_check_throw_info(std::isfinite(diameter) && diameter > 0, "owned partition face has no finite positive diameter");
                }
                for (size_t side = 0; side < 2; ++side)
                    if (parents[side] < cone.NumOwned())
                    {
                        const auto target = cells.LocalToGlobal(parents[1 - side]);
                        neighbors[size_t(parents[side])].emplace_back(target, diameter);
                    }
            }
            graph.offsets.push_back(0);
            for (auto &row : neighbors)
            {
                CompactAdjacencyRow(row);
                for (const auto &[target, diameter] : row)
                {
                    graph.adjacency.push_back(METIS::indexToIdx(target));
                    if (points)
                        diameters.push_back(diameter);
                }
                graph.offsets.push_back(METIS::indexToIdx(size_t_to_signed<index>(graph.adjacency.size())));
            }
            return graph;
        }
    }

    NativePartitionGraph LocalFacialGraph(const NativeOwnedMeshData &source, const NativeCellClosure &closure)
    {
        std::vector<real> unused;
        return FacialGraph(source, closure, nullptr, unused);
    }

    namespace
    {
        NativePartitionGraph LineGraph(const NativeOwnedMeshData &source)
        {
            NativePartitionGraph result;
            const auto read = source.namedRelations.at(LineEndpointNeighbors()).Read();
            result.offsets.push_back(0);
            for (size_t row = 0; row < read.View().RowCount(); ++row)
            {
                for (auto neighbor : read.BorrowRow(row))
                    result.adjacency.push_back(METIS::indexToIdx(neighbor));
                result.offsets.push_back(METIS::indexToIdx(size_t_to_signed<index>(result.adjacency.size())));
            }
            return result;
        }

        struct Support : Setup::TypedMeshPulls<real>
        {
            const NativeOwnedMeshData &source;
            const NativePartitionOptions &options;
            bool primary = false;
            std::optional<NativeCellClosure> closure;
            Runtime::Array<real> remoteCoordinates;
            std::vector<real> diameters;
            PartitionSupport result;
            explicit Support(const OwnedPartitionInput &in)
                : TypedMeshPulls(in.mpi), source(in.source), options(in.options) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                const auto &o = options;
                DNDS_check_throw_info(source.dimension >= 1 && source.dimension <= 3 &&
                                          (o.edgeWeightMethod == 0 || (source.dimension > 1 && o.edgeWeightMethod == 1 && source.coords)),
                                      "partition needs 1D unit weights or a valid surface/volume weight method");
                for (const auto &[kind, space] : source.spaces)
                    DNDS_check_throw_info(space.Valid() && space.NumGhost() == 0, "owned partition requires owned-only input spaces");
                DNDS_check_throw_info((o.metisType == "KWAY" || o.metisType == "RB") &&
                                          o.metisUfactor > 0 && o.metisSeed >= 0 && o.metisNcuts > 0 && o.ghostLayers > 0 &&
                                          o.metisSeed <= std::numeric_limits<int>::max() - (o.metisNcuts - 1),
                                      "invalid owned partition options");
                auto description = o.metisType;
                for (int value : {source.dimension, int(bool(source.relations[size_t(MeshRelation::CellCells)])),
                                  o.metisUfactor, o.metisSeed, o.edgeWeightMethod, o.metisNcuts, o.ghostLayers,
                                  int(o.deferNewFacesUntilPreparation), int(o.checkContiguity),
                                  int(!source.communication || source.communication->ChecksCollectivePreflight())})
                    description += "/" + std::to_string(value);
                return description;
            }

            DNDS_LOCAL_OPERATOR bool NeedsSupport(bool allowPrimary)
            {
                const auto &cells = source.spaces.at(EntityKind::Cell);
                const bool serial = !cells.NumGlobal() || cells.Owner(0) == cells.Owner(cells.NumGlobal() - 1);
                DNDS_check_throw_info(options.metisType != "RB" || serial, "owned RB partition requires one reader cell rank");
                primary = allowPrimary && serial && !options.checkContiguity && !options.edgeWeightMethod &&
                          source.dimension != 1 && source.relations[size_t(MeshRelation::CellCells)];
                return !primary && source.dimension != 1;
            }

            DNDS_LOCAL_OPERATOR void Coordinates()
            {
                if (!options.edgeWeightMethod)
                    return;
                auto cone = closure->cellNodes.Read();
                const auto &nodes = cone.Target();
                const Setup::PullSource coordinates(nodes);
                std::vector<index> globals;
                globals.reserve(size_t(nodes.NumGhost()));
                for (index row = nodes.NumOwned(); row < nodes.NumLocal(); ++row)
                    globals.push_back(coordinates.numbering.LocalToGlobal(row));
                Pull(coordinates, globals, {{*source.coords, remoteCoordinates}});
            }

            DNDS_LOCAL_OPERATOR void Enumerate()
            {
                if (primary)
                    result.graph = PrimaryGraph(source);
                else if (source.dimension == 1)
                    result.graph = LineGraph(source);
                else if (options.edgeWeightMethod)
                {
                    const Runtime::ArrayPair<real> points{*source.coords, remoteCoordinates};
                    auto coordinates = points.ReadCombined();
                    result.graph = FacialGraph(source, closure.value(), &coordinates, diameters);
                }
                else
                    result.graph = LocalFacialGraph(source, closure.value());
                closure.reset();
            }

            DNDS_LOCAL_OPERATOR void Normalize(const std::vector<index> &sizes, size_t width, real maximum)
            {
                index edges = 0, cells = 0;
                for (int rank : controlRanks)
                {
                    const auto offset = size_t(rank) * width + 2 * slot;
                    auto count = sizes.at(offset);
                    result.counts.push_back(count);
                    cells = CheckedSize::Add(cells, count);
                    edges = CheckedSize::Add(edges, sizes.at(offset + 1));
                }
                DNDS_check_throw_info(source.spaces.at(EntityKind::Cell).NumGlobal() == cells, "invalid cell numbering in partition graph");
                if (options.edgeWeightMethod)
                    ApplyPartitionWeights(diameters, edges, maximum, result.graph);
            }
        };
    }

    std::vector<std::optional<PartitionSupport>> BuildPartitionSupports(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<OwnedPartitionInput>> &inputs, bool allowPrimary)
    {
        Setup::MeshGroup<Support> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        std::array<int, 2> needs{};
        std::vector<std::optional<CellClosureInput>> sources;
        MPI::LocalStage(control, [&]
                        {
            sources.resize(inputs.size());
            for(Support &mesh : batch.members)
            {
                if(mesh.NeedsSupport(allowPrimary))
                {
                    sources[mesh.slot].emplace(CellClosureInput{mesh.source,mesh.mpi});
                    needs[0]=1;
                }
                needs[1]|=mesh.options.edgeWeightMethod;
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needs, control.comm);
        if (needs[0])
        {
            auto closures = BuildNativeCellClosures(control, batch.Context(), sources);
            MPI::LocalStage(control, [&]
                            {
                for(Support &m : batch.members)
                    if(auto &closure=closures[m.slot]) m.closure.emplace(std::move(*closure)); });
        }
        if (needs[1])
            Setup::RunMeshPulls<&Support::Coordinates>(batch);
        std::vector<real> maxima;
        std::vector<index> sizes, local;
        MPI::LocalStage(control, [&]
                        {
            maxima.resize(inputs.size());
            local.resize(2*inputs.size());
            sizes.resize(CheckedSize::Multiply(local.size(),size_t(control.size)));
            for(Support &m : batch.members)
            {
                m.Enumerate();
                local[2*m.slot]=m.source.spaces.at(EntityKind::Cell).NumOwned();
                local[2*m.slot+1]=size_t_to_signed<index>(m.diameters.size());
                for(auto value:m.diameters) maxima[m.slot]=std::max(maxima[m.slot],value);
            } });
        MPI::Allgather(local.data(), int(local.size()), DNDS_MPI_INDEX, sizes.data(), int(local.size()), DNDS_MPI_INDEX, control.comm);
        if (needs[1])
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{maxima.data(), maxima.size()}, control.comm);
        std::vector<std::optional<PartitionSupport>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Support &m : batch.members)
            {
                m.Normalize(sizes,local.size(),maxima[m.slot]);
                results[m.slot].emplace(std::move(m.result));
            } });
        return results;
    }

    NativePartitionGraph BuildOwnedPartitionGraph(const NativeOwnedMeshData &source, const MPIInfo &mpi, int method)
    {
        NativePartitionOptions options;
        options.edgeWeightMethod = method;
        auto supports = BuildPartitionSupports(mpi, source.communication, {OwnedPartitionInput{source, mpi, options}}, false);
        return std::move(supports.front()->graph);
    }
}
