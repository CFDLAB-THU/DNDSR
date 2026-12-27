#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "Geom/Setup/MeshPhases.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include "Geom/Setup/PartitionCounts.hpp"
#include "Geom/Setup/PartitionRows.hpp"
#include "Geom/Transition/NodeSupports.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Transition/CellPermutation.hpp"
#include "Geom/Connectivity/NativeMeshClosure.hpp"
#include "Geom/Transition/LocalCellOrdering.hpp"
#include "Geom/Unstructured/ReaderPartitionGraph.hpp"
#include "Geom/Transition/NativeMeshPartitionGraph.hpp"
#include "Geom/Transition/MeshAdjacencyBindings.hpp"
#include "DNDS/Core/OMP.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_set>
#include <tuple>

namespace DNDS::Geom
{
    namespace
    {
        using RArray = Runtime::Array<index>;
        using MeshTransitionDetail::Bindings;
        using MeshTransitionDetail::FacadeKey;
        RArray BuildIndexRows(const std::vector<std::vector<index>> &rows)
        {
            return Runtime::BuildArrayRows<index>(rows.size(), [&](size_t row)
                                                  { return rows[row].size(); }, [&](size_t row, auto output)
                                                  { std::copy(rows[row].begin(), rows[row].end(), output.begin()); }, {}, true);
        }
        template <class T, class MapValue>
        Runtime::Array<T> ReorderOwnedRows(const Runtime::Array<T> &source, const std::vector<index> &oldToNew,
                                           bool reorderRows, bool remapValues, bool sortValues, MapValue mapValue)
        {
            DNDS_check_throw_info(!reorderRows || oldToNew.size() == source.RowCount(),
                                  "owned reorder permutation extent differs from array rows");
            // Non-cell descriptors retain their rows and values. Published
            // storage is immutable, so aliases can share the source handle
            // instead of cloning every relation unrelated to the local order.
            if (!reorderRows && !remapValues && !sortValues)
                return source;
            auto layout = source.Layout();
            if (reorderRows && layout.IsVariable())
            {
                // The caller supplies a validated permutation. When every row
                // keeps the destination's existing length, the complete shape
                // is unchanged (including uniform CSR/padded rows). Share its
                // immutable metadata; values are still moved independently.
                bool sameShape = true;
                for (index iRow = 0; sameShape && iRow < layout.RowCount(); ++iRow)
                    sameShape = layout.RowSize(iRow) == layout.RowSize(oldToNew[size_t(iRow)]);
                if (!sameShape)
                {
                    std::vector<size_t> sizes(layout.RowCount());
                    for (index iRow = 0; iRow < layout.RowCount(); ++iRow)
                        sizes[size_t(oldToNew[size_t(iRow)])] = size_t(layout.RowSize(iRow));
                    layout = layout.IsPadded() ? Runtime::RowLayout::Padded(sizes, layout.Stride())
                                               : Runtime::RowLayout::Ragged(sizes);
                }
            }
            Runtime::Array<T> result(layout);
            auto input = source.Read();
            auto output = result.Write();
            const auto inputView = input.View();
            const auto outputView = output.View();
            if (!remapValues && !sortValues)
            {
                OMP::ForSetupRows(0, inputView.RowCount(), [&](index oldRow)
                                  {
                    const size_t newRow = reorderRows ? size_t(oldToNew[oldRow]) : oldRow;
                    const auto count = inputView.RowSize(oldRow);
                    DNDS_check_throw_info(newRow < outputView.RowCount() && count == outputView.RowSize(newRow),
                                          "owned reorder changed a row layout");
                    std::copy_n(inputView.Row(oldRow), count, outputView.Row(newRow)); });
                return result;
            }
            OMP::ForSetupRows(0, inputView.RowCount(), [&](index oldRow)
                              {
                const size_t newRow = reorderRows ? size_t(oldToNew[oldRow]) : oldRow;
                // The read lease pins row metadata. Keep its bound outside the
                // element loop; output writes may otherwise inhibit compiler
                // hoisting of the generic CSR/padded row-size loads.
                const auto count = inputView.RowSize(oldRow);
                DNDS_check_throw_info(newRow < outputView.RowCount() && count == outputView.RowSize(newRow),
                                      "owned reorder changed a row layout");
                auto *target = outputView.Row(newRow);
                const auto *sourceRow = inputView.Row(oldRow);
                for (index slot = 0; slot < count; ++slot)
                    target[slot] = remapValues ? mapValue(sourceRow[slot]) : sourceRow[slot];
                if constexpr (std::is_same_v<T, index>)
                    if (sortValues)
                        std::sort(target, target + count); });
            return result;
        }
        /// Pre-face setup ordering needs face neighbors, but enumerating the
        /// whole sub-entity topology is unnecessary. Match the legacy node-set
        /// filter directly over the already-published vertex-sharing Cell2Cell
        /// rows: shared vertices >= dimension means a topological face.
        tLocalMatStruct PrimaryFaceNeighborsFromCellGraph(const NativeOwnedMeshData &source)
        {
            const auto cells = source.spaces.at(EntityKind::Cell);
            DNDS_check_throw_info(cells.NumGhost() == 0 && source.relations[size_t(MeshRelation::CellNodes)] &&
                                      source.relations[size_t(MeshRelation::CellCells)] && source.cellInfo,
                                  "primary local ordering requires owned cell/node/neighbor rows");
            const auto &cellNodes = *source.relations[size_t(MeshRelation::CellNodes)];
            const auto &cellCells = *source.relations[size_t(MeshRelation::CellCells)];
            auto nodes = cellNodes.Read();
            auto neighbors = cellCells.Read();
            auto metadata = source.cellInfo->Read();
            const auto numbering = cells.ReadNumbering();
            std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> nodeBits;
            if (source.periodic)
            {
                DNDS_check_throw_info(source.cellNodesPbi, "periodic primary local ordering requires cell-node frame bits");
                nodeBits.emplace(source.cellNodesPbi->Read());
            }
            tLocalMatStruct graph(size_t(cells.NumOwned()));
            // Hex/tet-boundary graphs have at most six facial neighbors in 3D
            // and four in 2D. Reserving once avoids repeated small-row heap
            // growth while CompactAdjacencyRow still supplies exact storage.
            for (auto &row : graph)
                row.reserve(6);
            constexpr size_t maxVertices = size_t(Elem::CellNumNodeMax);
            const size_t cellCount = size_t(cells.NumOwned());
            DNDS_check_throw_info(cellCount == 0 || maxVertices <= SIZE_MAX / cellCount,
                                  "primary local ordering vertex scratch exceeds address space");
            std::vector<index> vertices(cellCount * maxVertices);
            std::vector<uint8_t> frames;
            if (nodeBits)
                frames.resize(cellCount * maxVertices);
            std::vector<uint8_t> vertexCounts(cellCount);
            for (size_t cell = 0; cell < cellCount; ++cell)
            {
                const auto element = Elem::Element{metadata.View()(cell, 0).getElemType()};
                const int nVertices = element.GetNumVertices();
                DNDS_check_throw_info(nVertices > 0 && size_t(nVertices) <= maxVertices &&
                                          nodes.View().RowSize(cell) == size_t(element.GetNumNodes()),
                                      "primary local ordering cell has an invalid element cone");
                vertexCounts[cell] = uint8_t(nVertices);
                auto *sorted = vertices.data() + cell * maxVertices;
                std::copy_n(nodes.View().Row(cell), nVertices, sorted);
                if (nodeBits)
                {
                    auto *frame = frames.data() + cell * maxVertices;
                    for (int vertex = 0; vertex < nVertices; ++vertex)
                        frame[vertex] = uint8_t(nodeBits->View()(cell, size_t(vertex)));
                    std::array<size_t, maxVertices> order{};
                    for (int vertex = 0; vertex < nVertices; ++vertex)
                        order[size_t(vertex)] = size_t(vertex);
                    std::sort(order.begin(), order.begin() + nVertices, [&](size_t left, size_t right)
                              { return std::pair(sorted[left], frame[left]) < std::pair(sorted[right], frame[right]); });
                    std::array<index, maxVertices> sortedCopy{};
                    std::array<uint8_t, maxVertices> frameCopy{};
                    for (int slot = 0; slot < nVertices; ++slot)
                    {
                        sortedCopy[size_t(slot)] = sorted[order[size_t(slot)]];
                        frameCopy[size_t(slot)] = frame[order[size_t(slot)]];
                    }
                    std::copy_n(sortedCopy.begin(), nVertices, sorted);
                    std::copy_n(frameCopy.begin(), nVertices, frame);
                }
                else
                    std::sort(sorted, sorted + nVertices);
            }
            for (index cell = 0; cell < cells.NumOwned(); ++cell)
            {
                const auto *current = vertices.data() + size_t(cell) * maxVertices;
                const size_t nVertices = vertexCounts[size_t(cell)];
                for (auto neighborGlobal : neighbors.BorrowRow(size_t(cell)))
                {
                    if (neighborGlobal == UnInitIndex)
                        continue;
                    const auto neighbor = numbering.GlobalToLocal(neighborGlobal);
                    if (!neighbor || *neighbor >= cells.NumOwned() || *neighbor == cell)
                        continue;
                    const auto *other = vertices.data() + size_t(*neighbor) * maxVertices;
                    const size_t otherVertices = vertexCounts[size_t(*neighbor)];
                    const uint8_t *currentFrames = nodeBits ? frames.data() + size_t(cell) * maxVertices : nullptr;
                    const uint8_t *otherFrames = nodeBits ? frames.data() + size_t(*neighbor) * maxVertices : nullptr;
                    if (NativePeriodicFacialMatch(current, currentFrames, nVertices, other, otherFrames, otherVertices, size_t(source.dimension)))
                        graph[size_t(cell)].push_back(*neighbor);
                }
                detail::CompactAdjacencyRow(graph[size_t(cell)]);
            }
            return graph;
        }
        struct EntityRemap
        {
            index first = 0;
            const std::vector<index> &newGlobals;
            std::vector<std::pair<index, index>> remote;

            index operator()(index global) const
            {
                if (global >= first && global - first < index(newGlobals.size()))
                    return newGlobals[size_t(global - first)];
                const auto found = std::lower_bound(remote.begin(), remote.end(), global,
                                                    [](const auto &item, index target)
                                                    { return item.first < target; });
                DNDS_check_throw_info(found != remote.end() && found->first == global,
                                      "native transition remap is incomplete");
                return found->second;
            }
        };
        const AdjacencyDescriptor &CanonicalCellNeighbors()
        {
            static const auto key = AdjacencyDescriptor::Composition(Adj::Cell2Node, Adj::Cell2Node.Inverted(), RelationSelection::Any, true);
            return key;
        }

        // Builder-produced CellCells is a facade for the sorted node-star graph.
        // MeshEdit can detach its slots. Only an existing storage alias follows
        // the canonical sort, including after a collectively agreed row transfer.
        bool SortRemappedNeighbors(const AdjacencyDescriptor &key, const RArray &rows, OptionalRef<const RArray> canonical)
        {
            static const auto facade = FacadeKey(size_t(MeshRelation::CellCells));
            return key.order == RelationOrder::SortedUnique ||
                   (canonical && (key == facade || key == Adj::Cell2Cell) &&
                    rows.SharedStorage() == canonical->SharedStorage());
        }

        /// Most aliases remain ordered after numbering changes. Preserve their
        /// shared payload when possible; otherwise sort an independent receiver
        /// copy so topological slot order is never modified through an alias.
        RArray SortOwnedTargets(const RArray &values)
        {
            auto read = values.Read();
            const auto view = read.View();
            bool sorted = true;
            for (index iRow = 0; sorted && iRow < view.RowCount(); ++iRow)
            {
                const auto row = view[iRow];
                sorted = std::is_sorted(row.begin(), row.end());
            }
            if (sorted)
                return values;
            const std::vector<index> noPermutation;
            return ReorderOwnedRows(values, noPermutation, false, false, true, [](index value)
                                    { return value; });
        }
        void Agree(const MPIInfo &mpi, const std::string &signature, const std::shared_ptr<Runtime::CommunicationContext> &communication)
        {
            int length = mpi.rank == 0 ? IndexBounds::Cast<int>(signature.size(), "Geom MPI schedule length", mpi.rank) : 0;
            MPI_Bcast(&length, 1, MPI_INT, 0, mpi.comm);
            std::string expected = mpi.rank == 0 ? signature : std::string(size_t(length), '\0');
            MPI_Bcast(expected.data(), length, MPI_CHAR, 0, mpi.comm);
            FieldTransferDetail::LocalStage(mpi, communication, [&]
                                            { DNDS_check_throw_info(signature == expected, "native transition schedules differ"); });
        }
    }

    NativeMeshTransition::Recreation::Recreation(NativeOwnedMeshData &capture, const ReorderInput &request)
        : retained(request)
    {
        const auto &bindings = Bindings();
        for (auto kind : request.destroyKinds)
        {
            DNDS_check_throw_info((kind == EntityKind::Face || kind == EntityKind::Edge) && capture.spaces.count(kind),
                                  "only existing native Face or Edge families can be reconstructed");
            starts.emplace(kind, capture.identity.nextIds.at(kind));
            capture.spaces.erase(kind);
            capture.ids.erase(kind);
            capture.identity.nextIds.erase(kind);
            for (size_t slot = 0; slot < capture.relations.size(); ++slot)
                if (bindings[slot].from == kind || bindings[slot].to == kind)
                    capture.relations[slot].reset();
            for (auto item = capture.namedRelations.begin(); item != capture.namedRelations.end();)
            {
                const auto path = item->first.Path();
                if (std::find(path.begin(), path.end(), kind) != path.end())
                    item = capture.namedRelations.erase(item);
                else
                    ++item;
            }
            if (capture.provenance)
            {
                capture.provenance->sourceIds.erase(kind);
                capture.provenance->sourceKinds.erase(kind);
                if (capture.provenance->sourceIds.empty())
                    capture.provenance.reset();
            }
            if (kind == EntityKind::Face)
            {
                capture.faceInfo.reset();
                capture.cellFacesPbi.reset();
                capture.faceNodesPbi.reset();
                capture.relations[size_t(MeshRelation::CellFaceCells)].reset();
                capture.requirements.faces = capture.requirements.cellFaceNeighbors = capture.requirements.allFaceCellsLocal = false;
            }
            else
            {
                capture.edgeInfo.reset();
                capture.cellEdgesPbi.reset();
                capture.edgeNodesPbi.reset();
                capture.requirements.edges = false;
            }
        }
        retained.destroyKinds.clear();
    }

    NativeMeshTransitionResult NativeMeshTransition::Build(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                           const ReorderInput &input, int ghostLayers)
    {
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, !source.PreparationCommunication() || source.PreparationCommunication()->ChecksCollectivePreflight());
        // Reconstruction first removes only the requested native families.
        // Retained relations, IDs and ancestry then use the normal exact move.
        // New target IDs begin at the old family's high-water mark.
        const std::set<EntityKind> requested(input.destroyKinds.begin(), input.destroyKinds.end());
        std::string reconstruction;
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        {
            source.Validate();
            if (input.sourceOrder)
                input.sourceOrder->Validate([&](EntityKind kind) { return source.Entities(kind); });
            DNDS_check_throw_info(ghostLayers >= 1,"native transition requires positive closure");
            for (auto kind : requested)
            {
                DNDS_check_throw_info((kind == EntityKind::Face || kind == EntityKind::Edge) && source.HasEntities(kind),
                                      "only existing native Face or Edge families can be reconstructed");
                reconstruction += std::to_string(int(kind))+";";
            }
            for (const auto &map : input.explicitMaps)
                DNDS_check_throw_info(!input.destroyKinds.count(map.kind),"cannot place a reconstructed family");
            for (const auto &follow : input.follows)
                DNDS_check_throw_info(!input.destroyKinds.count(follow.follower) && !input.destroyKinds.count(follow.leader),
                                      "cannot follow through a reconstructed family"); });
        Agree(mpi, reconstruction, source.PreparationCommunication());
        if (input.destroyKinds.empty())
            return BuildImpl(source, mpi, input, ghostLayers, nullptr);
        auto capture = NativeMeshAssembler::CaptureOwned(source, mpi);
        std::optional<Recreation> recreation;
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        { recreation.emplace(capture, input); });
        auto moved = BuildOwnedImpl(capture, mpi, recreation->retained, nullptr);
        // Field source associations are the original publication, not the
        // temporary owned-family projection with equivalent numbering.
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        {
            moved.sourceSpaces.clear();
            for (const auto &[kind,family] : source._spaces) moved.sourceSpaces.emplace(kind,family.identity); });
        moved.owned = NativeMeshTopology::Build(std::move(moved.owned), mpi, input.destroyKinds.count(EntityKind::Face),
                                                input.destroyKinds.count(EntityKind::Edge), recreation->starts);
        NativeMeshTransitionResult result;
        result.transfers = std::move(moved.transfers);
        result.incoming = std::move(moved.incoming);
        result.sourceSpaces = std::move(moved.sourceSpaces);
        result.state = AssembleNativeMesh(mpi, std::move(moved.owned), ghostLayers);
        return result;
    }

    NativeMeshTransitionResult NativeMeshTransition::ReorderLocalCells(UnstructuredMesh &source,
                                                                       const LocalCellOrderingSettings &settings, int ghostLayers)
    {
        Runtime::CommunicationDetail::AgreePolicy(source.getMPI().comm, !source.PreparationCommunication() || source.PreparationCommunication()->ChecksCollectivePreflight());
        std::optional<Runtime::VersionTracker::ReadLease> pin;
        FieldTransferDetail::LocalStage(source.getMPI(), source.PreparationCommunication(), [&]
                                        { pin.emplace(source.versions.Read()); });
        const auto ordering = BuildLocalCellOrdering(source, settings);
        ReorderInput input;
        input.localPermutations.emplace(EntityKind::Cell, ordering.oldToNew);
        auto result = Build(*source.CurrentNativeState(), source.getMPI(), input, ghostLayers);
        result.state = result.state->WithLocalPartitions(ordering.subregionStarts);
        return result;
    }

    NativeMeshTransitionResult NativeMeshTransition::ReorderLocalCells(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                                       int nParts, int nPartsInner, int ghostLayers)
    {
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, !source.PreparationCommunication() || source.PreparationCommunication()->ChecksCollectivePreflight());
        nParts = std::max(nParts, 1);
        nPartsInner = std::max(nPartsInner, 1);
        detail::CellPermutationResult permutation;
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        {
            source.Validate();
            DNDS_check_throw_info(int64_t(nParts) * nPartsInner < std::numeric_limits<int>::max() && ghostLayers >= 1,
                                  "native local reorder partition count or closure is invalid");
            source.CheckRequirements(source.Requirements().faces ? MeshReadRequirements::CellFlux() : MeshReadRequirements::Primary());
            const auto &view = source.BorrowHostView();
            // Private-cell sorting below intentionally uses full node-neighbor
            // connectivity, including remote vertex-only contacts.
            for (index cell = 0; cell < view.NumCell(); ++cell)
                for (auto other : view.CellCells(cell))
                    DNDS_check_throw_info(other >= 0 && other < view.NumCellProc(),
                                          "native local reorder requires local owned CellCells closure"); });
        Agree(mpi, "local:" + std::to_string(nParts) + ":" + std::to_string(nPartsInner) + ":" + std::to_string(ghostLayers), source.PreparationCommunication());
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        {
            auto graph = source.Requirements().faces ? source.BuildLocalCellNeighbors()
                                                     : detail::BuildPrimaryLocalCellNeighbors(source);
            // Source setup historically reorders before face interpolation:
            // its vertex-derived facial graph is sorted and duplicate-free.
            // Face-slot order, including repeated periodic neighbors, must
            // not change the METIS/RCM permutation for that setup path.
            for (auto &row : graph)
            {
                std::sort(row.begin(), row.end());
                row.erase(std::unique(row.begin(), row.end()), row.end());
            }
            struct CellRows
            {
                const UnstructuredMeshView &view;
                auto operator[](index row) const { return view.CellCells(row); }
            } rows{source.BorrowHostView()};
            if (source.NumOwned(EntityKind::Cell) == 0)
                permutation.localPartitionStarts.assign(size_t(nParts) + 1, 0);
            else
                permutation = detail::ComputeCellPermutation(graph, rows, source.NumOwned(EntityKind::Cell), nParts, nPartsInner); });
        auto result = BuildImpl(source, mpi, {}, ghostLayers, std::cref(permutation.cellOld2New));
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        { result.state = result.state->WithLocalPartitions(std::move(permutation.localPartitionStarts)); });
        return result;
    }

    NativeMeshTransitionResult NativeMeshTransition::BuildImpl(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                               const ReorderInput &input, int ghostLayers,
                                                               OptionalRef<const std::vector<index>> cellOld2New)
    {
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, !source.PreparationCommunication() || source.PreparationCommunication()->ChecksCollectivePreflight());
        auto moved = BuildOwnedImpl(NativeMeshAssembler::CaptureOwned(source, mpi), mpi, input, cellOld2New);
        NativeMeshTransitionResult result;
        result.transfers = std::move(moved.transfers);
        result.incoming = std::move(moved.incoming);
        // Owned capture has deliberately detached ghost mappings. External
        // fields must still validate against the original published spaces.
        FieldTransferDetail::LocalStage(mpi, source.PreparationCommunication(), [&]
                                        {
            for (const auto &[kind, family] : source._spaces)
                result.sourceSpaces.emplace(kind, family.identity); });
        result.state = AssembleNativeMesh(mpi, std::move(moved.owned), ghostLayers);
        return result;
    }

    /// Mesh-local graph construction and relabeling. The primary path
    /// requests only referenced remote cell numbers. When full topology
    /// exists the shared owned transition remaps all retained families.
    struct NativeMeshTransition::Ordering : Setup::MeshPulls
    {
        const NativeOwnedMeshData &source;
        const int nParts, nPartsInner;
        const bool coreFirst, hasCachedFacialLocal, primary, checked;
        detail::CellPermutationResult order;
        std::vector<index> remote, newGlobalValues;
        RArray remoteNewGlobals;
        index first = 0;
        explicit Ordering(const OrderInput &input)
            : MeshPulls(input.mpi), source(input.source),
              nParts(std::max(input.nParts, 1)), nPartsInner(std::max(input.nPartsInner, 1)),
              coreFirst(input.coreFirst), hasCachedFacialLocal(source.namedRelations.count(NativeSetupFacialCellNeighborsKey())),
              primary(!source.requirements.faces && !source.spaces.count(EntityKind::Face)),
              checked(!source.communication || source.communication->ChecksCollectivePreflight()) {}

        bool NeedsStar() const
        {
            return coreFirst && !(source.cellCellsComplete && source.relations[size_t(MeshRelation::CellCells)]);
        }

        bool NeedsClosure() const
        {
            return NeedsStar() || (!hasCachedFacialLocal && source.requirements.faces);
        }

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            DNDS_check_throw_info(int64_t(nParts) * nPartsInner < std::numeric_limits<int>::max(), "owned local partition count overflows");
            return std::to_string(nParts) + ":" + std::to_string(nPartsInner) + ":" + std::to_string(coreFirst) + ":" +
                   std::to_string(source.dimension) + ":" + std::to_string(hasCachedFacialLocal) + ":" +
                   std::to_string(NeedsStar()) + ":" + std::to_string(primary) + ":" + std::to_string(source.requirements.faces) +
                   (checked ? "/checked" : "/local");
        }

        DNDS_LOCAL_OPERATOR void Compute(const std::optional<NativeCellClosure> &closure)
        {
            auto &permutation = order;
            const auto cachedFacial = source.namedRelations.find(NativeSetupFacialCellNeighborsKey());
            std::optional<detail::NativePartitionGraph> facial;
            if (hasCachedFacialLocal)
            {

                facial.emplace();
                auto rows = cachedFacial->second.Read();
                const auto view = rows.View();
                const auto nGlobal = source.spaces.at(EntityKind::Cell).NumGlobal();
                DNDS_check_throw_info(view.RowCount() == source.spaces.at(EntityKind::Cell).NumOwned(),
                                      "cached facial graph row count differs from owned cells");
                std::vector<index> rawOffsets(size_t(view.RowCount()) + 1, 0);
                const index total = OMP::ExclusivePrefixRows(
                    view.RowCount(),
                    [&](index row) noexcept -> index
                    { return index(view.RowSize(row)); },
                    [&](index row, index offset) noexcept
                    { rawOffsets[size_t(row)] = offset; });
                DNDS_check_throw_info(total <= index(std::numeric_limits<idx_t>::max()),
                                      "cached facial graph adjacency exceeds METIS extent");
                facial->offsets.resize(size_t(view.RowCount()) + 1, 0);
                for (size_t row = 0; row <= size_t(view.RowCount()); ++row)
                    facial->offsets[row] = METIS::indexToIdx(rawOffsets[row]);
                facial->adjacency.resize(size_t(facial->offsets.back()));
                OMP::ForSetupRows(0, view.RowCount(), [&](index row)
                                  {
                    const auto sourceRow = view[row];
                    auto *target = facial->adjacency.data() + facial->offsets[size_t(row)];
                    // The private descriptor is SortedUnique. Relation validation
                    // has already proved strictly increasing rows under its lease;
                    // copying or re-sorting them would repeat that proof per row.
                    for (size_t slot = 0; slot < sourceRow.size(); ++slot)
                    {
                        const auto global = sourceRow[slot];
                        DNDS_check_throw_info(global >= 0 && global < nGlobal, "cached facial graph contains an invalid cell");
                        target[slot] = METIS::indexToIdx(global);
                    } });
            }

            else if (source.requirements.faces)
                facial.emplace(detail::LocalFacialGraph(source, closure.value()));
            const auto *nodeStar = NeedsStar() ? &closure.value() : nullptr;
            const auto cells = source.spaces.at(EntityKind::Cell);
            const auto cellNumbering = cells.ReadNumbering();
            tLocalMatStruct graph(size_t(cells.NumOwned()));
            std::vector<uint8_t> hasRemote(size_t(cells.NumOwned()), 0);

            if (!hasCachedFacialLocal && !source.requirements.faces)
                graph = PrimaryFaceNeighborsFromCellGraph(source);
            else
            {
                OMP::ForSetupRows(0, cells.NumOwned(), [&](index cell)
                                  {
                    auto &row = graph[size_t(cell)];
                    const auto begin = facial->offsets[size_t(cell)];
                    const auto end = facial->offsets[size_t(cell + 1)];
                    row.reserve(size_t(end - begin));
                    for (idx_t slot = begin; slot < end; ++slot)
                        if (const auto local = cellNumbering.GlobalToLocal(index(facial->adjacency[size_t(slot)])))
                            row.push_back(*local); });
            }
            if (nodeStar)
            {
                auto cone = nodeStar->cellNodes.Read();
                const auto rows = cone.View();
                std::unordered_set<index> remoteNodes;
                for (index cell = cone.NumOwned(); cell < cone.Rows(); ++cell)
                    for (auto node : rows[cell])
                        remoteNodes.insert(node);
                for (index cell = 0; cell < cone.NumOwned(); ++cell)
                    for (auto node : rows[cell])
                        if (remoteNodes.count(node))
                        {
                            hasRemote[cell] = 1;
                            break;
                        }
            }
            else if (coreFirst || hasCachedFacialLocal || source.requirements.faces)
            {
                DNDS_check_throw_info(source.relations.at(size_t(MeshRelation::CellCells)),
                                      "cell ordering requires cell neighbor rows");
                auto all = source.relations.at(size_t(MeshRelation::CellCells))->Read();
                const auto allView = all.View();
                OMP::ForSetupRows(0, cells.NumOwned(), [&](index cell)
                                  {
                    const auto row = allView[cell];
                    for (auto global : row)
                    {
                        if (global == UnInitIndex)
                            continue;
                        DNDS_check_throw_info(global >= 0 && global < cells.NumGlobal(), "owned cell neighbor is unavailable");
                        const auto local = cellNumbering.GlobalToLocal(global);
                        if (!local || *local >= cells.NumOwned())
                            hasRemote[size_t(cell)] = 1;
                    } });
            }
            if (cells.NumOwned() == 0)
                permutation.workers.resize(nParts);
            else
            {
                const std::vector<std::vector<index>> unusedRows;
                permutation = detail::ComputeCellPermutation(graph, unusedRows, cells.NumOwned(), nParts, nPartsInner,
                                                             std::cref(hasRemote), coreFirst);
            }
        }

        DNDS_LOCAL_OPERATOR void Request()
        {
            if (!primary)
                return;
            const auto &cellOld2New = order.cellOld2New;
            first = source.spaces.at(EntityKind::Cell)._global->ROffsets()[size_t(mpi.rank)];
            const auto oldCells = source.spaces.at(EntityKind::Cell);
            DNDS_check_throw_info(oldCells.NumGhost() == 0 && cellOld2New.size() == size_t(oldCells.NumOwned()),
                                  "primary owned reorder requires a complete owned-cell permutation");
            auto &referenced = remote;
            std::unordered_set<uintptr_t> scannedTargets;
            auto collectTargets = [&](const AdjacencyDescriptor &key, const RArray &rows)
            {
                if (key.to != EntityKind::Cell)
                    return;
                if (!scannedTargets.insert(reinterpret_cast<uintptr_t>(rows.SharedStorage().get())).second)
                    return;
                auto read = rows.Read();
                const auto view = read.View();
                for (index iRow = 0; iRow < view.RowCount(); ++iRow)
                    for (auto global : view[iRow])
                        // Only remote numbering needs a closure transfer.
                        // Keep invalid remote IDs for checked owner lookup.
                        if (global != UnInitIndex && (global < first || global - first >= oldCells.NumOwned()))
                            referenced.push_back(global);
            };
            for (size_t slot = 0; slot < source.relations.size(); ++slot)
                if (source.relations[slot])
                    collectTargets(Bindings()[slot], *source.relations[slot]);
            for (const auto &[key, rows] : source.namedRelations)
                if (!(key == NativeSetupFacialCellNeighborsKey()))
                    collectTargets(key, rows);
            std::sort(referenced.begin(), referenced.end());
            referenced.erase(std::unique(referenced.begin(), referenced.end()), referenced.end());

            RArray newGlobals(Runtime::RowLayout::Dense(size_t(oldCells.NumOwned()), 1));
            newGlobalValues.resize(size_t(oldCells.NumOwned()));
            {
                auto write = newGlobals.Write();
                const auto view = write.View<Runtime::FixedRows<1, 1>>();
                for (index iRow = 0; iRow < view.RowCount(); ++iRow)
                {
                    DNDS_check_throw_info(cellOld2New[iRow] >= 0 && cellOld2New[iRow] < oldCells.NumOwned(),
                                          "owned cell permutation target is out of range");
                    view(iRow, 0) = newGlobalValues[iRow] = first + cellOld2New[iRow];
                }
            }

            Pull(Setup::PullSource(oldCells), remote, {{newGlobals, remoteNewGlobals}});
        }

        DNDS_LOCAL_OPERATOR NativeOwnedMeshTransitionResult Finish()
        {
            const auto &cellOld2New = order.cellOld2New;
            const auto &oldCells = source.spaces.at(EntityKind::Cell);
            EntityRemap remap{first, newGlobalValues, {}};
            if (!remote.empty())
            {
                auto read = remoteNewGlobals.Read();
                const auto view = read.View();
                DNDS_check_throw_info(view.RowCount() == remote.size(), "primary owned reorder lost remote cell targets");
                remap.remote.reserve(remote.size());
                for (size_t row = 0; row < remote.size(); ++row)
                    remap.remote.emplace_back(remote[row], view(row, 0));
            }
            auto mappedCell = [&](index value)
            { return value == UnInitIndex ? value : remap(value); };

            NativeOwnedMeshTransitionResult result;
            result.sourceSpaces = source.spaces;
            auto owned = source;
            // Fixed and named descriptors commonly alias the same immutable
            // payload. Apply a cell-row permutation once per payload and
            // transformation, then let aliases retain the same result handle.
            using ReorderKey = std::tuple<uintptr_t, bool, bool, bool>;
            std::map<ReorderKey, RArray> reordered;
            const auto canonical = source.namedRelations.find(CanonicalCellNeighbors());
            auto reorder = [&](const RArray &rows, const AdjacencyDescriptor &key) -> RArray
            {
                const bool sourceCell = key.from == EntityKind::Cell;
                const bool targetCell = key.to == EntityKind::Cell;
                const bool sorted = SortRemappedNeighbors(key, rows, canonical == source.namedRelations.end() ? nullptr : OptionalRef(canonical->second));
                const ReorderKey identity{reinterpret_cast<uintptr_t>(rows.SharedStorage().get()),
                                          sourceCell, targetCell, sorted};
                auto found = reordered.find(identity);
                if (found != reordered.end())
                    return found->second;
                auto moved = ReorderOwnedRows(rows, cellOld2New, sourceCell, targetCell, sorted, mappedCell);
                reordered.emplace(identity, moved);
                return moved;
            };
            // A local permutation preserves all rank extents. Rebind a
            // detached owned numbering without a new size discovery.
            auto global = std::make_shared<GlobalOffsetsMapping>(*oldCells._global);
            auto ghost = std::make_shared<OffsetAscendIndexMapping>(first, oldCells.NumOwned(),
                                                                    OffsetAscendIndexMapping::OwnedOnly{mpi.size});
            EntitySpace next(EntityKind::Cell, oldCells._mpi, oldCells.NumOwned(), 0, oldCells._identity,
                             oldCells._stamp, std::move(global), std::move(ghost), oldCells._versions);
            next._publishedMaps = true;
            next._communication = oldCells._communication;
            owned.spaces.insert_or_assign(EntityKind::Cell, std::move(next));
            for (size_t slot = 0; slot < source.relations.size(); ++slot)
                if (source.relations[slot])
                {
                    const auto key = FacadeKey(slot);
                    auto moved = reorder(*source.relations[slot], key);
                    owned.relations[slot] = std::move(moved);
                }
            owned.namedRelations.clear();
            for (const auto &[key, rows] : source.namedRelations)
            {
                if (key == NativeSetupFacialCellNeighborsKey())
                    continue;
                auto moved = reorder(rows, key);
                owned.namedRelations.emplace(key, std::move(moved));
            }
            if (source.cellInfo)
                owned.cellInfo = ReorderOwnedRows(*source.cellInfo, cellOld2New, true, false, false, [](const ElemInfo &value)
                                                  { return value; });
#define DNDS_REORDER_CELL_COMPANION(member) \
    if (source.member)                      \
    owned.member = ReorderOwnedRows(*source.member, cellOld2New, true, false, false, [](const NodePeriodicBits &value) { return value; })
            DNDS_REORDER_CELL_COMPANION(cellNodesPbi);
            DNDS_REORDER_CELL_COMPANION(cellFacesPbi);
            DNDS_REORDER_CELL_COMPANION(cellEdgesPbi);
#undef DNDS_REORDER_CELL_COMPANION
            if (source.provenance)
                for (auto &[kind, ids] : owned.provenance->sourceIds)
                    if (kind == EntityKind::Cell)
                        ids = ReorderOwnedRows(ids, cellOld2New, true, false, false, [](index value)
                                               { return value; });
            owned.ids[EntityKind::Cell] = ReorderOwnedRows(source.ids.at(EntityKind::Cell), cellOld2New, true, false, false,
                                                           [](index value)
                                                           { return value; });

            for (const auto &[kind, old] : source.spaces)
            {
                std::vector<index> permutation(cellOld2New);
                if (kind != EntityKind::Cell)
                {
                    permutation.resize(size_t(old.NumOwned()));
                    std::iota(permutation.begin(), permutation.end(), index(0));
                }
                result.transfers.emplace(kind, PermutationTransfer::fromLocalPermutation(permutation, old._global, mpi));
            }
            result.owned = std::move(owned);
            return result;
        }
    };

    NativeOwnedMeshTransitionResult NativeMeshTransition::ReorderOwnedCells(
        const NativeOwnedMeshData &source, const MPIInfo &mpi, int nParts, int nPartsInner, bool coreFirst)
    {
        auto results = ReorderOwnedCellsBatch(mpi, source.communication, {OrderInput{source, mpi, nParts, nPartsInner, coreFirst}});
        return std::move(results.front().value());
    }

    NativeOwnedMeshTransitionResult NativeMeshTransition::BuildOwned(const NativeOwnedMeshData &source, const MPIInfo &mpi,
                                                                     const ReorderInput &input)
    {
        return BuildOwnedImpl(source, mpi, input, nullptr, true);
    }

    /// Detached per-mesh storage. Discovery and consumption operate on
    /// local buffers. RunOwned owns all cross-mesh lookup submissions and
    /// keeps the retained source alive until the last send has retired.
    struct NativeMeshTransition::OwnedMove
    {
        const NativeOwnedMeshData &source;
        MPIInfo mpi;
        const ReorderInput &input;
        OptionalRef<const std::vector<index>> cellOld2New;
        bool validateOwnedProvenance, serialOwned = false;
        OwnedMove(const NativeOwnedMeshData &source, MPIInfo mpi, const ReorderInput &input,
                  OptionalRef<const std::vector<index>> cellOld2New, bool validate)
            : source(source), mpi(mpi), input(input), cellOld2New(cellOld2New), validateOwnedProvenance(validate) {}

        NativeOwnedMeshTransitionResult result;
        std::map<EntityKind, EntitySpace> oldSpaces, spaces;
        std::map<AdjacencyDescriptor, NativeNamedRelation> original;
        std::map<EntityKind, std::vector<MPI_int>> placements;
        std::string schedule;
        RArray noGhostRows;

        static constexpr int families = int(EntityKind::NUM_KINDS);
        using Counts = Setup::PartitionCounts<families>;
        Counts counts;
        size_t slot = 0;
        std::vector<int> controlRanks;
        std::map<EntityKind, PermutationTransfer> allTransfers;
        std::map<EntityKind, EntityRemap> remap;
        std::map<AdjacencyDescriptor, RArray> movedRelations;
        struct Follow
        {
            EntityKind follower, leader;
            const MeshAdjacencyRead &relation;
        };
        std::vector<std::vector<Follow>> levels;
        std::map<EntityKind, std::vector<index>> requested, leaderRanks;

        void Describe()
        {
            // Build validates against the published order before CaptureOwned detaches ghost maps.
            if (validateOwnedProvenance && input.sourceOrder)
                input.sourceOrder->Validate([&](EntityKind kind) -> const EntitySpace &
                                            { return source.spaces.at(kind); });
            noGhostRows = BuildIndexRows({});
            DNDS_check_throw_info(input.destroyKinds.empty(), "owned transition requires retained entity kinds");
            int rank = -1, size = 0;
            MPI_Comm_rank(mpi.comm, &rank);
            MPI_Comm_size(mpi.comm, &size);
            DNDS_check_throw_info(rank == mpi.rank && size == mpi.size, "native transition MPIInfo differs from communicator");
            for (const auto &[kind, family] : source.spaces)
            {
                family.Validate();
                EntitySpace::CheckCommunicator(family._mpi.comm, mpi.comm);
                DNDS_check_throw_info(family.Kind() == kind && family.NumGhost() == 0,
                                      "owned transition requires matching owned-only entity spaces");
                oldSpaces.emplace(kind, family);
            }
            for (size_t slot = 0; slot < source.relations.size(); ++slot)
                if (source.relations[slot])
                    original.emplace(FacadeKey(slot), NativeNamedRelation{{*source.relations[slot], noGhostRows}, Adj_PointToGlobal});
            for (const auto &[key, relation] : source.namedRelations)
                DNDS_check_throw_info(original.emplace(key, NativeNamedRelation{{relation, noGhostRows}, Adj_PointToGlobal}).second,
                                      "reserved native transition descriptor collision");
            for (const auto &map : input.explicitMaps)
            {
                DNDS_check_throw_info(oldSpaces.count(map.kind) && map.targetRanks.size() == size_t(oldSpaces.at(map.kind).NumOwned()) &&
                                          placements.emplace(map.kind, map.targetRanks).second,
                                      "invalid native placement family or extent");
                for (auto target : map.targetRanks)
                    DNDS_check_throw_info(target >= 0 && target < mpi.size, "invalid native placement rank");
                schedule += "m" + std::to_string(int(map.kind)) + ";";
            }
            DNDS_check_throw_info(input.localPermutations.empty() ||
                                      (input.explicitMaps.empty() && input.follows.empty() && !cellOld2New),
                                  "local entity permutations cannot mix with placement/follow or cell-specialized ordering");
            for (const auto &[kind, permutation] : input.localPermutations)
            {
                DNDS_check_throw_info(oldSpaces.count(kind) && permutation.size() == size_t(oldSpaces.at(kind).NumOwned()),
                                      "local entity permutation extent or kind differs");
                std::vector<uint8_t> seen(permutation.size(), 0);
                for (auto target : permutation)
                {
                    DNDS_check_throw_info(target >= 0 && target < index(permutation.size()) && !seen[target],
                                          "local entity permutation is not bijective");
                    seen[target] = 1;
                }
                schedule += "l" + std::to_string(int(kind)) + ";";
            }
            for (const auto &follow : input.follows)
                schedule += "f" + std::to_string(int(follow.follower)) + ":" + std::to_string(int(follow.leader)) + ":" + follow.follower2leader.Signature();
            schedule += cellOld2New ? "local" : "partition";
            for (const auto &[key, unused] : original)
                schedule += key.Signature();
            for (const auto &[kind, space] : oldSpaces)
                schedule += "/e" + std::to_string(int(kind));
            for (bool present : {bool(source.coords), bool(source.nodeWallDist), bool(source.cellInfo),
                                 bool(source.bndInfo), bool(source.faceInfo), bool(source.edgeInfo),
                                 bool(source.cellNodesPbi), bool(source.bndNodesPbi), bool(source.cellFacesPbi),
                                 bool(source.faceNodesPbi), bool(source.cellEdgesPbi), bool(source.edgeNodesPbi)})
                schedule += present ? "Y" : "N";
            if (source.provenance)
                for (const auto &[kind, rows] : source.provenance->sourceIds)
                    schedule += "/p" + std::to_string(int(kind));
            result.sourceSpaces = oldSpaces;
            // Each space already has the complete per-rank length table.
            // Reuse it instead of probing the current owner collectively.
            const auto &cells = oldSpaces.at(EntityKind::Cell);
            serialOwned = !cellOld2New && cells.NumGlobal() > 0;
            if (serialOwned)
            {
                const auto owner = cells.Owner(0);
                for (const auto &[kind, old] : oldSpaces)
                    serialOwned &= old._global->RLengths().at(owner) == old.NumGlobal();
            }
            schedule += serialOwned ? "/single" : "/distributed";
        }

        // SharedStorage identifies the complete immutable shape/value record,
        // unlike the allocation identity, which can back distinct row views.
        using PayloadKey = std::tuple<uintptr_t, uintptr_t, EntityKind, EntityKind, MeshAdjState>;
        static PayloadKey PayloadIdentity(const AdjacencyDescriptor &key, const NativeNamedRelation &values)
        {
            return PayloadKey{reinterpret_cast<uintptr_t>(values.rows.owned.SharedStorage().get()),
                              reinterpret_cast<uintptr_t>(values.rows.ghost.SharedStorage().get()),
                              key.from, key.to, values.state};
        }
        // Keep one validated adjacency scope per descriptor for this complete
        // transition. Follow placement, remote-map discovery and remapping all
        // consume immutable input rows; reacquiring the same scope would rescan
        // unchanged values. The adjacency layer proves shared content checks;
        // every descriptor still receives its own checked retained scope.
        std::map<AdjacencyDescriptor, std::unique_ptr<MeshAdjacencyRead>> inputReads;
        const MeshAdjacencyRead &AcquireInput(const AdjacencyDescriptor &key)
        {
            auto found = inputReads.find(key);
            if (found == inputReads.end())
            {
                const auto &values = original.at(key);
                const auto identity = PayloadIdentity(key, values);
                std::vector<AdjacencyDescriptor> aliases;
                for (const auto &[candidate, payload] : original)
                    if (PayloadIdentity(candidate, payload) == identity)
                        aliases.push_back(candidate);
                auto reads = MeshAdjacencyRead::AcquireAliases(aliases, oldSpaces.at(key.from), oldSpaces.at(key.to),
                                                               values.state, values.rows.owned, std::cref(values.rows.ghost));
                for (index iAlias = 0; iAlias < index(aliases.size()); ++iAlias)
                    inputReads.emplace(aliases[iAlias], std::make_unique<MeshAdjacencyRead>(std::move(reads[iAlias])));
                found = inputReads.find(key);
            }
            return *found->second;
        }

        DNDS_LOCAL_OPERATOR bool NeedsSupport(MeshRelation target) const
        {
            return !original.count(FacadeKey(size_t(target)));
        }

        MeshAdjacencyRead ReadCone(MeshRelation sourceSlot) const
        {
            const auto &cone = original.at(FacadeKey(size_t(sourceSlot)));
            const auto &key = Bindings()[size_t(sourceSlot)];
            return MeshAdjacencyRead(key, oldSpaces.at(key.from), oldSpaces.at(key.to), cone.state,
                                     cone.rows.owned, std::cref(cone.rows.ghost));
        }

        DNDS_LOCAL_OPERATOR void InstallSupport(MeshRelation target, const RArray &rows)
        {
            original.emplace(FacadeKey(size_t(target)), NativeNamedRelation{{rows, noGhostRows}, Adj_PointToGlobal});
        }

        DNDS_LOCAL_OPERATOR void PrepareFollows()
        {
            const auto boundaryPlacement = source.periodic
                                               ? AdjacencyDescriptor::Composition(Adj::Bnd2Node, Adj::Cell2Node.Inverted(), RelationSelection::Exact, false,
                                                                                  "geom.boundary.physical-frame-face", 1, RelationPeriodicPolicy::FrameMatched)
                                               : Adj::Bnd2Cell;
            if (source.periodic && !original.count(boundaryPlacement))
            {
                // Full snapshots/archives may predate the optional named
                // exact relation. The physical facade contract already puts
                // the boundary's own side in slot 0. Publish a distinct exact
                // side relation; never change/truncate its coupled support.
                const auto &physical = original.at(FacadeKey(size_t(MeshRelation::BoundaryCells)));
                MeshAdjacencyRead read(Adj::Bnd2Cell, oldSpaces.at(EntityKind::Bnd), oldSpaces.at(EntityKind::Cell),
                                       physical.state, physical.rows.owned, std::cref(physical.rows.ghost));
                std::vector<std::vector<index>> sides(size_t(read.NumOwned()));
                for (index boundary = 0; boundary < read.NumOwned(); ++boundary)
                {
                    DNDS_check_throw_info(read.RowSize(boundary) >= 1 && !read.ReadEntry(boundary, 0).absent,
                                          "periodic boundary placement requires its physical side in slot zero");
                    sides[size_t(boundary)] = {read.ReadEntry(boundary, 0).global};
                }
                original.emplace(boundaryPlacement, NativeNamedRelation{{BuildIndexRows(sides), BuildIndexRows({})}, Adj_PointToGlobal});
            }
            std::vector<FollowSpec> follows = input.follows;
            if (follows.empty() && placements.count(EntityKind::Cell))
            {
                for (auto kind : {EntityKind::Node, EntityKind::Bnd})
                    if (!placements.count(kind))
                        follows.push_back({kind, EntityKind::Cell, kind == EntityKind::Node ? Adj::Node2Cell : boundaryPlacement});
            }

            std::map<EntityKind, size_t> ready;
            for (const auto &[kind, targets] : placements)
                ready.emplace(kind, 0);
            for (const auto &follow : follows)
            {
                DNDS_check_throw_info(ready.count(follow.leader) && !ready.count(follow.follower) &&
                                          follow.follower2leader.from == follow.follower && follow.follower2leader.to == follow.leader,
                                      "invalid native follow dependency");
                auto found = original.find(follow.follower2leader);
                if (found == original.end())
                    for (size_t slot = 0; slot < Bindings().size(); ++slot)
                        if (Bindings()[slot] == follow.follower2leader)
                        {
                            found = original.find(FacadeKey(slot));
                            break;
                        }
                DNDS_check_throw_info(found != original.end(), "native follow relation is unavailable");
                const size_t depth = ready.at(follow.leader);
                if (levels.size() <= depth)
                    levels.resize(depth + 1);
                levels[depth].push_back({follow.follower, follow.leader, AcquireInput(found->first)});
                ready.emplace(follow.follower, depth + 1);
            }
        }

        void RequestRemote(EntityKind kind, const std::vector<index> &values, const MeshAdjacencyRead &read)
        {
            const auto &old = oldSpaces.at(kind);
            const auto &mapping = remap.try_emplace(kind, EntityRemap{(*old._global)(mpi.rank, 0), values, {}}).first->second;
            if (serialOwned)
                return;
            auto &keys = requested[kind];
            std::vector<index> row;
            for (index i = 0; i < read.NumOwned(); ++i)
            {
                row.resize(read.RowSize(i));
                read.ConvertRowTo(i, Adj_PointToGlobal, row.data());
                for (auto g : row)
                    if (g != UnInitIndex && (g < mapping.first || g - mapping.first >= old.NumOwned()))
                        keys.push_back(g);
            }
        }

        DNDS_LOCAL_OPERATOR void DiscoverLeaders(size_t depth)
        {
            if (depth >= levels.size())
                return;
            for (const auto &follow : levels[depth])
            {
                const auto &values = placements.at(follow.leader);
                auto &ranks = leaderRanks.try_emplace(follow.leader, values.begin(), values.end()).first->second;
                RequestRemote(follow.leader, ranks, follow.relation);
            }
        }

        DNDS_LOCAL_OPERATOR void AssignFollowers(size_t depth)
        {
            if (depth >= levels.size())
                return;
            std::vector<index> globals;
            for (const auto &follow : levels[depth])
            {
                const auto &mapping = remap.at(follow.leader);
                const auto &read = follow.relation;
                auto &assignment = placements[follow.follower];
                assignment.assign(size_t(read.NumOwned()), mpi.rank);
                for (index row = 0; row < read.NumOwned(); ++row)
                {
                    globals.resize(read.RowSize(row));
                    read.ConvertRowTo(row, Adj_PointToGlobal, globals.data());
                    index target = mpi.size;
                    for (auto g : globals)
                        if (g != UnInitIndex)
                            target = std::min(target, mapping(g));
                    if (target < mpi.size)
                        assignment[size_t(row)] = MPI_int(target);
                }
            }
            remap.clear();
            leaderRanks.clear();
        }

        DNDS_LOCAL_OPERATOR void PrepareCounts()
        {
            std::vector<index> cellNew2Old;
            if (cellOld2New)
            {
                cellNew2Old.assign(cellOld2New->size(), -1);
                for (size_t oldRow = 0; oldRow < cellOld2New->size(); ++oldRow)
                {
                    const auto newRow = (*cellOld2New)[oldRow];
                    DNDS_check_throw_info(newRow >= 0 && size_t(newRow) < cellNew2Old.size(),
                                          "owned cell permutation contains an out-of-range row");
                    DNDS_check_throw_info(cellNew2Old[size_t(newRow)] < 0,
                                          "owned cell permutation contains a duplicate row");
                    cellNew2Old[size_t(newRow)] = index(oldRow);
                }
                DNDS_check_throw_info(std::all_of(cellNew2Old.begin(), cellNew2Old.end(), [](index row)
                                                  { return row >= 0; }),
                                      "owned cell permutation is incomplete");
            }
            if (cellOld2New || !input.localPermutations.empty())
                return;
            counts.Prepare(mpi.size);
            for (const auto &[kind, old] : oldSpaces)
            {
                const auto found = placements.find(kind);
                if (found == placements.end())
                    continue;
                DNDS_check_throw_info(index(found->second.size()) == old.NumOwned(), "placement length mismatch");
                for (int target : found->second)
                    counts.Add(int(kind), mpi.rank, target);
            }
            counts.Seal();
        }

        /// Bind an owned-only space from the already agreed destination
        /// offsets. CreateSibling would repeat the same counts collectively.
        DNDS_LOCAL_OPERATOR void BindDestination(EntityKind kind, const std::vector<index> &offsets)
        {
            const auto &anchor = oldSpaces.begin()->second;
            DNDS_check_throw_info(offsets.size() == size_t(mpi.size) + 1 && offsets.front() == 0 &&
                                      offsets.back() == oldSpaces.at(kind).NumGlobal(),
                                  "partition changes global entity count");
            auto global = std::make_shared<GlobalOffsetsMapping>();
            global->ROffsets() = offsets;
            auto &lengths = global->RLengths();
            lengths.resize(size_t(mpi.size));
            for (int r = 0; r < mpi.size; ++r)
                lengths[r] = offsets[r + 1] - offsets[r];
            const auto owned = lengths[mpi.rank];
            auto ghost = std::make_shared<OffsetAscendIndexMapping>(offsets[mpi.rank], owned,
                                                                    OffsetAscendIndexMapping::OwnedOnly{mpi.size});
            EntitySpace next(kind, anchor._mpi, owned, 0, anchor._identity, anchor._stamp,
                             std::move(global), std::move(ghost), anchor._versions);
            next._publishedMaps = true;
            next._communication = anchor._communication;
            spaces.emplace(kind, std::move(next));
        }

        DNDS_LOCAL_OPERATOR void FinishNumbering()
        {
            const bool local = cellOld2New || !input.localPermutations.empty();
            for (const auto &[kind, old] : oldSpaces)
            {
                auto assigned = placements.find(kind);
                PermutationTransfer transfer;
                if (local || assigned == placements.end())
                {
                    std::vector<index> identity(size_t(old.NumOwned()));
                    std::iota(identity.begin(), identity.end(), index(0));
                    const auto selected = input.localPermutations.find(kind);
                    const auto &permutation = cellOld2New                                 ? (kind == EntityKind::Cell ? *cellOld2New : identity)
                                              : selected == input.localPermutations.end() ? identity
                                                                                          : selected->second;
                    transfer = PermutationTransfer::fromLocalPermutation(permutation, old._global, mpi);
                }
                else
                {
                    std::vector<index> totals(size_t(mpi.size)), prefixes(size_t(mpi.size));
                    auto &offsets = result.incoming[kind];
                    offsets.resize(size_t(mpi.size) + 1);
                    for (int r = 0; r < mpi.size; ++r)
                    {
                        const auto i = r * families + int(kind);
                        totals[r] = counts.totals[i];
                        prefixes[r] = counts.inclusive[i];
                        offsets[r + 1] = CheckedSize::Add(offsets[r], counts.incoming[i]);
                    }
                    DNDS_check_throw_info(offsets.back() == totals[mpi.rank], "partition receive count mismatch");
                    transfer = PermutationTransfer::fromPartitionCounts(std::move(assigned->second), totals, prefixes,
                                                                        mpi.rank, counts.LocalOnly(int(kind)));
                }
                BindDestination(kind, transfer.newGlobalOffsets);
                if (local || assigned != placements.end())
                    result.transfers.emplace(kind, transfer);
                allTransfers.emplace(kind, std::move(transfer));
            }
        }

        DNDS_LOCAL_OPERATOR void DiscoverReferences()
        {
            std::set<PayloadKey> scanned;
            for (const auto &[key, values] : original)
            {
                const auto &read = AcquireInput(key);
                DNDS_check_throw_info(read.State() == Adj_PointToGlobal, "owned transition requires global adjacency rows");
                if ((cellOld2New && key.to != EntityKind::Cell) || !scanned.insert(PayloadIdentity(key, values)).second)
                    continue;
                RequestRemote(key.to, allTransfers.at(key.to).newGlobalIndices, read);
            }
        }

        /// One sparse query for the union of all descriptors with a common
        /// leader. Owned keys are always resolved from the original vector.
        DNDS_LOCAL_OPERATOR bool CompactLookups()
        {
            bool any = false;
            for (auto &[kind, keys] : requested)
            {
                std::sort(keys.begin(), keys.end());
                keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
                any |= !keys.empty();
            }
            return any;
        }

        DNDS_LOCAL_OPERATOR void ConsumeLookups(const RArray::ReadLease &reply, size_t &cursor)
        {
            for (auto &[kind, keys] : requested)
            {
                auto &remote = remap.at(kind).remote;
                remote.reserve(keys.size());
                for (auto g : keys)
                    remote.emplace_back(g, reply.View()(cursor++, 0));
            }
            requested.clear();
        }

        // Aliases must agree on all members, including zero-row owners.
        std::vector<int> aliases;
        DNDS_LOCAL_OPERATOR void DescribePayloads(SpanView<int> packet)
        {
            std::map<PayloadKey, int> ordinal;
            int cursor = 0;
            for (const auto &[key, values] : original)
            {
                auto [it, fresh] = ordinal.emplace(PayloadIdentity(key, values), cursor);
                const int candidate = fresh ? -1 : it->second;
                packet[2 * cursor] = candidate;
                packet[2 * cursor + 1] = -candidate;
                ++cursor;
            }
        }
        DNDS_LOCAL_OPERATOR void AcceptPayloads(SpanView<const int> packet)
        {
            aliases.reserve(original.size());
            for (size_t i = 0; i < original.size(); ++i)
                aliases.push_back(packet[2 * i] == -packet[2 * i + 1] ? packet[2 * i] : -1);
        }

        template <class T>
        using Columns = std::vector<Setup::PartitionColumn<T>>;
        using Payloads = std::tuple<Columns<index>, Columns<real>, Columns<ElemInfo>, Columns<NodePeriodicBits>>;
        Payloads payloads;

        /// Staging records no communication callback. Destination slots are
        /// stable map nodes or members of the unpublished candidate.
        template <class T>
        void Stage(EntityKind kind, const Runtime::Array<T> &sourceRows, Runtime::Array<T> &destination)
        {
            const auto &partition = allTransfers.at(kind);
            if (partition.isLocalOnly)
            {
                destination = ReorderOwnedRows(sourceRows, partition.localOld2New, true, false, false,
                                               [](const T &value)
                                               { return value; });
                return;
            }
            std::get<Columns<T>>(payloads).push_back({sourceRows, destination, partition.pushStart, partition.pushIndex, result.incoming.at(kind)});
        }

        DNDS_LOCAL_OPERATOR void PrepareRelations()
        {
            size_t ordinal = 0;
            for (const auto &[key, values] : original)
            {
                auto &destination = movedRelations[key];
                if (aliases.at(ordinal++) >= 0)
                    continue;
                if (cellOld2New && key.from != EntityKind::Cell && key.to != EntityKind::Cell)
                {
                    destination = values.rows.owned;
                    continue;
                }
                const EntityRemap *mapping = cellOld2New && key.to != EntityKind::Cell ? nullptr : &remap.at(key.to);
                const auto &partition = allTransfers.at(key.from);
                // Distributed columns are gathered into sender order once by
                // the batch. Only a local permutation changes row order here.
                auto rows = ReorderOwnedRows(values.rows.owned, partition.localOld2New,
                                             partition.isLocalOnly && (!cellOld2New || key.from == EntityKind::Cell),
                                             bool(mapping), false, [&](index value)
                                             { return value == UnInitIndex ? value : (*mapping)(value); });
                if (partition.isLocalOnly)
                    destination = std::move(rows);
                else
                    Stage(key.from, rows, destination);
            }
        }

        DNDS_LOCAL_OPERATOR void FinishRelations()
        {
            std::vector<RArray> byOrdinal;
            for (auto &[key, rows] : movedRelations)
            {
                const auto alias = aliases.at(byOrdinal.size());
                if (alias >= 0)
                    rows = byOrdinal.at(size_t(alias));
                byOrdinal.push_back(rows);
            }
            std::map<uintptr_t, RArray> sortedPayloads;
            const auto foundCanonical = movedRelations.find(CanonicalCellNeighbors());
            // Hold the original handle while entries are replaced in map order.
            const std::optional<RArray> canonical = foundCanonical == movedRelations.end()
                                                        ? std::nullopt
                                                        : std::optional<RArray>(foundCanonical->second);
            for (auto &[key, moved] : movedRelations)
                if (SortRemappedNeighbors(key, moved, canonical ? OptionalRef(*canonical) : nullptr))
                {
                    const auto storage = reinterpret_cast<uintptr_t>(moved.SharedStorage().get());
                    auto found = sortedPayloads.find(storage);
                    if (found == sortedPayloads.end())
                        found = sortedPayloads.emplace(storage, SortOwnedTargets(moved)).first;
                    moved = found->second;
                }
        }

        DNDS_LOCAL_OPERATOR void PreparePayloads()
        {
            PrepareRelations();
            auto &owned = result.owned;
            owned.communication = source.communication;
            owned.identity = source.identity;
            owned.requirements = source.requirements;
            owned.cellCellsComplete = source.cellCellsComplete;
            owned.audit = source.audit;
            owned.ghostSpec = source.ghostSpec;
            owned.dimension = source.dimension;
            owned.periodic = source.periodic;
            owned.periodicInfo = source.periodicInfo;
            owned.spaces = spaces;
            if (source.provenance)
            {
                owned.provenance = *source.provenance;
                for (auto &[kind, values] : owned.provenance->sourceIds)
                    if (!cellOld2New || kind == EntityKind::Cell)
                        Stage(kind, source.provenance->sourceIds.at(kind), values);
            }
            auto companion = [&](auto &destination, const auto &originalPair, EntityKind kind)
            {
                if (!originalPair)
                    return;
                if (cellOld2New && kind != EntityKind::Cell)
                    destination = *originalPair;
                else
                    Stage(kind, *originalPair, destination.emplace());
            };
            companion(owned.coords, source.coords, EntityKind::Node);
            companion(owned.nodeWallDist, source.nodeWallDist, EntityKind::Node);
            companion(owned.cellInfo, source.cellInfo, EntityKind::Cell);
            companion(owned.bndInfo, source.bndInfo, EntityKind::Bnd);
            companion(owned.faceInfo, source.faceInfo, EntityKind::Face);
            companion(owned.edgeInfo, source.edgeInfo, EntityKind::Edge);
            companion(owned.cellNodesPbi, source.cellNodesPbi, EntityKind::Cell);
            companion(owned.bndNodesPbi, source.bndNodesPbi, EntityKind::Bnd);
            companion(owned.cellFacesPbi, source.cellFacesPbi, EntityKind::Cell);
            companion(owned.faceNodesPbi, source.faceNodesPbi, EntityKind::Face);
            companion(owned.cellEdgesPbi, source.cellEdgesPbi, EntityKind::Cell);
            companion(owned.edgeNodesPbi, source.edgeNodesPbi, EntityKind::Edge);
            for (const auto &[kind, old] : oldSpaces)
            {
                const auto &ids = source.ids.at(kind);
                DNDS_check_throw_info(ids.RowCount() >= old.NumOwned() && !ids.Layout().IsVariable() &&
                                          ids.Layout().Width() == 1,
                                      "missing owned ID prefix");
                const auto layout = Runtime::RowLayout::Dense(size_t(old.NumOwned()), 1, ids.Layout().Stride());
                auto prefix = RArray::FromStorage(layout, ids.Storage().Subspan(
                                                              0, CheckedSize::Multiply(layout.Elements(), sizeof(index))));
                if (cellOld2New && kind != EntityKind::Cell)
                    owned.ids.emplace(kind, std::move(prefix));
                else
                    Stage(kind, prefix, owned.ids[kind]);
            }
            owned.retainedRead = source.retainedRead;
            owned.retainedProvenance = source.retainedProvenance;
        }

        DNDS_LOCAL_OPERATOR void PublishPayloads()
        {
            FinishRelations();
            auto &owned = result.owned;
            for (size_t i = 0; i < source.relations.size(); ++i)
                if (source.relations[i])
                    owned.relations[i] = movedRelations.at(FacadeKey(i));
            for (const auto &[key, unused] : source.namedRelations)
                owned.namedRelations.emplace(key, movedRelations.at(key));
            payloads = {};
        }

        struct Batch
        {
            const MPIInfo &control;
            std::shared_ptr<Runtime::CommunicationContext> context;
            size_t slots;
            std::vector<std::reference_wrapper<OwnedMove>> members;
            const std::shared_ptr<Runtime::CommunicationContext> &Context()
            {
                if (!context)
                    context = Runtime::CommunicationContext::Duplicate(control.comm);
                return context;
            }
        };

        struct Lookup
        {
            Batch &batch;
            std::optional<Setup::EntityHaloBatch::LookupOperation> pending;

            static Lookup Submit(Batch &batch)
            {
                Lookup request{batch, {}};
                std::vector<Setup::EntityHaloBatch::IndexLookup> sets;
                int any = 0;
                MPI::LocalStage(batch.control, [&]
                                {
                    sets.resize(families * batch.slots);
                    for (OwnedMove &mesh : batch.members)
                    {
                        any |= mesh.CompactLookups();
                        for (const auto &[kind, keys] : mesh.requested)
                            sets[mesh.slot * families + size_t(kind)] = {
                                std::cref(mesh.oldSpaces.at(kind)), mesh.mpi.comm, std::cref(mesh.remap.at(kind).newGlobals), std::cref(keys)};
                    } });
                if (MPI::AllreduceValue<MPI::Reduction::Max>(any, batch.control.comm))
                    request.pending.emplace(Setup::EntityHaloBatch::BeginLookup(batch.Context(), sets));
                return request;
            }

            void Wait()
            {
                if (!pending)
                {
                    for (OwnedMove &mesh : batch.members)
                        mesh.requested.clear();
                    return;
                }
                auto values = pending->Wait();
                MPI::LocalStage(batch.control, [&]
                                {
                    const auto reply = values.Read();
                    size_t cursor = 0;
                    for (OwnedMove &mesh : batch.members)
                        mesh.ConsumeLookups(reply, cursor);
                    DNDS_check_throw_info(cursor == size_t(values.RowCount()), "transition lookup reply count differs"); });
            }
        };

        struct Numbering
        {
            static Counts::Round Submit(const Batch &batch)
            {
                Counts::Round pending(batch.control, batch.members.size());
                for (OwnedMove &mesh : batch.members)
                    pending.Post(mesh.mpi.comm, mesh.counts);
                return pending;
            }
        };

        using PayloadRound = Setup::PayloadRound<index, real, ElemInfo, NodePeriodicBits>;
        using Leaders = Setup::MeshPhase<&OwnedMove::DiscoverLeaders, Lookup, &OwnedMove::AssignFollowers>;
        using NumberingPhase = Setup::MeshPhase<&OwnedMove::PrepareCounts, Numbering, &OwnedMove::FinishNumbering>;
        using References = Setup::MeshPhase<&OwnedMove::DiscoverReferences, Lookup>;
        using ColumnsPhase = Setup::MeshPhase<&OwnedMove::PreparePayloads, PayloadRound, &OwnedMove::PublishPayloads>;
    };

    void NativeMeshTransition::RunOwned(const MPIInfo &control, std::shared_ptr<Runtime::CommunicationContext> context,
                                        std::vector<std::unique_ptr<OwnedMove>> &moves)
    {
        OwnedMove::Batch batch{control, std::move(context), moves.size(), {}};
        std::vector<size_t> local;
        std::vector<MPI::GroupDescription> descriptions;
        MPI::LocalStage(control, [&]
                        {
            descriptions.resize(moves.size());
            for(size_t k=0;k<moves.size();++k)
                if(moves[k])
                {
                    local.push_back(k);
                    auto &m=*moves[k];
                    m.Describe();
                    m.slot = k;
                    m.controlRanks = MPI::ControlRanks(m.mpi.comm,m.mpi.size,control.comm);
                    batch.members.emplace_back(m);
                    m.schedule += !m.source.communication || m.source.communication->ChecksCollectivePreflight() ? "/checked" : "/local";
                    descriptions[k]={m.mpi.size,m.mpi.rank==0,std::move(m.schedule)};
                } });
        MPI::AgreeGroupDescriptions(control, descriptions);
        MeshTransitionDetail::CompleteNodeSupports(batch, moves.size());
        std::array<int, 2> limits{};
        MPI::LocalStage(control, [&]
                        {
            for(auto k:local)
            {
                auto &m=*moves[k];
                m.PrepareFollows();
                limits[0]=std::max(limits[0],int(m.levels.size()));
                DNDS_check_throw_info(m.original.size()<=size_t((INT_MAX-1)/2),"too many transition relations");
                limits[1]=std::max(limits[1],int(2*m.original.size()+1));
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(limits, control.comm);
        if (!limits[1])
            return;
        const size_t stride = limits[1];
        DNDS_check_throw_info(moves.size() <= size_t(INT_MAX) / stride, "transition metadata exceeds count range");
        std::vector<int> metadata;
        MPI::LocalStage(control, [&]
                        {
            metadata.assign(stride*moves.size(),INT_MIN);
            for(auto k:local) moves[k]->DescribePayloads({metadata.data()+stride*k, index(stride)}); });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{metadata.data(), metadata.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for(auto k:local) moves[k]->AcceptPayloads({metadata.data()+stride*k, index(stride)}); });
        // Dependency depth and membership are dynamic. Protocols and
        // local call targets remain visible at compile time.
        for (int depth = 0; depth < limits[0]; ++depth)
            Setup::RunMeshPhases<OwnedMove::Leaders>(batch, size_t(depth));
        Setup::RunMeshPhases<OwnedMove::NumberingPhase, OwnedMove::References, OwnedMove::ColumnsPhase>(batch);
    }

    std::vector<std::optional<NativeOwnedMeshTransitionResult>> NativeMeshTransition::MoveCaptured(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<CapturedInput>> &inputs)
    {
        std::vector<std::unique_ptr<OwnedMove>> moves;
        std::vector<std::optional<NativeOwnedMeshTransitionResult>> results;
        MPI::LocalStage(control, [&]
                        {
            if(context) EntitySpace::CheckCommunicator(context->Communicator(),control.comm);
            moves.resize(inputs.size());
            results.resize(inputs.size());
            for(size_t k=0;k<inputs.size();++k)
                if(inputs[k])
                {
                    const auto &input=*inputs[k];
                    moves[k]=std::make_unique<OwnedMove>(input.source,input.mpi,input.input,nullptr,false);
                } });
        RunOwned(control, context, moves);
        for (size_t k = 0; k < moves.size(); ++k)
            if (moves[k])
                results[k].emplace(std::move(moves[k]->result));
        return results;
    }

    std::vector<std::optional<NativeOwnedMeshTransitionResult>> NativeMeshTransition::ReorderOwnedCellsBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<OrderInput>> &inputs)
    {
        Setup::MeshGroup<Ordering> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        std::array<int, 3> needs{};
        std::vector<std::optional<CellClosureInput>> sources;
        MPI::LocalStage(control, [&]
                        {
            sources.resize(inputs.size());
            for(Ordering &m : batch.members)
            {
                if(m.NeedsClosure())
                {
                    sources[m.slot].emplace(CellClosureInput{m.source,m.mpi});
                    needs[0]=1;
                }
                needs[m.primary?1:2]=1;
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needs, control.comm);
        std::vector<std::unique_ptr<OwnedMove>> retained;
        const ReorderInput placement;
        {
            auto closures = needs[0] ? BuildNativeCellClosures(control, batch.Context(), sources) : std::vector<std::optional<NativeCellClosure>>{};
            MPI::LocalStage(control, [&]
                            {
                retained.resize(inputs.size());
                const std::optional<NativeCellClosure> none;
                for(Ordering &m : batch.members)
                {
                    m.Compute(needs[0]?closures[m.slot]:none);
                    if(!m.primary)
                        retained[m.slot]=std::make_unique<OwnedMove>(m.source,m.mpi,placement,std::cref(m.order.cellOld2New),false);
                } });
        }
        if (needs[1])
            Setup::RunMeshPulls<&Ordering::Request>(batch);
        if (needs[2])
            RunOwned(control, batch.Context(), retained);
        std::vector<std::optional<NativeOwnedMeshTransitionResult>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Ordering &m : batch.members)
            {
                auto &result=results[m.slot].emplace(m.primary?m.Finish():std::move(retained[m.slot]->result));
                result.owned.namedRelations.erase(NativeSetupFacialCellNeighborsKey());
                result.owned.localPartRanges=std::move(m.order.workers);
            } });
        return results;
    }

    NativeOwnedMeshTransitionResult NativeMeshTransition::BuildOwnedImpl(const NativeOwnedMeshData &source, const MPIInfo &mpi,
                                                                         const ReorderInput &input,
                                                                         OptionalRef<const std::vector<index>> cellOld2New,
                                                                         bool validateOwnedProvenance)
    {
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, !source.communication || source.communication->ChecksCollectivePreflight());

        std::vector<std::unique_ptr<OwnedMove>> moves;
        source.LocalStage(mpi, [&]
                          { moves.emplace_back(std::make_unique<OwnedMove>(source, mpi, input, cellOld2New, validateOwnedProvenance)); });
        RunOwned(mpi, source.communication, moves);
        return std::move(moves.front()->result);
    }
}
