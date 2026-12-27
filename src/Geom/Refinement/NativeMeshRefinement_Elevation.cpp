#include "Geom/Refinement/OwnedRefinement.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Connectivity/NativeMeshClosure.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"

namespace DNDS::Geom
{
    namespace
    {
        using Array = Runtime::Array<index>;
        template <class T>
        Runtime::Array<T> ElevationRows(const std::vector<std::vector<T>> &rows)
        {
            Runtime::RowBuilder builder(rows.size(), sizeof(T));
            for (size_t row = 0; row < rows.size(); ++row)
            {
                builder.ResizeRow(row, rows[row].size());
                std::copy(rows[row].begin(), rows[row].end(), builder.Row<T>(row).data);
            }
            return Runtime::Array<T>::FromSharedStorage(builder.Commit());
        }

        struct Sizes : Setup::MeshMember
        {
            const RefinedSpaces::Counts &input;
            explicit Sizes(const RefinedSpaces::Counts &input) : MeshMember(input.mpi), input(input) {}
            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                DNDS_check_throw_info(input.nodes >= 0 && input.cells >= 0 && input.boundaries >= 0,
                                      "invalid refined mesh extents");
                return "refinement";
            }
        };
    }

    std::vector<std::optional<RefinedSpaces>> RefinedSpaces::Build(
        const MPIInfo &control, const std::vector<std::optional<Counts>> &inputs)
    {
        Setup::MeshGroup<Sizes> batch(control, {}, inputs);
        const Setup::MeshCounts<3> counts(batch, [](const Sizes &lane)
                                          { return std::array<index, 3>{lane.input.nodes, lane.input.cells, lane.input.boundaries}; });
        std::vector<std::optional<RefinedSpaces>> spaces;
        MPI::LocalStage(control, [&]
                        {
            spaces.resize(inputs.size());
            for (const Sizes &lane : batch.members)
            {
                const auto &mpi = lane.mpi;
                const auto identity = std::make_shared<const uint8_t>(0);
                Runtime::VersionTracker versions;
                auto family = [&](EntityKind kind, size_t column)
                {
                    auto global = std::make_shared<GlobalOffsetsMapping>();
                    auto &offsets = global->ROffsets();
                    auto &lengths = global->RLengths();
                    offsets.resize(size_t(mpi.size) + 1);
                    lengths.resize(mpi.size);
                    for (int r = 0; r < mpi.size; ++r)
                    {
                        lengths[r] = counts.Peer(lane, r)[column];
                        offsets[r + 1] = CheckedSize::Add(offsets[r], lengths[r]);
                    }
                    const auto owned = lengths[mpi.rank];
                    auto ghost = std::make_shared<OffsetAscendIndexMapping>(offsets[mpi.rank], owned, OffsetAscendIndexMapping::OwnedOnly{mpi.size});
                    EntitySpace space(kind, mpi, owned, 0, identity, versions.Stamp(), std::move(global), std::move(ghost), versions);
                    space._publishedMaps = true;
                    return space;
                };
                spaces[lane.slot].emplace(RefinedSpaces{family(EntityKind::Node, 0), family(EntityKind::Cell, 1), family(EntityKind::Bnd, 2)});
            } });
        return spaces;
    }

    namespace
    {
        /// Temporary span queries and boundary-parent rows are private to
        /// this construction. Their read views stay pinned until Finish.
        struct Elevation : Setup::MeshPulls
        {
            NativeOwnedMeshData owned;
            NativeMeshBuildOptions options;
            const bool preserveCellIds;
            bool checked = true;
            std::optional<NativeCellClosure> closure;
            std::optional<MeshAdjacencyRead> coneRead;
            std::optional<Runtime::ArrayPair<ElemInfo>::ReadLease> metadata;
            std::optional<RelationPeriodicBits> periodic;
            SubEntityQueryPbi query;
            OwnershipResolverMulti owner;
            std::optional<NativeInterpolation> generated;
            Array candidateNodes, candidateSpans, candidateTypes;
            std::optional<Array> candidateFrames;

            explicit Elevation(const OwnedRefinementInput &input)
                : MeshPulls(input.mpi), owned(input.source), options(input.options), preserveCellIds(input.preserveCellIds)
            {
                if (!options.audit)
                    options.audit = owned.audit;
                if (!options.communication)
                    options.communication = owned.communication;
                if (options.communication)
                {
                    checked = options.communication->ChecksCollectivePreflight();
                    owned.communication = options.communication;
                    for (auto &[kind, space] : owned.spaces)
                        space = space.WithCommunication(options.communication);
                }
            }

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                DNDS_check_throw_info(owned.cellInfo && owned.bndInfo && owned.coords &&
                                          owned.relations[size_t(MeshRelation::BoundaryCells)] &&
                                          owned.relations[size_t(MeshRelation::BoundaryNodes)] &&
                                          (!owned.periodic || (owned.cellNodesPbi && owned.bndNodesPbi)),
                                      "native elevation requires complete owned cell/boundary metadata, coordinates, and relations");
                for (const auto types : {std::cref(*owned.cellInfo), std::cref(*owned.bndInfo)})
                {
                    auto read = types.get().Read();
                    for (size_t row = 0; row < types.get().RowCount(); ++row)
                    {
                        const auto element = Elem::Element{read.View()(row, 0).getElemType()};
                        DNDS_check_throw_info(element.GetOrder() == 1 && element.GetNumElev_O1O2() > 0 &&
                                                  element.ObtainElevatedElem().GetOrder() == 2,
                                              "native elevation requires supported first-order cells and boundaries");
                    }
                }
                return owned.identity.meshNamespace + "/" + std::to_string(owned.dimension) + "/" +
                       std::to_string(preserveCellIds) + "/" + std::to_string(checked);
            }

            DNDS_LOCAL_OPERATOR AdjacencyRegistry::InterpolationInput Discover(NativeCellClosure input)
            {
                closure.emplace(std::move(input));
                coneRead.emplace(closure->cellNodes.Read());
                metadata.emplace(closure->cellInfo.ReadCombined());
                const auto cellInfoView = metadata->View();
                if (closure->cellNodesPbi)
                    periodic.emplace(*coneRead, closure->cellNodesPbi->owned, closure->cellNodesPbi->ghost);
                query.numSubEntities = [cellInfoView](index cell)
                { return Elem::Element{cellInfoView(size_t(cell), 0).getElemType()}.GetNumElev_O1O2(); };
                query.describe = [cellInfoView](index cell, int slot)
                {
                    const auto span = Elem::Element{cellInfoView(size_t(cell), 0).getElemType()}.ObtainElevNodeSpan(t_index(slot));
                    return SubEntityDesc{span.GetNumVertices(), span.GetNumNodes(), t_index(span.type)};
                };
                query.extractNodes = [cellInfoView](index cell, int slot, const std::function<index(int)> &read, DNDS_RAW_POINTER(abi, "subentity callback output span") index *output)
                {
                    auto element = Elem::Element{cellInfoView(size_t(cell), 0).getElemType()};
                    std::vector<index> nodes(size_t(element.GetNumNodes()));
                    for (size_t i = 0; i < nodes.size(); ++i)
                        nodes[i] = read(int(i));
                    const auto span = element.ObtainElevNodeSpan(t_index(slot));
                    std::vector<index> values(size_t(span.GetNumNodes()));
                    element.ExtractElevNodeSpanNodes(t_index(slot), nodes, values);
                    std::copy(values.begin(), values.end(), output);
                };
                query.extractPbi = [cellInfoView](index cell, int slot, const std::function<NodePeriodicBits(int)> &read, DNDS_RAW_POINTER(abi, "periodic label callback output span") NodePeriodicBits *output)
                {
                    auto element = Elem::Element{cellInfoView(size_t(cell), 0).getElemType()};
                    const auto span = element.ObtainElevNodeSpan(t_index(slot));
                    std::vector<NodePeriodicBits> nodes(size_t(element.GetNumNodes())), values(size_t(span.GetNumNodes()));
                    for (size_t i = 0; i < nodes.size(); ++i)
                        nodes[i] = read(int(i));
                    element.ExtractElevNodeSpanNodes(t_index(slot), nodes, values);
                    std::copy(values.begin(), values.end(), output);
                };
                // Temporary construction spans reuse subentity deduplication. This
                // scratch Edge space includes edge/face/cell spans and is never exposed
                // as the new mesh's edge family; every span becomes one new node.
                owner = [rank = mpi.rank](const std::vector<index> &, const std::vector<MPI_int> &ranks, index)
                { return OwnershipDecision{*std::min_element(ranks.begin(), ranks.end()) == rank, {}}; };
                return {*coneRead, EntityKind::Edge, query, owner, periodic ? &*periodic : nullptr};
            }

            DNDS_LOCAL_OPERATOR RefinedSpaces::Counts Count(NativeInterpolation spans)
            {
                generated.emplace(std::move(spans));
                return {mpi, CheckedSize::Add(owned.spaces.at(EntityKind::Node).NumOwned(), generated->entities.NumOwned()),
                        owned.spaces.at(EntityKind::Cell).NumOwned(), owned.spaces.at(EntityKind::Bnd).NumOwned()};
            }

            /// Pull the parent cell once per boundary row in original order.
            /// One route covers the old cone, added spans, type and images.
            DNDS_LOCAL_OPERATOR void RequestParents()
            {
                const auto &cells = owned.spaces.at(EntityKind::Cell);
                const auto parents = owned.relations[size_t(MeshRelation::BoundaryCells)]->Read();
                std::vector<index> globals(size_t(owned.spaces.at(EntityKind::Bnd).NumOwned()));
                OMP::ForSetupRows(0, index(globals.size()), [&](index boundary)
                                  {
                    DNDS_check_throw_info(parents.View().RowSize(size_t(boundary)) == 2,
                                          "native elevation requires two boundary physical slots");
                    globals[size_t(boundary)] = parents.View()(size_t(boundary), 0); });
                Array types(Runtime::RowLayout::Dense(size_t(cells.NumOwned()), 1));
                {
                    auto write = types.Write();
                    const auto info = metadata->View();
                    OMP::ForSetupRows(0, cells.NumOwned(), [&](index row)
                                      { write.View()(size_t(row), 0) = info(size_t(row), 0).type; });
                }
                std::vector<Field> fields{{closure->cellNodes.Owned(), candidateNodes},
                                          {generated->parent2entity.Owned(), candidateSpans},
                                          {types, candidateTypes}};
                if (periodic)
                {
                    auto read = owned.cellNodesPbi->Read();
                    std::vector<std::vector<index>> rows(owned.cellNodesPbi->RowCount());
                    for (size_t row = 0; row < rows.size(); ++row)
                        for (auto bits : read.BorrowRow(row))
                            rows[row].push_back(uint8_t(bits));
                    fields.push_back({ElevationRows(rows), candidateFrames.emplace()});
                }
                Pull(Setup::PullSource(cells), globals, std::move(fields));
            }

            DNDS_LOCAL_OPERATOR PrimaryMeshInput Finish(const RefinedSpaces &spaces, NativeMeshProvenance &provenance)
            {
                const auto &[nodes, cells, boundaries] = spaces;
                const auto &oldNodes = owned.spaces.at(EntityKind::Node);
                const auto &cone = *coneRead;
                const auto &spans = *generated;
                const auto cellInfoView = metadata->View();
                const auto &expandedNodes = closure->cellNodes.Target();
                const auto oldNumbering = oldNodes.ReadNumbering();
                const auto spanNumbering = spans.entities.ReadNumbering();
                const auto expanded = expandedNodes.ReadNumbering();
                auto oldNode = [&](index global)
                {
                    auto [peer, local] = oldNumbering.OwnerRow(global);
                    return spaces.Vertex(peer, local);
                };
                auto newNode = [&](index span)
                {
                    auto [peer, local] = spanNumbering.OwnerRow(span);
                    return spaces.Span(oldNodes, peer, local);
                };
                const auto nOld = oldNodes.NumOwned(), nNew = nodes.NumOwned();
                auto coordRead = closure->coordinates->ReadCombined();
                auto idRead = closure->nodeIds->ReadCombined();
                Runtime::Array<real> newCoordinates(Runtime::RowLayout::Dense(size_t(nNew), 3));
                std::vector<std::vector<index>> nodeParents(size_t(nNew), std::vector<index>{});
                {
                    auto output = newCoordinates.Write();
                    OMP::ForSetupRows(0, nOld, [&](index node)
                                      {
                        for (size_t component = 0; component < 3; ++component) output.View()(size_t(node), component) = coordRead.View()(size_t(node), component);
                        nodeParents[size_t(node)] = {idRead.View()(size_t(node), 0)}; });
                    auto spanNodes = spans.entity2node.Read();
                    std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> spanBits;
                    if (spans.entity2nodePbi)
                        spanBits.emplace(spans.entity2nodePbi->Read());
                    OMP::ForSetupRows(0, spans.entities.NumOwned(), [&](index span)
                                      {
                        const auto globals = spanNodes.GlobalRow(span);
                        tPoint coordinate = tPoint::Zero();
                        uint8_t common = 7;
                        for (size_t slot = 0; slot < globals.size(); ++slot)
                        {
                            const auto global = globals[slot];
                            const auto local = expanded.GlobalToLocal(global);
                            DNDS_check_throw_info(local, "native elevation span node closure missing");
                            tPoint point;
                            for (size_t component = 0; component < 3; ++component) point[component] = coordRead.View()(size_t(*local), component);
                            const auto bits = spanBits ? spanBits->View()(size_t(span), slot) : NodePeriodicBits{0};
                            common &= uint8_t(bits);
                            coordinate += owned.periodic ? owned.periodicInfo.GetCoordByBits(point, bits) : point;
                            nodeParents[size_t(nOld + span)].push_back(idRead.View()(size_t(*local), 0));
                        }
                        coordinate /= real(globals.size());
                        if (owned.periodic) coordinate = owned.periodicInfo.GetCoordBackByBits(coordinate, NodePeriodicBits{common});
                        DNDS_check_throw_info(coordinate.allFinite(), "native elevated coordinate is not finite");
                        for (size_t component = 0; component < 3; ++component) output.View()(size_t(nOld + span), component) = coordinate[component]; });
                }
                std::vector<std::vector<index>> cellNodes(size_t(cells.NumOwned())), boundaryNodes(size_t(boundaries.NumOwned()));
                std::vector<std::vector<NodePeriodicBits>> cellBits(cellNodes.size()), boundaryBits(boundaryNodes.size());
                Runtime::Array<ElemInfo> newCellInfo(Runtime::RowLayout::Dense(size_t(cells.NumOwned()), 1));
                Runtime::Array<ElemInfo> newBoundaryInfo(Runtime::RowLayout::Dense(size_t(boundaries.NumOwned()), 1));
                {
                    auto additions = spans.parent2entity.Read();
                    auto output = newCellInfo.Write();
                    OMP::ForSetupRows(0, cells.NumOwned(), [&](index cell)
                                      {
                        auto &row = cellNodes[size_t(cell)];
                        for (auto global : cone.GlobalRow(cell)) row.push_back(oldNode(global));
                        for (auto global : additions.GlobalRow(cell)) row.push_back(newNode(global));
                        if (periodic)
                        {
                            auto &bits = cellBits[size_t(cell)];
                            for (size_t slot = 0; slot < cone.RowSize(cell); ++slot) bits.push_back((*periodic)(cell, slot));
                            auto element = Elem::Element{cellInfoView(size_t(cell), 0).getElemType()};
                            for (t_index span = 0; span < element.GetNumElev_O1O2(); ++span)
                            {
                                const auto sub = element.ObtainElevNodeSpan(span);
                                std::vector<NodePeriodicBits> labels(size_t(sub.GetNumNodes()));
                                element.ExtractElevNodeSpanNodes(span, bits, labels);
                                uint8_t common = 7;
                                for (auto value : labels) common &= uint8_t(value);
                                bits.push_back(NodePeriodicBits{common});
                            }
                        }
                        auto info = cellInfoView(size_t(cell), 0);
                        const auto element = Elem::Element{info.getElemType()};
                                info.setElemType(element.ObtainElevatedElem().type);
                        DNDS_check_throw_info(row.size() == size_t(element.ObtainElevatedElem().GetNumNodes()), "native elevated cell slot count mismatch");
                        output.View()(size_t(cell), 0) = info; });
                }
                {
                    auto cones = owned.relations[size_t(MeshRelation::BoundaryNodes)]->Read();
                    auto boundaryInfo = owned.bndInfo->Read();
                    auto parentNodes = candidateNodes.Read(), parentSpans = candidateSpans.Read(), parentTypes = candidateTypes.Read();
                    std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> boundaryImages;
                    std::optional<Array::ReadLease> parentImages;
                    if (periodic)
                    {
                        boundaryImages.emplace(owned.bndNodesPbi->Read());
                        parentImages.emplace(candidateFrames->Read());
                    }
                    auto output = newBoundaryInfo.Write();
                    OMP::ForSetupRows(0, boundaries.NumOwned(), [&](index boundary)
                                      {
                        const auto row = size_t(boundary);
                        auto info = boundaryInfo.View()(row, 0);
                        auto element = Elem::Element{info.getElemType()};
                        const auto original = cones.BorrowRow(row);
                        std::vector<index> globals(original.begin(), original.end());
                        for (auto global : globals) boundaryNodes[row].push_back(oldNode(global));
                        std::vector<index> originalBits(globals.size(), 0);
                        if (periodic)
                            for (size_t slot = 0; slot < globals.size(); ++slot)
                            {
                                const auto value = boundaryImages->View()(row, slot);
                                originalBits[slot] = uint8_t(value);
                                boundaryBits[row].push_back(value);
                            }
                        const auto parent = parentNodes.BorrowRow(row);
                        std::vector<index> parentGlobals(parent.begin(), parent.end());
                        std::vector<index> parentBits(parentGlobals.size(), 0);
                        if (periodic) for (size_t slot = 0; slot < parentBits.size(); ++slot) parentBits[slot] = parentImages->View()(row, slot);
                        auto parentElement = Elem::Element{static_cast<Elem::ElemType>(parentTypes.View()(row, 0))};
                        for (t_index slot = 0; slot < element.GetNumElev_O1O2(); ++slot)
                        {
                            const auto span = element.ObtainElevNodeSpan(slot);
                            std::vector<index> expected(size_t(span.GetNumNodes()));
                            element.ExtractElevNodeSpanNodes(slot, globals, expected);
                            std::vector<index> expectedBits(expected.size());
                            element.ExtractElevNodeSpanNodes(slot, originalBits, expectedBits);
                            NativePeriodicNodes expectedPattern;
                            uint8_t common = 7;
                            for (size_t node = 0; node < expected.size(); ++node)
                            {
                                expectedPattern.emplace_back(expected[node], uint8_t(expectedBits[node]));
                                common &= uint8_t(expectedBits[node]);
                            }
                            std::sort(expectedPattern.begin(), expectedPattern.end());
                            index found = UnInitIndex;
                            for (t_index parentSlot = 0; parentSlot < parentElement.GetNumElev_O1O2(); ++parentSlot)
                            {
                                const auto candidate = parentElement.ObtainElevNodeSpan(parentSlot);
                                if (candidate.type != span.type) continue;
                                std::vector<index> actual(size_t(candidate.GetNumNodes()));
                                parentElement.ExtractElevNodeSpanNodes(parentSlot, parentGlobals, actual);
                                std::vector<index> actualBits(actual.size());
                                parentElement.ExtractElevNodeSpanNodes(parentSlot, parentBits, actualBits);
                                NativePeriodicNodes actualPattern;
                                for (size_t node = 0; node < actual.size(); ++node) actualPattern.emplace_back(actual[node], uint8_t(actualBits[node]));
                                std::sort(actualPattern.begin(), actualPattern.end());
                                if (actualPattern == expectedPattern)
                                {
                                    DNDS_check_throw_info(found == UnInitIndex, "native boundary elevation span is ambiguous");
                                    found = parentSpans.View()(row, size_t(parentSlot));
                                }
                            }
                            DNDS_check_throw_info(found != UnInitIndex, "native boundary elevation span is absent from its parent");
                            boundaryNodes[row].push_back(newNode(found));
                            if (periodic) boundaryBits[row].push_back(NodePeriodicBits{common});
                        }
                        info.setElemType(element.ObtainElevatedElem().type);
                        output.View()(row, 0) = info; });
                }
                provenance.sourceNamespace = owned.identity.meshNamespace;
                provenance.sourceIds.emplace(EntityKind::Node, ElevationRows(nodeParents));
                provenance.sourceIds.emplace(EntityKind::Cell, owned.ids.at(EntityKind::Cell));
                provenance.sourceIds.emplace(EntityKind::Bnd, owned.ids.at(EntityKind::Bnd));
                provenance.sourceKinds = {{EntityKind::Node, EntityKind::Node}, {EntityKind::Cell, EntityKind::Cell}, {EntityKind::Bnd, EntityKind::Bnd}};
                NativeMeshInput input{mpi, owned.dimension, cells, nodes, boundaries, ElevationRows(cellNodes), ElevationRows(boundaryNodes),
                                      std::move(newCoordinates), std::move(newCellInfo), std::move(newBoundaryInfo)};
                if (preserveCellIds)
                {
                    input.ids.emplace(EntityKind::Cell, owned.ids.at(EntityKind::Cell));
                    input.ids.emplace(EntityKind::Bnd, owned.ids.at(EntityKind::Bnd));
                    // Legacy setup retains original-node labels despite inserting
                    // new owned rows into each rank's current global numbering.
                    // New span labels follow the separate rank-prefix span range,
                    // above the retained allocation high-water (not current rows).
                    const auto first = owned.identity.nextIds.at(EntityKind::Node);
                    DNDS_check_throw_info(first >= 0 && spans.entities.NumGlobal() <= std::numeric_limits<index>::max() - first,
                                          "elevated original-node ID range overflows");
                    Runtime::Array<index> ids(Runtime::RowLayout::Dense(size_t(nNew), 1));
                    auto original = owned.ids.at(EntityKind::Node).Read();
                    {
                        auto write = ids.Write();
                        for (index row = 0; row < nOld; ++row)
                            write.View()(size_t(row), 0) = original.View()(size_t(row), 0);
                        for (index row = 0; row < spans.entities.NumOwned(); ++row)
                            write.View()(size_t(nOld + row), 0) = first + spans.entities.LocalToGlobal(row);
                    }
                    input.ids.emplace(EntityKind::Node, std::move(ids));
                    for (const auto kind : {EntityKind::Node, EntityKind::Cell, EntityKind::Bnd})
                        input.identity.nextIds[kind] = kind == EntityKind::Node ? first + spans.entities.NumGlobal() : owned.identity.nextIds.at(kind);
                }
                input.provenance = provenance;
                if (owned.periodic)
                {
                    input.periodic = true;
                    input.periodicInfo = owned.periodicInfo;
                    input.cellNodesPbi = ElevationRows(cellBits);
                    input.boundaryNodesPbi = ElevationRows(boundaryBits);
                }
                return {std::move(input), options};
            }
        };
    }

    RefinementResults ElevateOwnedBatch(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                        const RefinementInputs &inputs)
    {
        RefinementResults result;
        std::vector<std::optional<PrimaryMeshInput>> primary;
        {
            Setup::MeshGroup<Elevation> batch(control, context, inputs);
            std::vector<std::optional<CellClosureInput>> sources;
            MPI::LocalStage(control, [&]
                            {
                sources.resize(inputs.size());
                for (Elevation &mesh : batch.members)
                    sources[mesh.slot].emplace(CellClosureInput{mesh.owned, mesh.mpi, true}); });
            auto closures = BuildNativeCellClosures(control, batch.Context(), sources);
            std::vector<std::optional<AdjacencyRegistry::InterpolationInput>> requests;
            MPI::LocalStage(control, [&]
                            {
                requests.resize(inputs.size());
                for (Elevation &mesh : batch.members)
                    requests[mesh.slot].emplace(mesh.Discover(std::move(closures[mesh.slot].value()))); });
            auto spans = AdjacencyRegistry::InterpolateBatch(control, batch.context, requests);
            std::vector<std::optional<RefinedSpaces::Counts>> counts;
            MPI::LocalStage(control, [&]
                            {
                counts.resize(inputs.size());
                for (Elevation &mesh : batch.members)
                    counts[mesh.slot].emplace(mesh.Count(std::move(spans[mesh.slot].value()))); });
            auto spaces = RefinedSpaces::Build(control, counts);
            Setup::RunMeshPulls<&Elevation::RequestParents>(batch);
            MPI::LocalStage(control, [&]
                            {
                primary.resize(inputs.size());
                result.resize(inputs.size());
                for (Elevation &mesh : batch.members)
                {
                    const auto k = mesh.slot;
                    primary[k].emplace(mesh.Finish(spaces[k].value(), result[k].emplace().provenance));
                } });
        }
        auto output = BuildPrimaryMeshes(control, context, std::move(primary));
        for (size_t k = 0; k < output.size(); ++k)
            if (result[k])
                result[k]->owned = std::move(output[k].value());
        return result;
    }

    NativeOwnedMeshDerivedResult NativeMeshRefinement::ElevateOwned(const NativeOwnedMeshData &source, const MPIInfo &mpi,
                                                                    NativeMeshBuildOptions options, bool preserveCellIds)
    {
        const auto context = options.communication ? options.communication : source.communication;
        RefinementInputs inputs;
        MPI::LocalStage(mpi, [&]
                        { inputs.emplace_back(OwnedRefinementInput{source, mpi, std::move(options), preserveCellIds}); });
        auto result = ElevateOwnedBatch(mpi, context, inputs);
        return std::move(result.front().value());
    }

    NativeMeshDerivedResult NativeMeshRefinement::Elevate(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                          NativeMeshBuildOptions options, bool preserveCellIds)
    {
        auto result = ElevateOwned(NativeMeshAssembler::CaptureOwned(source, mpi), mpi, options, preserveCellIds);
        GhostSpec recipe;
        result.owned.LocalStage(mpi, [&]
                                { recipe = DefaultNativeMeshGhostSpec(result.owned, options.cellLayers, options.completeNodeStar); });
        return {NativeMeshAssembler::Build(mpi, std::move(result.owned), recipe), std::move(result.provenance)};
    }

}
