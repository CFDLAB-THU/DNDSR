#include "Geom/Setup/OwnedSpaces.hpp"
#include "Geom/Refinement/OwnedRefinement.hpp"
#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/CheckedSize.hpp"

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        Runtime::Array<T> ChildRows(const std::vector<std::vector<T>> &rows)
        {
            // Exclusive CSR shape mutation/commit remains a controller phase;
            // the parent-child numerical fill above has already joined.
            Runtime::RowBuilder builder(rows.size(), sizeof(T));
            for (size_t row = 0; row < rows.size(); ++row)
            {
                builder.ResizeRow(row, rows[row].size());
                auto output = builder.Row<T>(row);
                for (size_t slot = 0; slot < rows[row].size(); ++slot)
                    output[slot] = rows[row][slot];
            }
            return Runtime::Array<T>::FromSharedStorage(builder.Commit());
        }
        template <class T>
        Runtime::Array<T> Column(const std::vector<T> &values)
        {
            Runtime::Array<T> result(Runtime::RowLayout::Dense(values.size(), 1));
            auto write = result.Write();
            OMP::ForSetupRows(0, index(values.size()), [&](index iRow)
                              { write.View()(iRow, 0) = values[size_t(iRow)]; });
            return result;
        }

        // The source remains immutable through the coordinate pull. Neither
        // the temporary rows nor their numbering is published in the child.
        struct Bisection : Setup::TypedMeshPulls<real>
        {
            const NativeOwnedMeshData &owned;
            NativeMeshBuildOptions options;
            std::vector<index> remote;
            Runtime::Array<real> ghostCoords;
            std::vector<std::vector<index>> cellNodes, boundaryNodes;
            std::vector<std::vector<NodePeriodicBits>> cellBits, boundaryBits;
            std::vector<ElemInfo> cellInfo, boundaryInfo;
            std::vector<index> cellParents, boundaryParents, nodeParents;

            explicit Bisection(const OwnedRefinementInput &input)
                : TypedMeshPulls(input.mpi), owned(input.source), options(input.options)
            {
                if (!options.audit)
                    options.audit = owned.audit;
                if (!options.communication)
                    options.communication = owned.communication;
            }

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                for (const auto &[kind, space] : owned.spaces)
                    DNDS_check_throw_info(space.Valid() && space.NumGhost() == 0, "owned bisection requires owned-only entity spaces");
                DNDS_check_throw_info(owned.coords && owned.cellInfo && owned.bndInfo &&
                                          (!owned.periodic || (owned.cellNodesPbi && owned.bndNodesPbi)),
                                      "missing bisection source metadata");
                return owned.identity.meshNamespace + "/" + std::to_string(owned.dimension) + "/" + std::to_string(owned.periodic);
            }

            DNDS_LOCAL_OPERATOR void Request()
            {
                // Validate the detached global cones without assembling a
                // second mesh or discovering any nonincident remote nodes.
                AdjacencyRegistry validate(mpi);
                const auto &nodes = owned.spaces.at(EntityKind::Node);
                const Setup::PullSource source(nodes);
                for (const auto &[key, relation] : std::initializer_list<std::pair<AdjacencyDescriptor, MeshRelation>>{
                         {Adj::Cell2Node, MeshRelation::CellNodes}, {Adj::Bnd2Node, MeshRelation::BoundaryNodes}})
                {
                    const auto &rows = owned.relations[size_t(relation)].value();
                    validate.Register(MeshAdjacencyRead(key, owned.spaces.at(key.from), nodes, Adj_PointToGlobal, rows));
                    const auto read = rows.Read();
                    for (index row = 0; row < index(rows.RowCount()); ++row)
                        for (const auto global : read.BorrowRow(row))
                            if (!source.numbering.GlobalToLocal(global))
                                remote.push_back(global);
                }
                std::sort(remote.begin(), remote.end());
                remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
                Pull(source, remote, {{*owned.coords, ghostCoords}});
            }

            DNDS_LOCAL_OPERATOR OwnedSpaces::Counts Split()
            {
                const auto &nodes = owned.spaces.at(EntityKind::Node);
                const auto numbering = nodes.ReadNumbering();
                const Runtime::ArrayPair<real> values{*owned.coords, ghostCoords};
                const auto coordinateRead = values.ReadCombined();
                auto nodeIds = owned.ids.at(EntityKind::Node).Read();
                nodeParents.resize(size_t(nodes.NumOwned()));
                OMP::ForSetupRows(0, index(nodeParents.size()), [&](index iRow)
                                  { nodeParents[size_t(iRow)] = nodeIds.View()(iRow, 0); });
                auto split = [&](EntityKind kind, const Runtime::Array<index> &cones,
                                 const Runtime::Array<ElemInfo> &metadata, auto &children, auto &childInfo, auto &parents, auto &childBits)
                {
                    auto cone = cones.Read();
                    auto info = metadata.Read();
                    auto ids = owned.ids.at(kind).Read();
                    DNDS_check_throw_info(cones.RowCount() == metadata.RowCount() && ids.View().RowCount() == cones.RowCount(),
                                          "bisection parent metadata row count differs");
                    std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> images;
                    if (owned.periodic)
                    {
                        images.emplace((kind == EntityKind::Cell ? *owned.cellNodesPbi : *owned.bndNodesPbi).Read());
                        DNDS_check_throw_info(images->View().RowCount() == cones.RowCount(), "bisection periodic row count differs");
                    }
                    // Stable parent-prefix numbering lets every parent populate its
                    // own children, metadata and ancestry without shared appends.
                    std::vector<index> childStarts(size_t(cones.RowCount()) + 1, 0);
                    OMP::ForSetupRows(0, cones.RowCount(), [&](index iRow)
                                      {
                        DNDS_check_throw_info(info.View().RowSize(iRow) == 1 && ids.View().RowSize(iRow) == 1 &&
                                                  (!images || images->View().RowSize(iRow) == cone.View().RowSize(iRow)),
                                              "invalid bisection parent metadata or periodic labels");
                        const Elem::Element element{info.View()(iRow, 0).getElemType()};
                        DNDS_check_throw_info(element.GetOrder() == 2 && element.GetO2NumBisect() > 0 &&
                                                  cone.View().RowSize(iRow) == size_t(element.GetNumNodes()),
                                              "native O2 bisection requires supported complete quadratic elements");
                        childStarts[size_t(iRow) + 1] = element.GetO2NumBisect(); });
                    for (index iRow = 0; iRow < cones.RowCount(); ++iRow)
                        childStarts[size_t(iRow) + 1] = CheckedSize::Add(childStarts[size_t(iRow)], childStarts[size_t(iRow) + 1]);
                    children.resize(size_t(childStarts.back()));
                    childInfo.resize(size_t(childStarts.back()));
                    parents.resize(size_t(childStarts.back()));
                    if (owned.periodic)
                        childBits.resize(size_t(childStarts.back()));
                    OMP::ForSetupRows(0, cones.RowCount(), [&](index iRow)
                                      {
                        const auto row = size_t(iRow);
                        auto parentInfo = info.View()(row, 0);
                        const Elem::Element element{parentInfo.getElemType()};
                        DNDS_check_throw_info(element.GetOrder() == 2 && element.GetO2NumBisect() > 0 &&
                                                  cone.View().RowSize(row) == size_t(element.GetNumNodes()),
                                              "native O2 bisection requires supported complete quadratic elements");
                        tSmallCoords coordinates;
                        coordinates.resize(Eigen::NoChange, element.GetNumNodes());
                        std::vector<index> globals(size_t(element.GetNumNodes()));
                        std::vector<NodePeriodicBits> bits(globals.size());
                        for (size_t slot = 0; slot < globals.size(); ++slot)
                        {
                            globals[slot] = cone.View()(row, slot);
                            const auto local = numbering.GlobalToLocal(globals[slot]);
                            index sourceRow = 0;
                            if (local)
                                sourceRow = *local;
                            else
                            {
                                const auto it = std::lower_bound(remote.begin(), remote.end(), globals[slot]);
                                DNDS_check_throw_info(it != remote.end() && *it == globals[slot], "native bisection source node closure is incomplete");
                                sourceRow = nodes.NumOwned() + index(it - remote.begin());
                            }
                            if (images) bits[slot] = images->View()(row, slot);
                            const auto point = coordinateRead.BorrowRow(sourceRow);
                            DNDS_check_throw_info(point.size() == 3, "native bisection coordinate width differs");
                            const tPoint value{point[0], point[1], point[2]};
                            coordinates.col(Eigen::Index(slot)) = owned.periodic ? owned.periodicInfo.GetCoordByBits(value, bits[slot]) : value;
                        }
                        DNDS_check_throw_info(coordinates.allFinite(), "native bisection source coordinates are not finite");
                        const auto variant = Elem::GetO2ElemBisectVariant(element, coordinates);
                        for (int child = 0; child < element.GetO2NumBisect(); ++child)
                        {
                            const auto output = size_t(childStarts[row] + child);
                            const auto childElement = element.ObtainO2BisectElem(child);
                            DNDS_check_throw_info(childElement.GetOrder() == 1, "native bisection child is not first order");
                            std::vector<index> nodes(size_t(childElement.GetNumNodes()));
                            auto mutableElement = element;
                            mutableElement.ExtractO2BisectElemNodes(child, variant, globals, nodes);
                            children[output] = std::move(nodes);
                            if (owned.periodic)
                            {
                                std::vector<NodePeriodicBits> labels(size_t(childElement.GetNumNodes()));
                                mutableElement.ExtractO2BisectElemNodes(child, variant, bits, labels);
                                childBits[output] = std::move(labels);
                            }
                            auto value = parentInfo;
                            value.setElemType(childElement.type);
                            childInfo[output] = value;
                            parents[output] = ids.View()(row, 0);
                        } });
                };
                split(EntityKind::Cell, *owned.relations[size_t(MeshRelation::CellNodes)], *owned.cellInfo, cellNodes, cellInfo, cellParents, cellBits);
                split(EntityKind::Bnd, *owned.relations[size_t(MeshRelation::BoundaryNodes)], *owned.bndInfo, boundaryNodes, boundaryInfo, boundaryParents, boundaryBits);
                return {mpi, nodes.NumOwned(), CheckedSize::Cast<index>(cellNodes.size()), CheckedSize::Cast<index>(boundaryNodes.size())};
            }

            DNDS_LOCAL_OPERATOR PrimaryMeshInput Finish(OwnedSpaces spaces, NativeMeshProvenance &provenance)
            {
                NativeMeshInput input{mpi, owned.dimension, std::move(spaces.cells), std::move(spaces.nodes), std::move(spaces.boundaries), ChildRows(cellNodes), ChildRows(boundaryNodes), *owned.coords, Column(cellInfo), Column(boundaryInfo), {}};
                provenance.sourceNamespace = owned.identity.meshNamespace;
                provenance.sourceIds.emplace(EntityKind::Node, Column(nodeParents));
                provenance.sourceIds.emplace(EntityKind::Cell, Column(cellParents));
                provenance.sourceIds.emplace(EntityKind::Bnd, Column(boundaryParents));
                provenance.sourceKinds = {{EntityKind::Node, EntityKind::Node}, {EntityKind::Cell, EntityKind::Cell}, {EntityKind::Bnd, EntityKind::Bnd}};
                input.provenance = provenance;
                if (owned.periodic)
                {
                    input.periodic = true;
                    input.periodicInfo = owned.periodicInfo;
                    input.cellNodesPbi = ChildRows(cellBits);
                    input.boundaryNodesPbi = ChildRows(boundaryBits);
                }
                return {std::move(input), options};
            }
        };
    }

    RefinementResults BisectOwnedBatch(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       const RefinementInputs &inputs)
    {
        RefinementResults result;
        std::vector<std::optional<PrimaryMeshInput>> primary;
        {
            Setup::MeshGroup<Bisection> batch(control, context, inputs);
            Setup::RunMeshPulls<&Bisection::Request>(batch);
            std::vector<std::optional<OwnedSpaces::Counts>> counts;
            MPI::LocalStage(control, [&]
                            {
                counts.resize(inputs.size());
                for (Bisection &mesh : batch.members)
                    counts[mesh.slot].emplace(mesh.Split()); });
            auto spaces = OwnedSpaces::Build(control, counts);
            MPI::LocalStage(control, [&]
                            {
                primary.resize(inputs.size());
                result.resize(inputs.size());
                for (Bisection &mesh : batch.members)
                {
                    const auto k = mesh.slot;
                    primary[k].emplace(mesh.Finish(std::move(spaces[k].value()), result[k].emplace().provenance));
                } });
        }
        auto output = BuildPrimaryMeshes(control, context, std::move(primary));
        for (size_t k = 0; k < output.size(); ++k)
            if (result[k])
                result[k]->owned = std::move(output[k].value());
        return result;
    }

    NativeOwnedMeshDerivedResult NativeMeshRefinement::BisectOwned(const NativeOwnedMeshData &source, const MPIInfo &mpi,
                                                                   NativeMeshBuildOptions options)
    {
        const auto context = options.communication ? options.communication : source.communication;
        RefinementInputs inputs;
        MPI::LocalStage(mpi, [&]
                        { inputs.emplace_back(OwnedRefinementInput{source, mpi, std::move(options)}); });
        auto result = BisectOwnedBatch(mpi, context, inputs);
        return std::move(result.front().value());
    }

    NativeMeshDerivedResult NativeMeshRefinement::Bisect(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                         NativeMeshBuildOptions options)
    {
        // This entry orchestrates capture, owned refinement and one final ghost
        // assembly. Teams are inside independent fill leaves, never around MPI.
        auto result = BisectOwned(NativeMeshAssembler::CaptureOwned(source, mpi), mpi, options);
        GhostSpec recipe;
        result.owned.LocalStage(mpi, [&]
                                { recipe = DefaultNativeMeshGhostSpec(result.owned, options.cellLayers, options.completeNodeStar); });
        return {NativeMeshAssembler::Build(mpi, std::move(result.owned), recipe), std::move(result.provenance)};
    }

}
