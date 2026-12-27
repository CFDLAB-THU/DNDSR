#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include "Geom/Unstructured/MeshIdentity.hpp"
#include <sstream>
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        void CheckRows(const Runtime::Array<T> &values, index count, std::optional<size_t> width = {})
        {
            DNDS_check_throw_info(values.GetDevice() == Runtime::Device::Host() && values.RowCount() == size_t(count),
                                  "native input host placement or owned row count mismatch");
            auto read = values.Read();
            if (width)
                for (size_t row = 0; row < read.View().RowCount(); ++row)
                    DNDS_check_throw_info(read.View().RowSize(row) == *width, "native input logical row width mismatch");
        }

        /// Uniform semantic components use a table view at publication. A
        /// metadata-only reinterpretation preserves the original value buffer
        /// and access controller, including aliases held by Python callers.
        template <class T>
        Runtime::Array<T> UniformTable(Runtime::Array<T> values, index width)
        {
            const auto layout = values.Layout();
            if (!layout.IsVariable())
            {
                DNDS_check_throw_info(layout.Width() == width, "native uniform input table width mismatch");
                return values;
            }
            for (index row = 0; row < layout.RowCount(); ++row)
            {
                DNDS_check_throw_info(layout.RowSize(row) == width, "native uniform input logical width mismatch");
                if (layout.IsRagged())
                    DNDS_check_throw_info(layout.Offset(row) == CheckedSize::Multiply(row, width),
                                          "native uniform CSR input is not tightly contiguous");
            }
            if (layout.IsRagged())
                DNDS_check_throw_info(layout.Elements() == CheckedSize::Multiply(layout.RowCount(), width),
                                      "native uniform CSR input has an invalid terminal offset");
            const auto stride = layout.IsPadded() && layout.RowCount() ? layout.Stride() : width;
            return Runtime::Array<T>::FromStorage(Runtime::RowLayout::Dense(layout.RowCount(), width, stride), values.Storage());
        }

        void CheckCone(const Runtime::Array<index> &cone, const Runtime::Array<ElemInfo> &info,
                       const EntitySpace &source, const EntitySpace &nodes, int dimension, bool boundary,
                       OptionalRef<const Runtime::Array<NodePeriodicBits>> periodic = {})
        {
            CheckRows(cone, source.NumOwned());
            CheckRows(info, source.NumOwned(), 1);
            auto entries = cone.Read();
            auto elements = info.Read();
            std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> bits;
            if (periodic)
            {
                CheckRows(*periodic, source.NumOwned());
                bits.emplace(periodic->Read());
            }
            std::array<std::pair<index, uint8_t>, Elem::CellNumNodeMax> seen{};
            for (size_t row = 0; row < entries.View().RowCount(); ++row)
            {
                const auto elementInfo = elements.View()(row, 0);
                DNDS_check_throw_info(elementInfo.type > Elem::UnknownElem && elementInfo.type < Elem::ElemType_NUM,
                                      "native input contains an unsupported element type");
                const Elem::Element element{elementInfo.getElemType()};
                DNDS_check_throw_info(element.GetDim() == dimension &&
                                          entries.View().RowSize(row) == size_t(element.GetNumNodes()),
                                      "native input cone differs from its element type/dimension");
                DNDS_check_throw_info(!boundary || FaceIDIsExternalBC(elementInfo.zone) || (periodic && FaceIDIsPeriodic(elementInfo.zone)),
                                      "native boundary requires an external or periodic zone");
                DNDS_check_throw_info(!bits || bits->View().RowSize(row) == entries.View().RowSize(row), "periodic cone slots differ from node slots");
                const auto count = entries.View().RowSize(row);
                DNDS_check_throw_info(count <= seen.size(), "native input cone exceeds the supported element size");
                for (size_t slot = 0; slot < count; ++slot)
                {
                    const auto node = entries.View()(row, slot);
                    const auto frame = bits ? uint8_t(bits->View()(row, slot)) : uint8_t(0);
                    DNDS_check_throw_info(node >= 0 && node < nodes.NumGlobal() && frame < 8,
                                          "native input node/image is invalid in an ordered cone");
                    seen[slot] = {node, frame};
                }
                std::sort(seen.begin(), seen.begin() + count);
                DNDS_check_throw_info(std::adjacent_find(seen.begin(), seen.begin() + count) == seen.begin() + count,
                                      "native input node/image is repeated in an ordered cone");
            }
        }

        Runtime::Array<index> IndexRows(const std::vector<std::vector<index>> &rows, std::optional<size_t> width = {})
        {
            return Runtime::BuildArrayRows<index>(rows.size(), [&](size_t row)
                                                  { return rows[row].size(); }, [&](size_t row, Runtime::RowSpan<index> output)
                                                  {
                if (!rows[row].empty())
                    std::copy(rows[row].begin(), rows[row].end(), output.data()); }, width);
        }

        /// Cell candidates in boundary-row order. A repeated parent or
        /// a periodic image must retain its original occurrence.
        struct BoundarySupport
        {
            std::vector<index> candidateCells;
            std::vector<size_t> starts;
            Runtime::Array<index> cones, metadata, frames;

            DNDS_LOCAL_OPERATOR void Request(Setup::MeshPulls &round, const NativeMeshInput &input,
                                             const MeshAdjacencyRead &containment)
            {
                if (!input.periodic && !input.boundaries.NumGlobal())
                    return;
                starts.push_back(0);
                for (index row = 0; row < containment.NumOwned(); ++row)
                {
                    DNDS_check_throw_info(input.periodic || containment.RowSize(row) == 1,
                                          "external boundary must have exactly one all-node containing cell");
                    for (auto cell : containment.GlobalRow(row))
                        candidateCells.push_back(cell);
                    starts.push_back(candidateCells.size());
                }
                const auto count = size_t(input.cells.NumOwned());
                auto info = input.cellInfo.Read();
                auto types = Runtime::BuildArrayRows<index>(count, [](size_t)
                                                            { return 1; }, [&](size_t row, auto out)
                                                            { out[0] = info.View()(row, 0).type; }, 1);
                std::vector<Setup::MeshPulls::Field> fields{{input.cellNodes, cones}, {types, metadata}};
                if (input.periodic)
                {
                    auto pbi = input.cellNodesPbi->Read();
                    auto bits = Runtime::BuildArrayRows<index>(count, [&](size_t row)
                                                               { return pbi.View().RowSize(row); }, [&](size_t row, auto out)
                                                               {
                            auto labels = pbi.BorrowRow(row);
                            for (size_t j=0; j<labels.size(); ++j)
                                out[j] = uint8_t(labels[j]); });
                    fields.push_back({bits, frames});
                }
                round.Pull(Setup::PullSource(input.cells), candidateCells, std::move(fields));
            }

            std::pair<MeshAdjacency, MeshAdjacency> PeriodicBoundaryRelations(
                const NativeMeshInput &input, const AdjacencyDescriptor &exactKind) const
            {
                auto nodes = cones.Read(), info = metadata.Read(), pbi = frames.Read();
                auto boundaryNodes = input.boundaryNodes.Read();
                auto boundaryFrames = input.boundaryNodesPbi->Read();
                auto boundaryInfo = input.boundaryInfo.Read();
                std::vector<std::vector<index>> exact(size_t(input.boundaries.NumOwned())), physical(exact.size());
                for (size_t boundary = 0; boundary < exact.size(); ++boundary)
                {
                    NativePeriodicNodes expected;
                    for (size_t slot = 0; slot < boundaryNodes.View().RowSize(boundary); ++slot)
                        expected.emplace_back(boundaryNodes.View()(boundary, slot), uint8_t(boundaryFrames.View()(boundary, slot)));
                    struct Occurrence
                    {
                        index cell;
                        t_index slot;
                        uint8_t frame;
                    };
                    std::vector<Occurrence> matches;
                    for (size_t candidate = starts[boundary]; candidate < starts[boundary + 1]; ++candidate)
                    {
                        Elem::Element element{static_cast<Elem::ElemType>(info.View()(candidate, 0))};
                        const auto values = nodes.BorrowRow(candidate), labels = pbi.BorrowRow(candidate);
                        std::vector<index> parent(values.begin(), values.end()), parentFrames(labels.begin(), labels.end());
                        for (t_index face = 0; face < element.GetNumFaces(); ++face)
                        {
                            const auto sub = element.ObtainFace(face);
                            if (sub.type != boundaryInfo.View()(boundary, 0).type)
                                continue;
                            std::vector<index> subNodes(size_t(sub.GetNumNodes())), subFrames(subNodes.size());
                            element.ExtractFaceNodes(face, parent, subNodes);
                            element.ExtractFaceNodes(face, parentFrames, subFrames);
                            NativePeriodicNodes actual;
                            for (size_t slot = 0; slot < subNodes.size(); ++slot)
                                actual.emplace_back(subNodes[slot], uint8_t(subFrames[slot]));
                            auto frame = NativePeriodicFrame(std::move(actual), expected);
                            if (frame)
                                matches.push_back({candidateCells[candidate], face, *frame});
                        }
                    }
                    auto side = std::find_if(matches.begin(), matches.end(), [](const auto &entry)
                                             { return entry.frame == 0; });
                    DNDS_check_throw_info(side != matches.end() && std::count_if(matches.begin(), matches.end(), [](const auto &entry)
                                                                                 { return entry.frame == 0; }) == 1,
                                          "boundary must match exactly one full element face in its physical frame");
                    exact[boundary] = {side->cell};
                    physical[boundary] = {side->cell, UnInitIndex};
                    const auto zone = boundaryInfo.View()(boundary, 0).zone;
                    if (FaceIDIsPeriodic(zone))
                    {
                        const uint8_t mask = uint8_t(1U << ((-int(zone) - 1) % 3));
                        DNDS_check_throw_info(matches.size() == 2, "periodic boundary must have exactly two physical face occurrences");
                        const auto &other = matches[side == matches.begin() ? 1 : 0];
                        DNDS_check_throw_info(other.frame == mask, "periodic partner frame differs from its boundary group");
                        physical[boundary][1] = other.cell;
                    }
                }
                return std::make_pair(MeshAdjacency(exactKind, input.boundaries, input.cells, IndexRows(exact)),
                                      MeshAdjacency(Adj::Bnd2CellCoupled, input.boundaries, input.cells, IndexRows(physical, 2)));
            }

            void ValidateBoundaryFaces(const NativeMeshInput &input) const
            {
                if (!input.boundaries.NumGlobal())
                    return;
                auto nodes = cones.Read(), elementTypes = metadata.Read();
                auto boundaryNodes = input.boundaryNodes.Read();
                auto boundaryInfo = input.boundaryInfo.Read();
                for (size_t boundary = 0; boundary < size_t(input.boundaries.NumOwned()); ++boundary)
                {
                    Elem::Element cell{static_cast<Elem::ElemType>(elementTypes.View()(boundary, 0))};
                    const auto source = nodes.BorrowRow(boundary);
                    std::vector<index> parent(source.begin(), source.end());
                    const auto target = boundaryNodes.BorrowRow(boundary);
                    std::vector<index> expected(target.begin(), target.end());
                    std::sort(expected.begin(), expected.end());
                    bool matched = false;
                    for (t_index face = 0; face < cell.GetNumFaces(); ++face)
                    {
                        const auto element = cell.ObtainFace(face);
                        if (element.type != boundaryInfo.View()(boundary, 0).type)
                            continue;
                        std::vector<index> actual(size_t(element.GetNumNodes()));
                        cell.ExtractFaceNodes(face, parent, actual);
                        std::sort(actual.begin(), actual.end());
                        matched = matched || actual == expected;
                    }
                    DNDS_check_throw_info(matched, "external boundary nodes do not form a face of their containing cell");
                }
            }
        };

        std::vector<index> ReferencedGhostNodes(const NativeMeshInput &input)
        {
            std::vector<index> ghosts;
            for (const auto array : {std::cref(input.cellNodes), std::cref(input.boundaryNodes)})
            {
                auto read = array.get().Read();
                ghosts.reserve(ghosts.size() + read.View().RowCount() * 2);
                for (size_t row = 0; row < read.View().RowCount(); ++row)
                    for (auto global : read.BorrowRow(row))
                        if (input.nodes.Owner(global) != input.mpi.rank)
                            ghosts.push_back(global);
            }
            std::sort(ghosts.begin(), ghosts.end());
            ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());
            return ghosts;
        }

        Runtime::Array<index> PadBoundaryCells(const MeshAdjacencyRead &relation,
                                               OptionalRef<const Runtime::Array<ElemInfo>> boundaryInfo = {})
        {
            Runtime::Array<index> rows(Runtime::RowLayout::Dense(size_t(relation.NumOwned()), 2));
            std::optional<Runtime::Array<ElemInfo>::ReadLease> info;
            if (boundaryInfo)
                info.emplace(boundaryInfo->Read());
            auto write = rows.Write();
            for (index boundary = 0; boundary < relation.NumOwned(); ++boundary)
            {
                DNDS_check_throw_info(relation.RowSize(boundary) == 1,
                                      "external boundary must have exactly one containing cell");
                write.View()(size_t(boundary), 0) = relation.ConvertedIndex(boundary, 0, Adj_PointToGlobal);
                // Legacy boundary incidence is own/self for a periodic side;
                // the physical partner belongs to its separate coupled key.
                write.View()(size_t(boundary), 1) = info && FaceIDIsPeriodic(info->View()(size_t(boundary), 0).zone)
                                                        ? write.View()(size_t(boundary), 0)
                                                        : UnInitIndex;
            }
            return rows;
        }

        /// Endpoint incidence is deliberately distinct from all-node
        /// incidence for a quadratic line. Both use the same node closure.
        AdjacencyDescriptor EndpointSupport()
        {
            auto key = Adj::Cell2Node.Inverted();
            key.semanticName = "geom.line.endpoint-support";
            key.semanticVersion = 1;
            return key;
        }

        struct Primary : Setup::MeshPulls
        {
            NativeMeshInput &input;
            const NativeMeshBuildOptions &options;
            MeshAuditOptions audit;
            std::shared_ptr<Runtime::CommunicationContext> communication;
            AdjacencyRegistry registry;
            GhostResult discovery;
            std::array<std::optional<MeshAdjacencyRead>, 3> cones;
            std::optional<Runtime::Array<index>> endpoints;
            std::optional<MeshAdjacency> containment;
            BoundarySupport boundary;
            NativeOwnedMeshData data;

            explicit Primary(PrimaryMeshInput &source)
                : MeshPulls(source.mesh.mpi), input(source.mesh), options(source.options),
                  audit(options.audit.value_or(MeshAuditOptions{})),
                  communication(options.communication ? options.communication : input.cells.Communication()), registry(mpi) {}

            DNDS_LOCAL_OPERATOR std::string Describe()
            {
                if (communication)
                {
                    input.cells = input.cells.WithCommunication(communication);
                    input.nodes = input.nodes.WithCommunication(communication);
                    input.boundaries = input.boundaries.WithCommunication(communication);
                }
                DNDS_check_throw_info(input.dimension >= 1 && input.dimension <= 3 && options.cellLayers >= 1,
                                      "invalid native mesh dimension/layer options");
                DNDS_check_throw_info(input.periodic ? bool(input.cellNodesPbi && input.boundaryNodesPbi) : !input.cellNodesPbi && !input.boundaryNodesPbi,
                                      "native periodic flag and ordered cone companions disagree");
                for (const auto *space : {&input.cells, &input.nodes, &input.boundaries})
                {
                    space->Validate();
                    DNDS_check_throw_info(space->MeshIdentity() == input.nodes.MeshIdentity() && !space->NumGhost(),
                                          "native input spaces must be sibling owned-only families");
                }
                DNDS_check_throw_info(input.cells.Kind() == EntityKind::Cell && input.nodes.Kind() == EntityKind::Node &&
                                          input.boundaries.Kind() == EntityKind::Bnd,
                                      "native input entity kinds are invalid");
                DNDS_check_throw_info(input.dimension != 1 || input.boundaries.NumGlobal() == 0,
                                      "native one-dimensional primary meshes require an empty boundary family; point elements are unsupported");
                CheckRows(input.coordinates, input.nodes.NumOwned(), 3);
                CheckCone(input.cellNodes, input.cellInfo, input.cells, input.nodes, input.dimension, false, input.cellNodesPbi ? OptionalRef(*input.cellNodesPbi) : nullptr);
                CheckCone(input.boundaryNodes, input.boundaryInfo, input.boundaries, input.nodes, input.dimension - 1, true, input.boundaryNodesPbi ? OptionalRef(*input.boundaryNodesPbi) : nullptr);
                input.coordinates = UniformTable(std::move(input.coordinates), 3);
                input.cellInfo = UniformTable(std::move(input.cellInfo), 1);
                input.boundaryInfo = UniformTable(std::move(input.boundaryInfo), 1);
                // Register validates each space's communicator against the caller
                // before the common inversion round.
                AdjacencyRegistry validate(mpi);
                validate.Register(MeshAdjacencyRead(Adj::Cell2Node, input.cells, input.nodes, Adj_PointToGlobal, input.cellNodes));
                validate.Register(MeshAdjacencyRead(Adj::Bnd2Node, input.boundaries, input.nodes, Adj_PointToGlobal, input.boundaryNodes));
                for (const auto &[kind, ids] : input.ids)
                {
                    DNDS_check_throw_info(kind == EntityKind::Cell || kind == EntityKind::Node || kind == EntityKind::Bnd,
                                          "native input IDs name an unsupported family");
                    const auto &space = kind == EntityKind::Cell ? input.cells : kind == EntityKind::Node ? input.nodes
                                                                                                          : input.boundaries;
                    CheckRows(ids, space.NumOwned(), 1);
                    auto read = ids.Read();
                    std::vector<index> listed;
                    if (audit.persistentIdentity)
                        listed.reserve(ids.RowCount());
                    for (size_t row = 0; row < ids.RowCount(); ++row)
                    {
                        const auto id = read.View()(row, 0);
                        DNDS_check_throw_info(id >= 0 && id != UnInitIndex, "native input ID is invalid");
                        if (audit.persistentIdentity)
                            listed.push_back(id);
                    }
                    if (audit.persistentIdentity)
                    {
                        std::sort(listed.begin(), listed.end());
                        DNDS_check_throw_info(std::adjacent_find(listed.begin(), listed.end()) == listed.end(),
                                              "native input IDs are locally duplicated");
                    }
                }
                std::ostringstream signature;
                signature << input.dimension << '/' << options.cellLayers << '/' << options.completeNodeStar
                          << '/' << input.periodic << '/' << audit.persistentIdentity << '/' << audit.closure
                          << '/' << input.cells.ChecksCollectivePreflight();
                for (const auto &entry : input.ids)
                    signature << '/' << int(entry.first);
                if (input.periodic)
                {
                    std::array<real, 60> values{};
                    size_t offset = 0;
                    for (size_t frame = 0; frame < 4; ++frame)
                    {
                        const auto rotation = input.periodicInfo.rotation[frame].map();
                        DNDS_check_throw_info(rotation.allFinite() && (rotation.transpose() * rotation - tGPoint::Identity()).norm() < 1e-10 &&
                                                  std::abs(rotation.determinant() - 1) < 1e-10 && input.periodicInfo.translation[frame].map().allFinite() &&
                                                  input.periodicInfo.rotationCenter[frame].map().allFinite(),
                                              "invalid native rigid periodic frame");
                        for (int i = 0; i < 9; ++i)
                            values[offset++] = rotation.data()[i];
                        for (int i = 0; i < 3; ++i)
                            values[offset++] = input.periodicInfo.translation[frame].map()[i];
                        for (int i = 0; i < 3; ++i)
                            values[offset++] = input.periodicInfo.rotationCenter[frame].map()[i];
                    }
                    signature << '|' << std::hexfloat;
                    for (auto value : values)
                        signature << '/' << (value == 0 ? real(0) : value);
                }
                return signature.str();
            }

            DNDS_LOCAL_OPERATOR void Prepare()
            {
                discovery.ghostIndices[EntityKind::Node] = ReferencedGhostNodes(input);
                cones[0].emplace(Adj::Cell2Node, input.cells, input.nodes, Adj_PointToGlobal, input.cellNodes);
                cones[1].emplace(Adj::Bnd2Node, input.boundaries, input.nodes, Adj_PointToGlobal, input.boundaryNodes);
                if (input.dimension == 1)
                {
                    auto rows = input.cellNodes.Read();
                    endpoints = Runtime::BuildArrayRows<index>(input.cells.NumOwned(), [](size_t)
                                                               { return 2; }, [&](size_t row, auto out)
                                                               { std::copy_n(rows.BorrowRow(row).begin(), 2, out.begin()); }, 2);
                    cones[2].emplace(Adj::Cell2Node, input.cells, input.nodes, Adj_PointToGlobal, *endpoints);
                }
            }

            DNDS_LOCAL_OPERATOR void Support(const std::vector<std::optional<MeshAdjacency>> &inverses)
            {
                const size_t first = slot * cones.size();
                registry.Register(inverses.at(first)->Read());
                registry.Register(inverses.at(first + 1)->Read());
                if (endpoints)
                    registry.Register(MeshAdjacencyRead(EndpointSupport(), input.nodes, input.cells, Adj_PointToGlobal,
                                                        inverses.at(first + 2)->Owned()));
            }

            DNDS_LOCAL_OPERATOR void Compose(const AdjacencyGhostPublication &support)
            {
                const auto &nodes = support.spaces.at(EntityKind::Node);
                const auto &cells = support.spaces.at(EntityKind::Cell);
                const auto &boundaries = support.spaces.at(EntityKind::Bnd);
                MeshAdjacency cellNodes(Adj::Cell2Node, cells, nodes, input.cellNodes);
                MeshAdjacency boundaryNodes(Adj::Bnd2Node, boundaries, nodes, input.boundaryNodes);
                const auto &nodeCells = support.relations.at(Adj::Cell2Node.Inverted());
                const auto &nodeBoundaries = support.relations.at(Adj::Bnd2Node.Inverted());
                auto cellCells = AdjacencyRegistry::Compose(cellNodes.Read(), nodeCells.Read(), true);
                containment.emplace(AdjacencyRegistry::ComposeAll(boundaryNodes.Read(), nodeCells.Read()));
                if (endpoints)
                {
                    MeshAdjacency line(Adj::Cell2Node, cells, nodes, *endpoints);
                    auto neighbors = AdjacencyRegistry::Compose(line.Read(), support.relations.at(EndpointSupport()).Read(), true);
                    data.namedRelations.emplace(LineEndpointNeighbors(), neighbors.Owned());
                }
                data.communication = communication;
                data.audit = audit;
                data.identity = std::move(input.identity);
                data.provenance = std::move(input.provenance);
                data.dimension = input.dimension;
                data.periodic = input.periodic;
                data.periodicInfo = input.periodicInfo;
                auto relation = [&](MeshRelation slot, const MeshAdjacency &relation)
                {
                    data.namedRelations.emplace(relation.Kind(), relation.Owned());
                    data.relations[size_t(slot)] = relation.Owned();
                };
                relation(MeshRelation::CellNodes, cellNodes);
                relation(MeshRelation::BoundaryNodes, boundaryNodes);
                relation(MeshRelation::CellCells, cellCells);
                data.cellCellsComplete = true;
                relation(MeshRelation::NodeCells, nodeCells);
                relation(MeshRelation::NodeBoundaries, nodeBoundaries);
            }

            DNDS_LOCAL_OPERATOR void Request()
            {
                boundary.Request(*this, input, containment->Read());
            }

            DNDS_LOCAL_OPERATOR MeshIdentityInput Finish()
            {
                data.namedRelations.emplace(containment->Kind(), containment->Owned());
                auto &boundaryCells = data.relations[size_t(MeshRelation::BoundaryCells)];
                if (input.periodic)
                {
                    const auto kind = AdjacencyDescriptor::Composition(Adj::Bnd2Node, Adj::Cell2Node.Inverted(),
                                                                       RelationSelection::Exact, false, "geom.boundary.physical-frame-face", 1, RelationPeriodicPolicy::FrameMatched);
                    auto [exact, physical] = boundary.PeriodicBoundaryRelations(input, kind);
                    boundaryCells = PadBoundaryCells(exact.Read(), std::cref(input.boundaryInfo));
                    data.namedRelations.emplace(exact.Kind(), exact.Owned());
                    data.namedRelations.emplace(physical.Kind(), physical.Owned());
                    data.namedRelations.emplace(Adj::Bnd2Cell, *boundaryCells);
                }
                else
                {
                    boundary.ValidateBoundaryFaces(input);
                    boundaryCells = PadBoundaryCells(containment->Read());
                }
                data.coords = input.coordinates;
                if (input.periodic)
                {
                    data.cellNodesPbi = input.cellNodesPbi;
                    data.bndNodesPbi = input.boundaryNodesPbi;
                }
                data.cellInfo = input.cellInfo;
                data.bndInfo = input.boundaryInfo;
                data.spaces = {{EntityKind::Cell, input.cells}, {EntityKind::Node, input.nodes}, {EntityKind::Bnd, input.boundaries}};
                std::map<EntityKind, index> maxima;
                for (auto kind : {EntityKind::Cell, EntityKind::Node, EntityKind::Bnd})
                {
                    const auto &space = data.spaces.at(kind);
                    auto owned = [&]()
                    {
                        const auto supplied = input.ids.find(kind);
                        if (supplied != input.ids.end())
                            return supplied->second;
                        Runtime::Array<index> generated(Runtime::RowLayout::Dense(size_t(space.NumOwned()), 1));
                        auto write = generated.Write();
                        for (index row = 0; row < space.NumOwned(); ++row)
                            write.View()(size_t(row), 0) = space.LocalToGlobal(row);
                        return generated;
                    }();
                    index maximum = -1;
                    auto read = owned.Read();
                    for (index row = 0; row < space.NumOwned(); ++row)
                        maximum = std::max(maximum, read.View()(size_t(row), 0));
                    maxima.emplace(kind, maximum);
                    data.ids.emplace(kind, std::move(owned));
                }
                data.requirements.inverse = true;
                return {mpi, std::move(data.identity), std::move(maxima)};
            }
        };
    }

    std::vector<std::optional<NativeOwnedMeshData>> BuildPrimaryMeshes(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<PrimaryMeshInput>> inputs)
    {
        Setup::MeshGroup<Primary> batch(control, context, inputs);
        {
            std::vector<std::optional<AdjacencyRegistry::InverseInput>> cones;
            MPI::LocalStage(control, [&]
                            {
                cones.resize(CheckedSize::Multiply(inputs.size(), size_t(3)));
                for (Primary &mesh : batch.members)
                {
                    mesh.Prepare();
                    for (size_t j=0; j<mesh.cones.size(); ++j)
                        if (auto &read = mesh.cones[j])
                            cones[mesh.slot * mesh.cones.size() + j].emplace(AdjacencyRegistry::InverseInput{*read, mesh.mpi});
                } });
            auto inverses = AdjacencyRegistry::InverseBatch(control, batch.Context(), cones);
            std::vector<std::optional<AdjacencyRegistry::PublicationInput>> requests;
            MPI::LocalStage(control, [&]
                            {
                requests.resize(inputs.size());
                for (Primary &mesh : batch.members)
                {
                    mesh.Support(inverses);
                    requests[mesh.slot].emplace(AdjacencyRegistry::PublicationInput{mesh.registry, mesh.discovery});
                } });
            auto temporary = AdjacencyRegistry::PublishBatch(control, batch.context, requests);
            MPI::LocalStage(control, [&]
                            {
                for (Primary &mesh : batch.members)
                    mesh.Compose(temporary[mesh.slot]); });
        }
        Setup::RunMeshPulls<&Primary::Request>(batch);
        std::vector<std::optional<MeshIdentityInput>> identities;
        std::vector<std::optional<NativeOwnedMeshData>> output;
        MPI::LocalStage(control, [&]
                        {
            identities.resize(inputs.size());
            output.resize(inputs.size());
            for (Primary &mesh : batch.members)
                identities[mesh.slot].emplace(mesh.Finish()); });
        auto namespaces = PrepareMeshIdentities(control, std::move(identities));
        MPI::LocalStage(control, [&]
                        {
            for (Primary &mesh : batch.members)
            {
                mesh.data.identity = std::move(namespaces[mesh.slot]);
                output[mesh.slot].emplace(std::move(mesh.data));
            } });
        return output;
    }

    NativeOwnedMeshData NativeMeshBuilder::Build(NativeMeshInput input, NativeMeshBuildOptions options)
    {
        const auto mpi = input.mpi;
        DNDS_check_throw_info(mpi.comm != MPI_COMM_NULL, "native mesh builder requires a communicator");
        auto context = options.communication ? options.communication : input.cells.Communication();
        std::vector<std::optional<PrimaryMeshInput>> requests;
        MPI::LocalStage(mpi, [&]
                        { requests.emplace_back(PrimaryMeshInput{std::move(input), std::move(options)}); });
        auto output = BuildPrimaryMeshes(mpi, context, std::move(requests));
        return std::move(output.front().value());
    }
}
