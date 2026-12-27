#include "MaterialWallDistance.hpp"
#include "Geom/Geometry/WallPointBatch.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "Geom/Setup/IdRowBatch.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        namespace R = Runtime;
        using Context = std::shared_ptr<R::CommunicationContext>;
        using Values = R::Array<real>;
        using Ids = R::Array<index>;
        constexpr int competitionColumn = 3, numericalColumn = 7, nodeWidth = 11, facetWidth = 14;
        struct Facet
        {
            index id;
            int zone;
            tSmallCoords coordinates;
            std::vector<index> nodes;
        };

        bool Contains(const std::vector<int> &zones, int zone)
        {
            return std::binary_search(zones.begin(), zones.end(), zone);
        }

        // The material representation is independent of the search backend.
        // Preserve the fitted P1 center fan and persistent cell/slot identity.
        WallSelection Patches(int dim, const std::vector<Facet> &facets, const std::vector<int> &zones, const std::string &name)
        {
            WallSelection selected{name, dim, {}};
            for (const auto &f : facets)
            {
                if (!Contains(zones, f.zone))
                    continue;
                const auto &x = f.coordinates;
                if (x.cols() == 4)
                {
                    const tPoint center = x.rowwise().mean();
                    for (int j = 0; j < 4; ++j)
                    {
                        auto &p = selected.patches.emplace_back();
                        p.source = f.id;
                        p.piece = j;
                        p.xyz.col(0) = x.col(j);
                        p.xyz.col(1) = x.col((j + 1) % 4);
                        p.xyz.col(2) = center;
                    }
                }
                else
                {
                    auto &p = selected.patches.emplace_back();
                    p.source = f.id;
                    p.xyz.leftCols(dim) = x;
                }
            }
            return selected;
        }

        struct SavedField
        {
            Ids ids;
            Values data, matched;
            Setup::PartitionOrder order;

            void Read(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &file,
                      const std::string &name, index expected, int width)
            {
                index total = 0;
                file->ReadIndex(name + "_count", total);
                DNDS_check_throw_info(total == expected, "wrong fitted wall archive " + name + " count");
                const auto split = EvenSplitRange(mpi.rank, mpi.size, total);
                const Serializer::ArrayGlobalOffset part{split.second - split.first, split.first};
                ids = R::ReadArray<index>(file, name + "_ids", mpi, part);
                data = R::ReadArray<real>(file, name, mpi, part);
                MPI::LocalStage(mpi, [&]
                                { DNDS_check_throw_info(!data.Layout().IsVariable() && data.Layout().Width() == width &&
                                                            data.RowCount() == ids.RowCount(),
                                                        "invalid fitted wall archive row shape"); });
            }
        };

        void WriteRows(const MPIInfo &mpi, const Serializer::SerializerBaseSSP &file, const std::string &name,
                       const Ids &ids, const Values &rows, index total)
        {
            file->WriteIndex(name + "_count", total);
            R::WriteArray(ids, file, name + "_ids", mpi);
            R::WriteArray(rows, file, name, mpi);
        }

        /// A lane owns the material coordinates, certificates and transient
        /// sidecar rows. It never owns a collective or a transfer operation.
        struct Material : Setup::MeshMember
        {
            UnstructuredMesh &mesh;
            WallDistanceInput &input;
            const bool publish;
            const int dimension;
            const EntitySpace space;
            const index n;
            bool numerical = false, distinct = false;
            std::string header, legacyHeader;
            real extent = 0, length = 0;
            std::vector<Facet> facets;
            Ids nodeIds, facetIds;
            Values nodes, walls;
            std::vector<WallSelection> sets;
            std::vector<tPoint> points;
            MaterialWallDistance result;
            SavedField nodeFile, facetFile;
            std::tuple<std::vector<Setup::PartitionColumn<real>>> payloads;

            DNDS_LOCAL_OPERATOR void PackArchive()
            {
                if (!input.read)
                    return;
                auto &columns = std::get<0>(payloads);
                columns.push_back(nodeFile.order.Column(nodeFile.data, nodeFile.matched));
                columns.push_back(facetFile.order.Column(facetFile.data, facetFile.matched));
            }

            DNDS_LOCAL_OPERATOR void AcceptArchive()
            {
                if (!input.read)
                    return;
                CheckSaved(nodeFile.matched, facetFile.matched);
                nodes = std::move(nodeFile.matched);
                payloads = {};
                nodeFile = {};
                facetFile = {};
            }

            explicit Material(MaterialWallInput &source)
                : MeshMember(source.mesh.getMPI()), mesh(source.mesh), input(source.settings),
                  publish(source.includeNumericalGhost), dimension(mesh.getDim()),
                  space(mesh.Entities(EntityKind::Node)), n(space.NumOwned()) {}

            DNDS_LOCAL_OPERATOR std::string Describe()
            {
                SortUnique(input.competition);
                SortUnique(input.noSlip);
                numerical = !input.noSlip.empty();
                legacyHeader = nlohmann::ordered_json{{"format", "DNDS.materialWallDistance.1"}, {"dimension", dimension}, {"domain", input.domain}, {"competition", input.competition}, {"noSlip", input.noSlip}, {"frame", "unposed mesh coordinates"}, {"units", "mesh length"}, {"error", input.uncertainty}}.dump();
                auto schema = nlohmann::ordered_json::parse(legacyHeader);
                schema["format"] = "DNDS.materialWallDistance.2";
                schema["representation"] = "P1-center-fan";
                schema["tie"] = "persistent-cell-slot-piece";
                schema["uncertainty"] = "absolute-represented-minimum";
                header = schema.dump();
                distinct = numerical && input.noSlip != input.competition;
                const auto &search = input.search;
                DNDS_check_throw_info((dimension == 2 || dimension == 3) && !input.domain.empty() && !input.competition.empty() &&
                                          std::isfinite(input.uncertainty) && input.uncertainty >= 0 && (!input.read || !input.archive.empty()),
                                      "invalid fitted wall field source, selection or error bound");
                DNDS_check_throw_info(input.read || (input.execution >= 0 && (search.backend == "automatic" ||
                                                                              search.backend == "pointQuery" || search.backend == "distributedBVH")),
                                      "fitted fields require a certified nearest backend");
                return nlohmann::ordered_json::array({header, input.archive, input.read, publish, input.execution,
                                                      search.backend, search.prefixDepth, search.replyDepth, search.requestBytes, search.replyBytes, search.prefixBytes})
                    .dump();
            }

            DNDS_LOCAL_OPERATOR void Capture()
            {
                nodeIds = Ids(R::RowLayout::Dense(n, 1));
                nodes = Values(R::RowLayout::Dense(n, nodeWidth));
                if (!input.read)
                    points.resize(n);
                const auto lease = mesh.AcquireRead(MeshReadRequirements::CellFlux());
                const auto view = lease.HostView();
                auto ids = nodeIds.Write();
                auto x = nodes.Write();
                for (index row = 0; row < n; ++row)
                {
                    ids.View()(row, 0) = mesh.OriginalEntityId(EntityKind::Node, row);
                    const tPoint p = view.Coord(row);
                    DNDS_check_throw_info(p.allFinite(), "nonfinite material coordinate");
                    if (!input.read)
                        points[row] = p;
                    extent = std::max(extent, p.cwiseAbs().maxCoeff());
                    auto dst = x.View().Row(row);
                    std::copy_n(p.data(), 3, dst);
                    std::fill_n(dst + 3, nodeWidth - 3, 0.);
                }
                for (index row = 0; row < view.NumCell(); ++row)
                {
                    const auto faces = view.CellFaces(row);
                    for (index slot = 0; slot < index(faces.size()); ++slot)
                    {
                        const auto face = faces[slot];
                        const int zone = view.GetFaceZone(face);
                        if (!Contains(input.competition, zone) && !Contains(input.noSlip, zone))
                            continue;
                        const index parent = mesh.OriginalEntityId(EntityKind::Cell, row);
                        DNDS_check_throw_info(parent >= 0 && slot < 8 && parent <= (INT64_MAX - slot) / 8, "invalid material wall parent");
                        auto &f = facets.emplace_back();
                        f.id = parent * 8 + slot;
                        f.zone = zone;
                        view.GetCoordsOnFace(face, f.coordinates);
                        const auto vertices = view.FaceNodes(face);
                        f.nodes.assign(vertices.begin(), vertices.end());
                        DNDS_check_throw_info((dimension == 2 && vertices.size() == 2) ||
                                                  (dimension == 3 && (vertices.size() == 3 || vertices.size() == 4)),
                                              "expected P1 fitted wall");
                    }
                }
                if (!input.read)
                {
                    sets.push_back(Patches(dimension, facets, input.competition, "competition"));
                    if (distinct)
                        sets.push_back(Patches(dimension, facets, input.noSlip, "numerical"));
                }
                if (input.archive.empty())
                    return;
                facetIds = Ids(R::RowLayout::Dense(facets.size(), 1));
                walls = Values(R::RowLayout::Dense(facets.size(), facetWidth));
                auto keys = facetIds.Write();
                auto data = walls.Write();
                for (size_t i = 0; i < facets.size(); ++i)
                {
                    const auto &f = facets[i];
                    keys.View()(i, 0) = f.id;
                    auto dst = data.View().Row(i);
                    std::fill_n(dst, facetWidth, 0.);
                    dst[0] = f.zone;
                    dst[1] = f.coordinates.cols();
                    std::copy_n(f.coordinates.data(), f.coordinates.size(), dst + 2);
                }
            }

            DNDS_LOCAL_OPERATOR void CheckSaved(const Values &values, const Values &boundaries) const
            {
                const auto saved = values.Read(), current = nodes.Read();
                for (index i = 0; i < n; ++i)
                    DNDS_check_throw_info(std::equal(saved.View().Row(i), saved.View().Row(i) + 3, current.View().Row(i)),
                                          "stale fitted wall archive node geometry");
                const auto a = boundaries.Read(), b = walls.Read();
                for (size_t i = 0; i < facets.size(); ++i)
                    DNDS_check_throw_info(std::equal(a.View().Row(i), a.View().Row(i) + facetWidth, b.View().Row(i)),
                                          "stale fitted wall archive patch topology");
            }

            DNDS_LOCAL_OPERATOR void Encode(NodalWallResult &value, size_t field)
            {
                DNDS_check_throw_info(value.owned.size() == size_t(n), "incomplete material wall rows");
                auto write = nodes.Write();
                for (index row = 0; row < n; ++row)
                {
                    auto &hit = value.owned[row];
                    DNDS_check_throw_info(hit.Certified(), "missing or uncertified material wall distance");
                    hit.AddError(16 * std::numeric_limits<real>::epsilon() * length);
                    hit.AddError(input.uncertainty);
                    auto out = write.View().Row(row) + (field ? numericalColumn : competitionColumn);
                    std::copy_n(hit.displacement.data(), 3, out);
                    out[3] = hit.absoluteError;
                }
            }

            DNDS_LOCAL_OPERATOR void Resolve()
            {
                const int second = input.noSlip == input.competition ? competitionColumn : numericalColumn;
                result.nodal = Values(R::RowLayout::Dense(n, distinct ? 4 : 2));
                result.numerical = Values(R::RowLayout::Dense(n, 3));
                const auto read = nodes.Read();
                auto scalars = result.nodal.Write(), vectors = result.numerical.Write();
                for (index i = 0; i < n; ++i)
                {
                    const auto row = read.View().Row(i);
                    for (int field = 0; field < (distinct ? 2 : 1); ++field)
                    {
                        const int col = field ? second : competitionColumn;
                        const real d = tPointConstMap(row + col).norm();
                        const real e = row[col + 3];
                        DNDS_check_throw_info(std::isfinite(d) && d <= length && std::isfinite(e) && e >= input.uncertainty,
                                              "invalid fitted distance or uncertainty");
                        scalars.View()(i, 2 * field) = d;
                        scalars.View()(i, 2 * field + 1) = e;
                    }
                    std::copy_n(row + second, 3, vectors.View().Row(i));
                    if (!numerical)
                        vectors.View()(i, 0) = std::pow(veryLargeReal, .25);
                }
            }

            DNDS_LOCAL_OPERATOR void Pack(Values::WriteLease &send, index &cursor, int width) const
            {
                const auto scalar = result.nodal.Read(), vector = result.numerical.Read();
                for (index i = 0; i < n; ++i)
                {
                    auto row = send.View().Row(cursor++);
                    row[0] = scalar.View()(i, 0);
                    row[1] = distinct ? scalar.View()(i, 2) : 0.;
                    if (publish)
                        std::copy_n(vector.View().Row(i), 3, row + 2);
                    else
                        std::fill(row + 2, row + width, 0.);
                }
            }

            DNDS_LOCAL_OPERATOR void Check(const Values::ReadLease &halo, index &cursor)
            {
                const auto owned = result.nodal.Read();
                for (const auto &f : facets)
                    for (const auto i : f.nodes)
                    {
                        DNDS_check_throw_info(i >= 0 && i < space.NumLocal(), "invalid wall vertex index");
                        for (int field = 0; field < (distinct ? 2 : 1); ++field)
                            if (Contains(field ? input.noSlip : input.competition, f.zone))
                            {
                                const real d = i < n ? owned.View()(i, 2 * field) : halo.View()(cursor + i - n, field);
                                DNDS_check_throw_info(d <= 64 * std::numeric_limits<real>::epsilon() * length,
                                                      "nonzero fitted distance on a selected wall node");
                            }
                    }
                if (publish)
                {
                    result.numericalGhost = Values(R::RowLayout::Dense(space.NumGhost(), 3));
                    auto write = result.numericalGhost.Write();
                    for (index i = 0; i < space.NumGhost(); ++i)
                        std::copy_n(halo.View().Row(cursor + i) + 2, 3, write.View().Row(i));
                }
                cursor += space.NumGhost();
            }
        };

        /// Only explicit archive I/O uses the original file membership.
        /// Live searches share control rounds across all eligible meshes.
        void ReadArchive(Material &m, index totalFacets)
        {
            const auto &mpi = m.mpi;
            const auto &input = m.input;
            auto file = std::make_shared<Serializer::SerializerH5>(mpi);
            file->OpenFile(input.archive, true);
            std::string stored;
            file->ReadString("metadata", stored);
            MPI::LocalStage(mpi, [&]
                            { DNDS_check_throw_info(stored == m.header || (input.search.backend == "automatic" && stored == m.legacyHeader),
                                                    "incompatible wall archive body, units, frame, wall subset or error"); });
            m.nodeFile.Read(mpi, file, "nodes", m.space.NumGlobal(), nodeWidth);
            m.facetFile.Read(mpi, file, "facets", totalFacets, facetWidth);
            file->CloseFile();
        }

        void WriteArchive(Material &m, index totalFacets)
        {
            auto file = std::make_shared<Serializer::SerializerH5>(m.mpi);
            file->OpenFile(m.input.archive, false);
            file->WriteString("metadata", m.header);
            WriteRows(m.mpi, file, "nodes", m.nodeIds, m.nodes, m.space.NumGlobal());
            WriteRows(m.mpi, file, "facets", m.facetIds, m.walls, totalFacets);
            file->CloseFile();
        }

        /// Close the member files before matching either family. All node
        /// and facet directories share two control-wide sparse rounds. The
        /// group slot distinguishes even identical IDs in unrelated meshes.
        void RestoreFields(Setup::MeshGroup<Material> &batch, const std::vector<index> &totals)
        {
            const auto &mpi = batch.control;
            std::vector<R::CommunicationPolicies::Setting> policies;
            MPI::LocalStage(mpi, [&]
                            {
                policies.resize(batch.slots.size());
                for (Material &m : batch.members)
                    if (m.input.read)
                    {
                        auto &policy = policies[m.slot];
                        policy.context = m.space.Communication();
                        if (!policy.context) policy.duplicate = m.mpi.comm;
                    } });
            const auto contexts = R::CommunicationPolicies::Prepare(mpi, policies);
            Setup::PrepareGroups(mpi, batch.members, [&](Material &m)
                                 {
                if (m.input.read) ReadArchive(m, totals[m.slot]); }, "another fitted wall input failed");
            std::vector<std::optional<Setup::IdRowInput>> requests;
            MPI::LocalStage(mpi, [&]
                            {
                requests.resize(2 * batch.slots.size());
                for (Material &m : batch.members)
                    if (m.input.read)
                    {
                        const auto k = m.slot;
                        requests[2*k].emplace(Setup::IdRowInput{contexts[k], m.nodeFile.ids, m.nodeIds});
                        requests[2*k+1].emplace(Setup::IdRowInput{contexts[k], m.facetFile.ids, m.facetIds});
                    } });
            auto routes = Setup::BuildIdRows(mpi, batch.context, requests);
            MPI::LocalStage(mpi, [&]
                            {
                for (Material &m : batch.members)
                    if (m.input.read)
                    {
                        m.nodeFile.order.Assign(routes[2*m.slot].value());
                        m.facetFile.order.Assign(routes[2*m.slot+1].value());
                    } });
            using Rows = Setup::MeshPhase<&Material::PackArchive, Setup::PayloadRound<real>, &Material::AcceptArchive>;
            Setup::RunMeshPhases<Rows>(batch);
        }
    }

    std::vector<std::optional<MaterialWallDistance>> MaterialWallDistance::PrepareBatch(
        const Context &control, int dimension, std::vector<std::optional<MaterialWallInput>> inputs)
    {
        DNDS_check_throw_info(control, "missing fitted wall control group");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Material> batch(mpi, control, inputs);
        Setup::AgreeControl(control, std::array<uint64_t, 1>{uint64_t(dimension)});
        std::vector<std::optional<MaterialWallDistance>> results;
        std::vector<real> lengths;
        std::vector<Setup::EntityHaloBatch::Space> nodes;
        std::vector<std::optional<WallSearchDetail::PointSource>> queries;
        // Agree once on the providers used across all material meshes.
        enum Requirement
        {
            AnyWall,
            Vectors,
            ArchiveInput,
            BVH,
            SidecarOutput,
            JointSearch,
            RequirementCount
        };
        std::array<int, RequirementCount> needs{};
        MPI::LocalStage(mpi, [&]
                        {
            results.resize(inputs.size());
            nodes.resize(inputs.size());
            lengths.resize(inputs.size());
            queries.resize(2*inputs.size());
            for(Material &m : batch.members)
            {
                DNDS_check_throw_info(m.dimension==dimension,"wrong material wall dimension");
                m.Capture();
                const auto k=m.slot;
                lengths[k]=4*m.extent;
                nodes[k]={std::cref(m.space),m.mpi.comm};
                needs[AnyWall]=1;
                needs[Vectors]|=m.publish;
                needs[SidecarOutput]|=!m.input.read && !m.input.archive.empty();
                if(m.input.read)
                {
                    needs[ArchiveInput]=1;
                    continue;
                }
                if(m.input.search.backend=="distributedBVH")
                {
                    needs[BVH]=1;
                    continue;
                }
                needs[JointSearch]=1;
                for(size_t i=0;i<m.sets.size();++i)
                    queries[2*k+i].emplace(WallSearchDetail::PointSource{m.mpi,m.sets[i],m.points,m.input.execution});
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needs, mpi.comm);
        if (!needs[AnyWall])
            return results;
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{lengths.data(), lengths.size()}, mpi.comm);
        MPI::LocalStage(mpi, [&]
                        {
            for(Material &m : batch.members)
            {
                m.length=lengths[m.slot];
                DNDS_check_throw_info(std::isfinite(m.length) && m.length>0,"invalid fitted geometry extent");
            } });
        std::vector<index> facetCounts;
        if (needs[ArchiveInput] || needs[SidecarOutput])
        {
            MPI::LocalStage(mpi, [&]
                            {
                facetCounts.resize(inputs.size());
                for (Material &m : batch.members)
                    facetCounts[m.slot] = CheckedSize::Cast<index>(m.facets.size()); });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{facetCounts.data(), facetCounts.size()}, mpi.comm);
        }
        if (needs[ArchiveInput])
            RestoreFields(batch, facetCounts);
        if (needs[BVH])
        {
            // Differing zone lists can still select exactly the same patches.
            // Preserve the old search reuse test, agreed per mesh in one vote.
            const auto separate = batch.Maxima([](const Material &m)
                                               { return m.sets.size() == 2 && !WallSearchDetail::SamePatches(m.sets[0], m.sets[1]); });
            std::vector<std::optional<WallSearchDetail::DistributedSource>> trees;
            MPI::LocalStage(mpi, [&]
                            {
                trees.resize(queries.size());
                for (const Material &m : batch.members)
                    if (!m.input.read && m.input.search.backend == "distributedBVH")
                        for (int field = 0; field <= separate[m.slot]; ++field)
                            trees[2*m.slot+field].emplace(WallSearchDetail::DistributedSource{
                                m.mpi, m.sets[field], m.points, m.input.search, m.input.execution}); });
            WallSearchCounters joint;
            auto values = WallSearchDetail::DistributedBatch(control, trees, joint);
            MPI::LocalStage(mpi, [&]
                            {
                for (Material &m : batch.members)
                {
                    const auto first = 2 * m.slot;
                    if (!trees[first]) continue;
                    // Encode widens the error interval. Copy before applying it.
                    if (m.distinct && !separate[m.slot]) values[first+1].owned = values[first].owned;
                    for (size_t field = 0; field < m.sets.size(); ++field)
                        m.Encode(values[first+field], field);
                } });
        }
        if (needs[JointSearch])
        {
            WallSearchCounters counters;
            auto values = WallSearchDetail::PointQueryBatch(control, dimension, queries, counters);
            MPI::LocalStage(mpi, [&]
                            {
                for(Material &m : batch.members)
                    for(size_t i=0;i<m.sets.size();++i)
                        if(queries[2*m.slot+i])
                            m.Encode(values[2*m.slot+i],i); });
        }

        const auto route = Setup::EntityHaloBatch::Compile(control, nodes);
        Values send;
        MPI::LocalStage(mpi, [&]
                        {
            const int width=needs[Vectors]?5:2;
            send=Values(R::RowLayout::Dense(route.SourceRows(),width));
            auto write=send.Write();
            index cursor=0;
            for(Material &m : batch.members)
            {
                m.Resolve();
                m.Pack(write,cursor,width);
            }
            DNDS_check_throw_info(cursor==index(send.RowCount()),"wrong material wall source size"); });
        const auto ghosts = Setup::Transfer(route, send);
        MPI::LocalStage(mpi, [&]
                        {
            index cursor=0;
            const auto read=ghosts.Read();
            for(Material &m : batch.members)
            {
                m.Check(read,cursor);
                results[m.slot].emplace(std::move(m.result));
            }
            DNDS_check_throw_info(cursor==index(ghosts.RowCount()),"wrong material wall ghost size"); });
        if (needs[SidecarOutput])
            Setup::PrepareGroups(mpi, batch.members, [&](Material &m)
                                 {
                if(!m.input.read && !m.input.archive.empty()) WriteArchive(m, facetCounts[m.slot]); }, "another fitted wall archive write failed");
        return results;
    }

    MaterialWallDistance MaterialWallDistance::Prepare(UnstructuredMesh &mesh, int dimension, WallDistanceInput input)
    {
        auto result = PrepareBatch(R::CommunicationContext::Duplicate(mesh.getMPI().comm), dimension,
                                   {MaterialWallInput{mesh, std::move(input)}});
        return std::move(*result.front());
    }
}
