#include "Geom/Geometry/WallDistanceBatch.hpp"
#include "Geom/Geometry/MeshEdit.hpp"
#include "Geom/Geometry/WallPointBatch.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/GatherRound.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/OMP.hpp"
#include <sstream>

#define CGAL_DISABLE_ROUNDING_MATH_CHECK // for valgrind
#include <CGAL/Simple_cartesian.h>
#include <CGAL/AABB_tree.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_triangle_primitive_3.h>
#include <CGAL/AABB_segment_primitive_3.h>
#undef CGAL_DISABLE_ROUNDING_MATH_CHECK
namespace DNDS::Geom
{
    void UnstructuredMesh::PublishNodeWallDist(Runtime::Array<real> owned)
    {
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, checks);
        CheckCollectiveMutationAvailable(checks);
        const auto stamp = versions.Stamp();
        const auto nodes = Entities(EntityKind::Node);
        FieldTransferDetail::LocalStage(mpi, communication, [&]
                                        {
            DNDS_check_throw_info(owned.GetDevice() == Runtime::Device::Host() && !owned.Layout().IsVariable() &&
                owned.Layout().Width() == 3 && index(owned.RowCount()) == nodes.NumOwned(), "expected three components per owned node");
            const auto read = owned.Read();
            for (index i=0; i<nodes.NumOwned(); ++i)
                DNDS_check_throw_info(tPointConstMap(read.View().Row(i)).allFinite(),"non-finite nodal wall vector"); });
        auto halo = EntityGhostMapping(nodes).TransferRows(nodes, owned, Runtime::ElementSchema::Arithmetic<real>());
        std::shared_ptr<const UnstructuredMeshState> prepared;
        FieldTransferDetail::LocalStage(mpi, communication, [&]
                                        {
            halo = Runtime::Array<real>::FromStorage(Runtime::RowLayout::Dense(halo.RowCount(),3),halo.Storage());
            prepared = RequireNative()->WithWallDistance({owned,halo}); });
        PublishNativeGeometry(std::move(prepared), stamp, Runtime::Change::Values | Runtime::Change::Interface | Runtime::Change::Allocation);
    }

    namespace
    {
        namespace R = Runtime;

        // This is the legacy value-only CGAL backend. Keep primitive and
        // rank order identical even for reversed or overlapping memberships.
        // No geometry is sent outside a mesh's own communicator.
        struct ReplicatedWall : Setup::MeshMember
        {
            const WallSelection &source;
            const std::vector<tPoint> &points;
            NodalWallResult &result;
            int waves;
            std::vector<int> counts, offsets, idCounts, idOffsets;
            std::vector<std::array<index, 2>> globalIds;
            std::vector<std::array<real, 9>> all;

            ReplicatedWall(MPIInfo mpi, const WallSelection &source, const std::vector<tPoint> &points,
                           NodalWallResult &result, int execution)
                : MeshMember(mpi), source(source), points(points), result(result),
                  waves(execution == 1 ? mpi.size : std::min(mpi.size, std::max(1, execution))),
                  counts(mpi.size), offsets(mpi.size), idCounts(mpi.size), idOffsets(mpi.size)
            {
                DNDS_check_throw_info(source.patches.size() <= size_t(INT_MAX / 9), "wall surface exceeds MPI count range");
                counts[mpi.rank] = int(source.patches.size());
            }

            DNDS_LOCAL_OPERATOR void Prepare()
            {
                int total = 0;
                for (int rank = 0; rank < mpi.size; ++rank)
                {
                    const int n = counts[rank];
                    DNDS_check_throw_info(n >= 0 && n <= INT_MAX / 9 - total, "wall gather exceeds MPI count range");
                    idCounts[rank] = 2 * n;
                    idOffsets[rank] = 2 * total;
                    counts[rank] = 9 * n;
                    offsets[rank] = 9 * total;
                    total += n;
                }
                globalIds.resize(total);
                all.resize(total);
                size_t row = size_t(idOffsets[mpi.rank] / 2);
                for (const auto &p : source.patches)
                {
                    globalIds[row] = {p.source, p.piece};
                    std::copy_n(p.xyz.data(), 9, all[row++].data());
                }
                result.name = source.name;
                const auto remote = all.size() - source.patches.size();
                const size_t bytes = sizeof(all[0]) + sizeof(globalIds[0]);
                result.counters.replyBytes = remote * bytes;
                result.counters.acquiredFacets = remote;
                result.counters.peakCachedBytes = all.size() * bytes;
                result.owned.resize(points.size());
            }

            template <bool line>
            void Search()
            {
                using K = CGAL::Simple_cartesian<double>;
                using Point = K::Point_3;
                using Shape = std::conditional_t<line, K::Segment_3, K::Triangle_3>;
                using Iterator = typename std::vector<Shape>::iterator;
                using Primitive = std::conditional_t<line, CGAL::AABB_segment_primitive_3<K, Iterator>, CGAL::AABB_triangle_primitive_3<K, Iterator>>;
                using Tree = CGAL::AABB_tree<CGAL::AABB_traits_3<K, Primitive>>;
                std::vector<Shape> shapes;
                shapes.reserve(all.size());
                for (const auto &patch : all)
                {
                    auto point = [&](int j)
                    { return Point(patch[3 * j], patch[3 * j + 1], patch[3 * j + 2]); };
                    if constexpr (line)
                        shapes.emplace_back(point(0), point(1));
                    else
                        shapes.emplace_back(point(0), point(1), point(2));
                }
                if (shapes.empty())
                    return;
                Tree tree(shapes.begin(), shapes.end());
                tree.build();
                tree.accelerate_distance_queries();
                const auto &ready = tree;
                OMP::ForSetupRows(0, index(points.size()), [&](index i)
                                  {
                    const auto &p=points[i];
                    const auto hit=ready.closest_point_and_primitive(Point(p[0],p[1],p[2]));
                    const auto id=globalIds[size_t(hit.second-shapes.begin())];
                    auto &dst=result.owned[i];
                    dst.source=id[0];dst.piece=id[1];
                    dst.displacement=p-tPoint{hit.first.x(),hit.first.y(),hit.first.z()};
                    dst.distance=dst.displacement.norm(); });
            }
        };

        void ReplicatedSearch(const MPIInfo &control, std::vector<ReplicatedWall> &walls, int waves)
        {
            Setup::GatherRound round(control, walls.size(), 2);
            for (auto &wall : walls)
                round.PostCounts(wall.mpi, wall.counts);
            round.Wait();
            MPI::LocalStage(control, [&]
                            { for (auto &wall : walls) wall.Prepare(); });
            for (auto &wall : walls)
            {
                round.Post(wall.mpi, wall.globalIds, DNDS_MPI_INDEX, wall.idCounts, wall.idOffsets);
                round.Post(wall.mpi, wall.all, MPI_DOUBLE, wall.counts, wall.offsets);
            }
            round.Wait();
            for (int wave = 0; wave < waves; ++wave)
                MPI::LocalStage(control, [&]
                                {
                    for (auto &wall : walls)
                        if (wall.mpi.rank % wall.waves == wave)
                        {
                            if (wall.source.vertices == 2)
                                wall.Search<true>();
                            else
                                wall.Search<false>();
                        } });
        }

        struct Wall : Setup::MeshMember
        {
            const WallDistanceBatch::Input &input;
            EntitySpace nodes;
            R::VersionStamp stamp;
            std::optional<MeshReadAccess> retained;
            WallSelection selection;
            std::vector<index> wallNodes;
            std::vector<tPoint> points;
            NodalWallResult raw;
            std::shared_ptr<UnstructuredMeshState> next;

            explicit Wall(const WallDistanceBatch::Input &input)
                : MeshMember(input.mesh.getMPI()), input(input), nodes(input.mesh.Entities(EntityKind::Node)),
                  stamp(input.mesh.versions.Stamp()) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                const auto &options = input.options;
                const auto &backend = options.search.backend;
                DNDS_check_throw_info((options.method == 0 || options.method == 20 || options.method == 1) &&
                                          options.subdivide_quad >= 0 && std::isfinite(options.minWallDist) && options.minWallDist >= 0 &&
                                          options.wallDistExecution >= 0,
                                      "invalid wall distance options");
                DNDS_check_throw_info(backend == "automatic" || backend == "legacyReplicated" || backend == "pointQuery" ||
                                          backend == "distributedBVH",
                                      "invalid wall search backend");
                std::ostringstream out;
                out << input.mesh.getDim() << '/' << nodes.ChecksCollectivePreflight() << '/' << options.method << '/'
                    << options.subdivide_quad << '/' << options.wallDistExecution << '/' << backend << '/'
                    << std::hexfloat << options.minWallDist;
                return out.str();
            }

            void Capture()
            {
                auto &mesh = input.mesh;
                DNDS_check_throw_info(mesh.versions.CanMutate(), "wall distance requires a distinct writable mesh per slot");
                auto requirements = mesh.CurrentNativeRequirements();
                requirements.faces = true;
                retained.emplace(mesh.AcquireRead(requirements));
                const auto view = retained->HostView();
                const auto &options = input.options;
                const bool useSegments = view.Dimension() == 2 && options.method == 1;
                const int vertices = useSegments ? 2 : 3;
                selection = {"numerical", vertices, {}};
                points.resize(size_t(view.NumNode()));
                for (index row = 0; row < view.NumNode(); ++row)
                {
                    points[row] = view.Coord(row);
                    DNDS_check_throw_info(points[row].allFinite(), "nonfinite wall query coordinate");
                }
                // Invoke the rank-local zone predicate in boundary order. The
                // single wall selection is shared by every search backend.
                for (index boundary = 0; boundary < view.NumBnd(); ++boundary)
                {
                    if (!input.isWall(view.GetBndInfo(boundary).zone))
                        continue;
                    const index face = view.BoundaryFaces(boundary)[0];
                    DNDS_check_throw_info(face >= 0 && face < view.NumFaceProc(), "wall boundary face is unavailable");
                    for (auto node : view.BoundaryNodes(boundary))
                    {
                        DNDS_check_throw_info(node >= 0 && node < view.NumNodeProc(), "wall boundary node is unavailable");
                        wallNodes.push_back(node);
                    }
                    const auto id = mesh.OriginalEntityId(EntityKind::Bnd, boundary);
                    const size_t firstPatch = selection.patches.size();
                    auto append = [&]() -> auto &
                    {
                        auto &patch = selection.patches.emplace_back();
                        patch.source = id;
                        patch.piece = index(selection.patches.size() - 1 - firstPatch);
                        return patch.xyz;
                    };
                    tSmallCoords coords;
                    view.GetCoordsOnFace(face, coords);
                    const auto elem = view.GetFaceElement(face);
                    auto quad = Elem::Quadrature{elem, options.subdivide_quad};
                    if (options.method != 1)
                    {
                        // Legacy methods 0 and 20 extrude lines, retain the
                        // first three triangle nodes and split quads on 0–2.
                        const bool line = elem.type == Elem::Line2 || elem.type == Elem::Line3;
                        const bool triangle = elem.type == Elem::Tri3 || elem.type == Elem::Tri6;
                        const bool rectangle = elem.type == Elem::Quad4 || elem.type == Elem::Quad9;
                        DNDS_check_throw_info(line || triangle || rectangle, "unsupported wall distance face element");
                        auto &first = append();
                        first.col(0) = coords.col(0);
                        first.col(1) = coords.col(1);
                        if (line)
                            first.col(2) = coords.col(1) + tPoint{0, 0, 1};
                        else
                            first.col(2) = coords.col(2);
                        if (rectangle)
                        {
                            auto &second = append();
                            second.col(0) = coords.col(0);
                            second.col(1) = coords.col(2);
                            second.col(2) = coords.col(3);
                        }
                        continue;
                    }
                    DNDS_check_throw_info(quad.GetNumPoints() > 0, "unsupported wall quadrature order");
                    std::vector<tPoint> physical;
                    physical.reserve(quad.GetNumPoints());
                    real value = 0;
                    quad.Integration(value, [&](auto &increment, int, const tPoint &, const Elem::tD01Nj &basis)
                                     {
                        increment = 0;
                        physical.emplace_back(Elem::PPhysicsCoordD01Nj(coords, basis)); });
                    for (const auto &patch : Elem::GetQuadPatches(quad))
                    {
                        DNDS_check_throw_info(!useSegments || patch[2] == 0, "planar wall requires a line patch");
                        auto &xyz = append();
                        for (int i = 0; i < vertices; ++i)
                        {
                            const int code = patch[i];
                            DNDS_check_throw_info(code != 0, "missing wall patch vertex");
                            xyz.col(i) = code > 0 ? tPoint(coords.col(code - 1)) : physical.at(-code - 1);
                        }
                    }
                }
                OMP::ForSetupRows(0, index(selection.patches.size()), [&](index i)
                                  {
                    const auto &xyz = selection.patches[i].xyz;
                    const auto side = xyz.col(1) - xyz.col(0);
                    const real measure = useSegments ? side.squaredNorm() : side.cross(xyz.col(2) - xyz.col(0)).squaredNorm();
                    DNDS_check_throw_info(xyz.allFinite() && measure > 0, "wall search patch is nonfinite or degenerate"); });
            }

            DNDS_LOCAL_OPERATOR void Mark(R::Array<uint8_t>::WriteLease &owned, R::Array<uint8_t>::WriteLease &ghost,
                                          index &local, index &remote) const
            {
                // Several selected boundaries may name the same node.
                for (const auto node : wallNodes)
                    if (node < nodes.NumOwned())
                        owned.View()(local + node, 0) = 1;
                    else
                        ghost.View()(remote + node - nodes.NumOwned(), 0) = 1;
                local += nodes.NumOwned();
                remote += nodes.NumGhost();
            }

            DNDS_LOCAL_OPERATOR void Encode(const R::Array<uint8_t>::ReadLease &selected,
                                            R::Array<real>::WriteLease &output, index &first) const
            {
                DNDS_check_throw_info(raw.owned.size() == size_t(nodes.NumOwned()), "nodal wall search result size mismatch");
                const auto &options = input.options;
                real minimum = veryLargeReal;
                for (index i = 0; i < nodes.NumOwned(); ++i)
                {
                    tPointMap wall(output.BorrowData(first + i));
                    const auto &hit = raw.owned[i];
                    if (selected.View()(first + i, 0))
                        wall.setZero();
                    else if (!hit.Available())
                        wall = tPoint{std::pow(veryLargeReal, 0.25), 0, 0};
                    else
                    {
                        minimum = std::min(minimum, hit.distance);
                        wall = std::max(options.minWallDist, hit.distance) * hit.displacement.stableNormalized();
                    }
                }
                first += nodes.NumOwned();
                if (options.verbose >= 1 && !mpi.rank)
                    log() << "Nodal wall search " << options.search.backend << std::endl;
                if (options.verbose >= 2)
                    log() << fmt::format("[{}] MinDist: ", mpi.rank) << minimum << std::endl;
            }
        };

        R::Array<uint8_t> MarkWallNodes(const Setup::MeshGroup<Wall> &batch, const R::RowTransferPlan &route)
        {
            R::Array<uint8_t> selected, remote;
            MPI::LocalStage(batch.control, [&]
                            {
                selected = R::Array<uint8_t>(R::RowLayout::Dense(route.SourceRows(), 1));
                remote = R::Array<uint8_t>(R::RowLayout::Dense(route.DestinationRows(), 1));
                auto a = selected.Write(), b = remote.Write();
                OMP::ForSetupRows(0, selected.RowCount(), [&](index i) { a.View()(i, 0) = 0; });
                OMP::ForSetupRows(0, remote.RowCount(), [&](index i) { b.View()(i, 0) = 0; });
                index owned = 0, ghost = 0;
                for (const Wall &wall : batch.members)
                    wall.Mark(a, b, owned, ghost);
                DNDS_check_throw_info(owned == route.SourceRows() && ghost == route.DestinationRows(), "wall mark route mismatch"); });
            R::PayloadPlan reverse(route.Reverse(), remote.Layout(), selected.Layout(), R::ElementSchema::Arithmetic<uint8_t>());
            reverse.Bind(remote, selected, R::Reducer::Builtin<uint8_t>(R::Reduction::BitOr),
                         R::TransferTransport::Direct, {R::TransferMode::Transient})
                .Begin()
                .Wait();
            return selected;
        }

        R::Array<real> Slice(const R::Array<real> &rows, index &first, index count)
        {
            const auto start = first;
            first += count;
            if (count == index(rows.RowCount()))
                return R::Array<real>::FromStorage(R::RowLayout::Dense(count, 3), rows.Storage());
            R::Array<real> result(R::RowLayout::Dense(count, 3));
            if (count)
            {
                const auto read = rows.Read();
                auto write = result.Write();
                OMP::ForSetupRows(0, count, [&](index i)
                                  { std::copy_n(read.BorrowData(start + i), 3, write.BorrowData(i)); });
            }
            return result;
        }
    }

    void WallDistanceBatch::Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                  const std::vector<std::optional<Input>> &inputs)
    {
        DNDS_check_throw_info(control, "wall distance requires a control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Wall> batch(mpi, control, inputs);
        std::vector<Setup::EntityHaloBatch::Space> nodes;
        std::vector<ReplicatedWall> replicas;
        std::vector<std::optional<WallSearchDetail::DistributedSource>> trees;
        std::array<std::vector<std::optional<WallSearchDetail::PointSource>>, 2> queries;
        enum
        {
            AnyWall,
            ReplicatedWaves,
            BVH,
            Points2,
            Points3,
            NumNeeds
        };
        std::array<int, NumNeeds> needs{};
        MPI::LocalStage(mpi, [&]
                        {
            nodes.resize(inputs.size());
            trees.resize(inputs.size());
            for (auto &group : queries) group.resize(inputs.size());
            for (Wall &wall : batch.members)
            {
                wall.Capture();
                nodes[wall.slot] = {std::cref(wall.nodes), wall.mpi.comm};
                needs[AnyWall] = 1;
                const auto &options = wall.input.options;
                if (options.search.backend == "distributedBVH")
                {
                    needs[BVH] = 1;
                    trees[wall.slot].emplace(WallSearchDetail::DistributedSource{
                        wall.mpi, wall.selection, wall.points, options.search, options.wallDistExecution});
                }
                else if (options.search.backend == "pointQuery")
                {
                    const int dim = wall.selection.vertices;
                    needs[dim == 2 ? Points2 : Points3] = 1;
                    queries[dim-2][wall.slot].emplace(WallSearchDetail::PointSource{
                        wall.mpi, wall.selection, wall.points, options.wallDistExecution});
                }
                else
                {
                    auto &entry = replicas.emplace_back(wall.mpi, wall.selection, wall.points, wall.raw, options.wallDistExecution);
                    needs[ReplicatedWaves] = std::max(needs[ReplicatedWaves], entry.waves);
                }
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needs, mpi.comm);
        if (!needs[AnyWall])
            return;
        const auto route = Setup::EntityHaloBatch::Compile(control, nodes);
        const auto selected = MarkWallNodes(batch, route);
        if (needs[ReplicatedWaves])
        {
            ReplicatedSearch(mpi, replicas, needs[ReplicatedWaves]);
            replicas.clear();
        }
        for (int dim : {2, 3})
            if (needs[dim == 2 ? Points2 : Points3])
            {
                WallSearchCounters counters;
                auto values = WallSearchDetail::PointQueryBatch(control, dim, queries[dim - 2], counters);
                for (Wall &wall : batch.members)
                    if (queries[dim - 2][wall.slot])
                        wall.raw = std::move(values[wall.slot]);
            }
        if (needs[BVH])
        {
            WallSearchCounters joint;
            auto values = WallSearchDetail::DistributedBatch(control, trees, joint);
            for (Wall &wall : batch.members)
                if (trees[wall.slot])
                    wall.raw = std::move(values[wall.slot]);
        }

        R::Array<real> vectors;
        MPI::LocalStage(mpi, [&]
                        {
            vectors = R::Array<real>(R::RowLayout::Dense(route.SourceRows(), 3));
            auto output = vectors.Write();
            const auto marks = selected.Read();
            index row = 0;
            for (const Wall &wall : batch.members)
                wall.Encode(marks, output, row); });
        const auto ghosts = Setup::Transfer(route, vectors);

        // Prepare and validate every publication before advancing any epoch.
        MPI::LocalStage(mpi, [&]
                        {
            index owned = 0, ghost = 0;
            for (Wall &wall : batch.members)
            {
                auto &mesh = wall.input.mesh;
                auto candidate = mesh.CurrentNativeState()->WithWallDistance(
                    {Slice(vectors, owned, wall.nodes.NumOwned()), Slice(ghosts, ghost, wall.nodes.NumGhost())});
                wall.retained.reset();
                wall.next = MeshEdit::PrepareGeometry(mesh, candidate, wall.stamp);
            } }, "another rank rejected nodal wall vectors");
        for (Wall &wall : batch.members)
            MeshEdit::CommitGeometry(wall.input.mesh, std::move(wall.next),
                                     R::Change::Values | R::Change::Interface | R::Change::Allocation);
    }

    void UnstructuredMesh::BuildNodeWallDist(const std::function<bool(Geom::t_index)> &fBndIsWall, WallDistOptions options)
    {
        std::vector<std::optional<WallDistanceBatch::Input>> inputs;
        MPI::LocalStage(mpi, [&]
                        { inputs.emplace_back(WallDistanceBatch::Input{*this, std::cref(fBndIsWall), std::move(options)}); });
        const auto communication = PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        WallDistanceBatch::Build(R::CommunicationContext::Duplicate(mpi.comm, checks), inputs);
    }

    namespace WallSearchDetail
    {
        std::vector<NodalWallResult> ReplicatedBatch(const Context &communication,
                                                     const std::vector<std::optional<PointSource>> &sources)
        {
            const MPIInfo mpi(communication->Communicator());
            std::vector<NodalWallResult> results;
            std::vector<ReplicatedWall> walls;
            int waves = 0;
            communication->LocalStage([&]
                                      {
                results.resize(sources.size());
                for (size_t i = 0; i < sources.size(); ++i)
                    if (const auto &s = sources[i])
                    {
                        const auto &wall = walls.emplace_back(s->mpi, s->wall, s->points, results[i], s->concurrency);
                        waves = std::max(waves, wall.waves);
                    } });
            ReplicatedSearch(mpi, walls, MPI::AllreduceValue<MPI::Reduction::Max>(waves, mpi.comm));
            return results;
        }

        NodalWallResult Replicated(const Context &communication, const WallSelection &source,
                                   const std::vector<tPoint> &points, int execution)
        {
            auto results = ReplicatedBatch(communication, {PointSource{MPIInfo(communication->Communicator()), source, points, execution}});
            return std::move(results.front());
        }
    }
}
