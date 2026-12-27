#include "CFV/Plans/WallDistanceSamples.hpp"
#include "CFV/Detail/CellSmoothScale.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "Geom/Geometry/WallPointBatch.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <map>
#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <limits>
#include <unordered_map>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace Detail
    {
        struct WallDistanceData
        {
            ssp<Geom::UnstructuredMesh> mesh;
            R::VersionStamp stamp;
            std::function<void()> validateCartesian;
            void Validate() const
            {
                if (validateCartesian)
                    validateCartesian();
                else
                    stamp.Validate();
            }
            int intOrder;
            real localMinimumCellCenter = std::numeric_limits<real>::infinity();
            real localMinimumFirstLayer = std::numeric_limits<real>::infinity();
            std::vector<Geom::WallSearchCounters> searchCounters;
            real maximumSearchSeconds = 0;
            real maximumSearchError = 0, maximumRepresentationError = 0;
            R::Array<real> cells, faces, mean;
            QuadratureLayout cellLayout, faceLayout;
            std::optional<R::Array<WallCellDistance>> firstLayerCells;
        };
    }
    namespace
    {
        Geom::MeshReadRequirements Requirements()
        {
            auto requirements = Geom::MeshReadRequirements::CellFlux();
            requirements.wallDistance = true;
            return requirements;
        }

        namespace S = Geom::Setup;

        struct WallNode
        {
            Geom::tPoint point;
            real radius, distance = 0;
            bool done = false;
        };

        template <int dim>
        struct WallCorners
        {
            std::vector<std::array<index, 1 << dim>> cells;
            std::vector<std::array<index, 1 << (dim - 1)>> faces;
        };

        // Site IDs retain cell, face and image ordering across the common
        // physical search and the numerical owner-to-ghost transfer.
        struct PhysicalSites
        {
            Geom::WallSelection roots;
            std::vector<Geom::tPoint> queries;
            std::vector<index> centers, cells, corners, faces;
            std::vector<real> distance;
            index nc = 0, nf = 0;
            size_t images = 0;
        };

        /// A Cartesian wall slot is an independent surface, even for domains
        /// with coincident geometry or identical zone numbers. The numerical
        /// halo already has its active-only owner and ghost permutations.
        struct CartesianWall : S::MeshMember
        {
            const FiniteVolumePlan &plan;
            const WallDistanceOptions &options;
            std::vector<int> zones;
            std::shared_ptr<Detail::WallDistanceData> data = std::make_shared<Detail::WallDistanceData>();
            std::vector<std::array<real, 9>> patches;
            std::vector<uint8_t> firstLayer;
            std::vector<WallCellDistance> marked;
            Geom::WallDistanceSampling::Coverage coverage;
            std::optional<R::Array<real>> owned;
            R::Array<real> ghost;
            S::PartitionOrder order;
            std::tuple<std::vector<S::PartitionColumn<real>>> payloads;

            std::variant<WallCorners<2>, WallCorners<3>> corners;
            std::vector<WallNode> nodes;
            std::vector<Geom::tPoint> images;
            real maximumRadius = 0;
            unsigned height = 0;

            explicit CartesianWall(const Detail::CartesianWallInput &in)
                : MeshMember(MPIInfo(in.plan.Communicator())), plan(in.plan), options(in.options), zones(in.options.wallZones)
            {
                DNDS_check_throw_info(plan.IsCartesian() && plan.Device() == R::Device::Host(), "Cartesian wall preparation requires host geometry");
                DNDS::SortUnique(zones);
            }

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                nlohmann::ordered_json description{plan.Dimension(), options.integrationOrder, options.minimumDistance, zones,
                                                   int(options.firstLayerMethod), bool(options.externalSampling), bool(options.immersedSampling),
                                                   options.retainFirstLayer, options.replaceFirstLayerSamples, options.centerQuadratureSamples};
                if (const auto &source = options.immersedSampling)
                {
                    description.push_back({source->symmetrySide, source->requirePhysicalSurface,
                                           source->imported.name, source->imported.vertices});
                    for (const auto &sphere : source->spheres)
                        description.push_back({sphere.center[0], sphere.center[1], sphere.center[2], sphere.radius});
                }
                return description.dump();
            }

            enum Kind
            {
                Fitted = 1,
                Staircase2 = 2,
                Staircase3 = 3,
                Immersed = 4
            };
            DNDS_LOCAL_OPERATOR Kind Method() const
            {
                if (options.externalSampling)
                    return Fitted;
                if (options.immersedSampling)
                    return Immersed;
                return plan.Dimension() == 2 ? Staircase2 : Staircase3;
            }

            template <int dim>
            DNDS_LOCAL_OPERATOR void PrepareSites(const CartesianFiniteVolumeView<dim> &metric);
            DNDS_LOCAL_OPERATOR void Prepare();
            DNDS_LOCAL_OPERATOR void ConsumeHalo();
            std::optional<PhysicalSites> physical;
            DNDS_LOCAL_OPERATOR void PublishPhysical();
        };

        // Each owned BG site is evaluated against the complete frozen
        // material support of an incident owned leaf. Publish the rows with
        // all other Cartesian halos. Never blend a far sentinel into a sample.
        template <int dim>
        DNDS_LOCAL_OPERATOR void CollectFitted(CartesianWall &member, const CartesianFiniteVolumeView<dim> &metric,
                                               const Geom::Elem::Quadrature &cellRule, const Geom::Elem::Quadrature &faceRule)
        {
            const auto &plan = member.plan;
            const auto &options = member.options;
            const auto &firstLayer = member.firstLayer;
            auto &data = *member.data;
            auto &counts = member.coverage;
            auto &marked = member.marked;
            const auto &mesh = metric.mesh;
            const auto topology = metric.NumericalTopology();
            const auto &numbering = plan.CartesianNumbering();
            const auto materialRead = plan.MeshOwnerFacade().AcquireRead();
            const auto material = materialRead.HostView();
            const index nc = cellRule.GetNumPoints(), nf = faceRule.GetNumPoints();
            member.owned.emplace(R::RowLayout::Dense(mesh.ownedCells, nc + 1));
            const auto sample = [&](index leaf, const auto &x, int kind, bool count)
            {
                Geom::tPoint point = Geom::tPoint::Zero();
                std::copy_n(x.begin(), dim, point.data());
                const auto distance = options.externalSampling->sample(leaf, point);
                if (count)
                {
                    ++counts.total[kind];
                    counts.uncovered[kind] += !distance;
                }
                return distance ? std::max(options.minimumDistance, *distance) : veryLargeReal;
            };
            auto out = member.owned->Write();
            for (index i = 0; i < mesh.ownedCells; ++i)
            {
                const bool active = topology.IsActive(i);
                const auto leaf = numbering.CellToLeaf(i);
                const real center = active ? sample(leaf, mesh.CellCenter(i), 0, true) : veryLargeReal;
                out.View()(i, 0) = center;
                if (active)
                    data.localMinimumCellCenter = std::min(data.localMinimumCellCenter, center);
                real first = center;
                if (active && firstLayer[i])
                {
                    if (options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal)
                    {
                        real maximum = 0;
                        for (unsigned corner = 0; corner < (1u << dim); ++corner)
                        {
                            Geom::Cartesian::Point<dim> reference;
                            for (int axis = 0; axis < dim; ++axis)
                                reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                            const real d = sample(leaf, mesh.CellPoint(i, reference), 0, false);
                            if (d == veryLargeReal)
                            {
                                maximum = 0;
                                break;
                            }
                            maximum = std::max(maximum, d);
                        }
                        if (maximum > 0)
                            first = std::max(options.minimumDistance, .5 * maximum);
                    }
                    data.localMinimumFirstLayer = std::min(data.localMinimumFirstLayer, first);
                    if (options.retainFirstLayer)
                    {
                        DNDS_check_throw_info(first > 0 && first < veryLargeReal, "resolved omega requires covered wall support");
                        marked.push_back({IndexBounds::Cast<LocalIndex>(i, "fitted first-layer cell"), first});
                    }
                    if (options.replaceFirstLayerSamples)
                        out.View()(i, 0) = first;
                }
                for (index q = 0; q < nc; ++q)
                {
                    const auto r = std::get<0>(cellRule.GetQuadraturePointInfo(int(q)));
                    Geom::Cartesian::Point<dim> xi;
                    std::copy_n(r.data(), dim, xi.begin());
                    const real d = active ? sample(leaf, mesh.CellPoint(i, xi), 1, true) : veryLargeReal;
                    out.View()(i, q + 1) = options.centerQuadratureSamples ? center : firstLayer[i] && options.replaceFirstLayerSamples ? first
                                                                                                                                        : d;
                }
            }
            auto faces = data.faces.Write();
            for (index face = 0; face < mesh.localFaces; ++face)
            {
                // The fitted wall index is attached to original owned leaves,
                // including an inactive local parent of a remote fluid cell.
                const auto parents = material.FaceCells(face);
                const auto owned = [&](index row)
                { return row >= 0 && row < numbering.Leaves().NumOwned(); };
                const auto leaf = owned(parents[0]) ? parents[0] : parents[1];
                const auto slot = topology.ActiveParentSlot(face);
                DNDS_check_throw_info(owned(leaf), "no local support for a fitted face");
                for (index q = 0; q < nf; ++q)
                {
                    Geom::Cartesian::Point<dim - 1> xi;
                    const auto r = std::get<0>(faceRule.GetQuadraturePointInfo(int(q)));
                    std::copy_n(r.data(), dim - 1, xi.begin());
                    faces.View()(face * nf + q, 0) = slot < 0 ? 0 : sample(leaf, mesh.FacePointInParent(face, slot, xi), 2, face < mesh.ownedFaces);
                }
            }
        }

        void CartesianWall::ConsumeHalo()
        {
            if (!owned)
                return;
            const index n = plan.NumCell(), local = plan.NumCellProc();
            DNDS_check_throw_info(index(ghost.RowCount()) == local - n, "invalid Cartesian wall halo length");
            if (physical)
            {
                PublishPhysical();
                return;
            }
            const auto remote = ghost.Read();
            if (!options.externalSampling)
            {
                for (index i = n; i < local; ++i)
                    firstLayer[i] = remote.View()(i - n, 0) != 0;
                return;
            }
            const auto self = owned->Read();
            const index nc = owned->Layout().Width() - 1;
            auto cells = data->cells.Write(), means = data->mean.Write();
            for (index i = 0; i < local; ++i)
            {
                const auto row = i < n ? self.View()[i] : remote.View()[i - n];
                means.View()(i, 0) = row[0];
                for (index q = 0; q < nc; ++q)
                    cells.View()(i * nc + q, 0) = row[1 + q];
            }
            if (options.retainFirstLayer)
            {
                data->firstLayerCells.emplace(R::RowLayout::Dense(marked.size(), 1));
                auto write = data->firstLayerCells->Write();
                for (size_t i = 0; i < marked.size(); ++i)
                    write.View()(i, 0) = marked[i];
            }
        }

        // Bounded scratch for the Cartesian sample census. Workers classify
        // disjoint rows and then deduplicate disjoint coordinate shards.
        // Commit IDs in first-occurrence order, independent of the team.
        class ImmersedSampleCensus
        {
            using Key = std::array<real, 3>;
            struct Hash
            {
                size_t operator()(const Key &point) const
                {
                    size_t seed = 0;
                    for (const real x : point)
                        seed ^= std::hash<real>{}(x) + size_t(0x9e3779b9u) + (seed << 6) + (seed >> 2);
                    return seed;
                }
            };
            struct Sample
            {
                Key point;
                size_t hash;
                OptionalRef<index> destination;
                OptionalRef<index> id;
            };
            struct Shard
            {
                std::unordered_map<Key, index, Hash> ids;
                std::vector<size_t> pending;
            };
            std::array<Shard, 64> _shards;
            std::vector<Sample> _samples;
            std::vector<Geom::tPoint> &_points;

        public:
            explicit ImmersedSampleCensus(std::vector<Geom::tPoint> &points) : _points(points) {}

            void Add(size_t slot, const Geom::tPoint &point, index &destination)
            {
                const Key key{point.x(), point.y(), point.z()};
                _samples[slot] = {key, Hash{}(key), std::ref(destination), {}};
            }

            template <class Enumerate>
            void Scan(index rows, index stride, const Enumerate &enumerate)
            {
                const index blockRows = std::max<index>(1, 65536 / stride);
                const bool parallel = OMP::DistributedThreads() > 1;
                for (index first = 0; first < rows; first += std::min(blockRows, rows - first))
                {
                    const index count = std::min(blockRows, rows - first);
                    _samples.clear();
                    _samples.resize(size_t(count * stride));
                    OMP::ForSetupRows(0, count, [&](index row)
                                      { enumerate(first + row, size_t(row * stride)); });
                    if (parallel)
                    {
                        for (auto &shard : _shards)
                            shard.pending.clear();
                        for (size_t i = 0; i < _samples.size(); ++i)
                            if (_samples[i].destination)
                                _shards[_samples[i].hash % _shards.size()].pending.push_back(i);
                        OMP::ForSetupRows(0, index(_shards.size()), [&](index i)
                                          {
                            auto &shard = _shards[size_t(i)];
                            for (const size_t sampleIndex : shard.pending)
                            {
                                auto &sample = _samples[sampleIndex];
                                sample.id.Emplace(shard.ids.try_emplace(sample.point, -1).first->second);
                            } });
                    }
                    for (auto &sample : _samples)
                        if (sample.destination)
                        {
                            if (!parallel)
                                sample.id.Emplace(_shards[sample.hash % _shards.size()].ids.try_emplace(sample.point, -1).first->second);
                            // Node references survive unordered-map rehashing.
                            if (*sample.id < 0)
                            {
                                _points.emplace_back(sample.point[0], sample.point[1], sample.point[2]);
                                *sample.id = index(_points.size() - 1);
                            }
                            *sample.destination = *sample.id;
                        }
                }
            }
        };

        using WallBatch = S::MeshGroup<CartesianWall>;

        // All side tests use local geometry. No halo or search is initiated
        // here, including on owners with no fluid samples.
        template <int dim>
        DNDS_LOCAL_OPERATOR void PreparePhysical(CartesianWall &member, const CartesianFiniteVolumeView<dim> &metric,
                                                 const Geom::Elem::Quadrature &cellRule, const Geom::Elem::Quadrature &faceRule)
        {
            const auto &plan = member.plan;
            const auto &options = member.options;
            const auto &firstLayer = member.firstLayer;
            const auto &rootPatches = member.patches;
            const auto &mpi = member.mpi;
            const auto &source = *options.immersedSampling;
            const auto &mesh = metric.mesh;
            const auto topology = metric.NumericalTopology();
            const auto &numbering = plan.CartesianNumbering();
            const auto materialRead = plan.MeshOwnerFacade().AcquireRead();
            const auto material = materialRead.HostView();
            auto &sites = member.physical.emplace();
            const index nc = sites.nc = cellRule.GetNumPoints(), nf = sites.nf = faceRule.GetNumPoints();
            auto &centers = sites.centers, &cells = sites.cells, &corners = sites.corners, &faces = sites.faces;
            auto &roots = sites.roots;
            roots = {"selected Cartesian root walls", dim, {}};
            std::vector<Geom::tPoint> points;
            DNDS_check_throw_info(source.search.backend == "distributedBVH" && source.imported.vertices == dim,
                                  "physical wall sampling requires a matching distributed BVH");
            DNDS_check_throw_info(source.fluid && options.minimumDistance > 0,
                                  "immersed wall sampling needs a side predicate and positive floor");
            DNDS_check_throw_info(source.symmetrySide >= -1 && source.symmetrySide < 2 * dim,
                                  "invalid immersed symmetry side");
            for (const auto &sphere : source.spheres)
                DNDS_check_throw_info(sphere.center.allFinite() && std::isfinite(sphere.radius) && sphere.radius > 0,
                                      "invalid analytical immersed wall");
            DNDS_check_throw_info(std::isfinite(source.localRepresentationError) && source.localRepresentationError >= 0,
                                  "invalid physical wall representation error");
            centers.assign(size_t(mesh.ownedCells), -1);
            cells.assign(size_t(mesh.ownedCells * nc), -1);
            if (options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal)
                corners.assign(size_t(mesh.ownedCells * (1 << dim)), -1);
            faces.assign(size_t(mesh.localFaces * nf), -1);
            for (size_t i = 0; i < rootPatches.size(); ++i)
            {
                auto &patch = roots.patches.emplace_back();
                patch.source = mpi.rank;
                patch.piece = index(i);
                for (int j = 0; j < 3 * dim; ++j)
                    patch.xyz.data()[j] = rootPatches[i][j];
            }
            ImmersedSampleCensus census(points);
            const auto add = [&](size_t slot, index leaf, real h, const auto &point, index &destination)
            {
                Geom::tPoint x = Geom::tPoint::Zero();
                for (int d = 0; d < dim; ++d)
                    x[d] = point[d];
                if (!source.fluid(leaf, x, h))
                    return false;
                census.Add(slot, x, destination);
                return true;
            };
            std::vector<Geom::Cartesian::Point<dim>> cellPoints(static_cast<size_t>(nc));
            std::vector<Geom::Cartesian::Point<dim - 1>> facePoints(static_cast<size_t>(nf));
            for (index q = 0; q < nc; ++q)
                std::copy_n(std::get<0>(cellRule.GetQuadraturePointInfo(int(q))).data(), dim, cellPoints[q].begin());
            for (index q = 0; q < nf; ++q)
                std::copy_n(std::get<0>(faceRule.GetQuadraturePointInfo(int(q))).data(), dim - 1, facePoints[q].begin());
            const bool useCorners = options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal;
            census.Scan(mesh.ownedCells, 1 + nc + (useCorners ? (1 << dim) : 0), [&](index cell, size_t site)
                        {
                    if (!topology.IsActive(cell)) return;
                    const index leaf = numbering.CellToLeaf(cell);
                    const real h = mesh.CellSide(cell);
                    const bool activeCenter = add(site, leaf, h, mesh.CellCenter(cell), centers[cell]);
                    DNDS_check_throw_info(activeCenter, "active IBM center is not on the fluid side");
                    for (index q = 0; q < nc; ++q)
                        add(site + 1 + q, leaf, h, mesh.CellPoint(cell, cellPoints[q]), cells[cell * nc + q]);
                    if (useCorners && firstLayer[cell])
                        for (unsigned corner = 0; corner < (1u << dim); ++corner)
                        {
                            Geom::Cartesian::Point<dim> xi;
                            for (int d = 0; d < dim; ++d) xi[d] = (corner >> d) & 1u ? 1 : -1;
                            add(site + 1 + nc + corner, leaf, h, mesh.CellPoint(cell, xi), corners[cell * (1 << dim) + corner]);
                        } });
            census.Scan(mesh.localFaces, nf, [&](index face, size_t site)
                        {
                    const int slot = topology.ActiveParentSlot(face);
                    if (slot < 0) return;
                    const auto parents = material.FaceCells(face);
                    const auto owned = [&](index leaf) { return leaf >= 0 && leaf < numbering.Leaves().NumOwned(); };
                    const int materialSlot = owned(parents[0]) ? 0 : 1;
                    const auto leaf = parents[materialSlot];
                    DNDS_check_throw_info(owned(leaf), "IBM face has no owned material support");
                    const real h = 2 * material.CellMap(leaf, Geom::tPoint::Zero()).derivative.col(0).norm();
                    for (index q = 0; q < nf; ++q)
                        add(site + q, leaf, h, mesh.FacePointInParent(face, materialSlot, facePoints[q]), faces[face * nf + q]); });
            auto &images = member.images;
            images.push_back(Geom::tPoint::Zero());
            for (int axis = 0; axis < dim; ++axis)
                if (mesh.periodic.Mask() & (1u << axis))
                {
                    const auto original = images;
                    for (const auto &image : original)
                        for (int sign : {-1, 1})
                        {
                            auto shifted = image;
                            for (int d = 0; d < dim; ++d)
                                shifted[d] += sign * mesh.root.side * mesh.root.axes[d][axis];
                            images.push_back(shifted);
                        }
                }
            sites.images = images.size();
            auto &queries = sites.queries;
            const auto rows = IndexBounds::Multiply<size_t>(points.size(), images.size(), "immersed wall sampling images");
            queries.resize(rows);
            OMP::ForSetupRows(0, index(points.size()), [&](index i)
                              {
                    for (size_t image = 0; image < images.size(); ++image)
                        queries[size_t(i) * images.size() + image] = points[size_t(i)] + images[image]; });
        }

        DNDS_LOCAL_OPERATOR real ResolvePhysical(CartesianWall &member, const std::vector<Geom::NodalWallResult> &found,
                                                 size_t count)
        {
            const auto &options = member.options;
            const auto &source = *options.immersedSampling;
            const auto &firstLayer = member.firstLayer;
            auto &data = *member.data;
            auto &sites = *member.physical;
            auto &distance = sites.distance;
            const auto &centers = sites.centers, &cells = sites.cells, &corners = sites.corners;
            const auto nc = sites.nc;
            const size_t pointCount = sites.queries.size() / sites.images;
            data.searchCounters.resize(2);
            for (size_t j = 0; j < count; ++j)
                data.searchCounters[j] = found[2 * member.slot + j].counters;
            distance.assign(pointCount, veryLargeReal);
            const index partitions = std::min<index>(OMP::DistributedThreads(), std::max<index>(1, index(pointCount)));
            const size_t stride = pointCount / size_t(partitions), remainder = pointCount % size_t(partitions);
            std::vector<real> maxima(static_cast<size_t>(partitions), 0.);
            OMP::ForSetupRows(0, partitions, [&](index part)
                              {
                const size_t p = size_t(part);
                const size_t begin = p * stride + std::min(p, remainder);
                const size_t end = begin + stride + (p < remainder);
                auto &error = maxima[p];
                for (size_t i = begin; i < end; ++i)
                    for (size_t image = 0; image < sites.images; ++image)
                    {
                        const auto row = i * sites.images + image;
                        for (size_t j = 0; j < count; ++j)
                        {
                            const auto &hit = found[2 * member.slot + j].owned[row];
                            if (hit.Available())
                            {
                                DNDS_check_throw_info(hit.Certified(), "uncertified represented wall distance");
                                error = std::max(error, hit.absoluteError);
                                distance[i] = std::min(distance[i], hit.distance);
                            }
                        }
                        for (const auto &sphere : source.spheres)
                            distance[i] = std::min(distance[i], std::abs((sites.queries[row] - sphere.center).norm() - sphere.radius));
                    } });
            member.owned.emplace(R::RowLayout::Dense(member.plan.NumCell(), nc + 2));
            auto out = member.owned->Write();
            for (index cell = 0; cell < member.plan.NumCell(); ++cell)
            {
                if (centers[cell] < 0)
                {
                    for (index q = 0; q < nc + 2; ++q)
                        out.View()(cell, q) = veryLargeReal;
                    continue;
                }
                const real raw = distance[size_t(centers[cell])];
                const real center = std::max(options.minimumDistance, raw);
                data.localMinimumCellCenter = std::min(data.localMinimumCellCenter, raw);
                real first = center;
                if (firstLayer[cell])
                {
                    if (options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal)
                    {
                        real maximum = 0;
                        for (int k = 0; k < (1 << member.plan.Dimension()); ++k)
                        {
                            const auto id = corners[cell * (1 << member.plan.Dimension()) + k];
                            if (id >= 0)
                                maximum = std::max(maximum, distance[size_t(id)]);
                        }
                        if (maximum > 0)
                            first = std::max(options.minimumDistance, .5 * maximum);
                    }
                    data.localMinimumFirstLayer = std::min(data.localMinimumFirstLayer, first);
                    if (options.retainFirstLayer)
                    {
                        DNDS_check_throw_info(first > 0 && first < veryLargeReal, "resolved omega needs a covered first-layer wall");
                        member.marked.push_back({IndexBounds::Cast<LocalIndex>(cell, "immersed first-layer cell"), first});
                    }
                }
                out.View()(cell, 0) = firstLayer[cell] && options.replaceFirstLayerSamples ? first : center;
                out.View()(cell, 1) = center;
                for (index q = 0; q < nc; ++q)
                {
                    const auto id = cells[cell * nc + q];
                    const real sample = id < 0 ? center : std::max(options.minimumDistance, distance[size_t(id)]);
                    out.View()(cell, q + 2) = options.centerQuadratureSamples ? center : firstLayer[cell] && options.replaceFirstLayerSamples ? first
                                                                                                                                              : sample;
                }
            }
            member.order.Assign(member.plan.HaloRoute());
            std::get<0>(member.payloads).push_back(member.order.Column(*member.owned, member.ghost));
            return *std::max_element(maxima.begin(), maxima.end());
        }

        // Keep a slot pair for each mesh. Equal imported/root selections
        // can share a search only when every member reports exact equality.
        void SearchPhysical(WallBatch &batch)
        {
            namespace W = Geom::WallSearchDetail;
            const auto &control = batch.control;
            std::vector<std::optional<W::DistributedSource>> inputs;
            std::vector<index> counts;
            std::vector<real> maxima;
            MPI::LocalStage(control, [&]
                            {
                const size_t n = batch.slots.size();
                counts.resize(CheckedSize::Multiply(n, size_t(3)));
                maxima.resize(counts.size());
                inputs.resize(CheckedSize::Multiply(n, size_t(2)));
                for (const CartesianWall &member : batch.members)
                    if (const auto &sites = member.physical)
                    {
                        const auto &source = *member.options.immersedSampling;
                        const auto k = 3 * member.slot;
                        counts[k] = !source.imported.patches.empty();
                        counts[k+1] = !sites->roots.patches.empty();
                        counts[k+2] = !W::SamePatches(source.imported, sites->roots);
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<index>{counts.data(), counts.size()}, control.comm);
            MPI::LocalStage(control, [&]
                            {
                for (const CartesianWall &member : batch.members)
                    if (const auto &sites = member.physical)
                    {
                        const auto &source = *member.options.immersedSampling;
                        const auto k = 3 * member.slot;
                        const bool physical = counts[k] || !source.spheres.empty();
                        DNDS_check_throw_info(!source.requirePhysicalSurface || physical, "selected resolved IBM wall has no physical primitives");
                        DNDS_check_throw_info(member.options.wallZones.empty() || physical || counts[k+1],
                                              "selected resolved wall zones contain no physical wall primitives");
                        const auto bind = [&](size_t row, const Geom::WallSelection &selection)
                        {
                            inputs[row].emplace(W::DistributedSource{member.mpi, selection, sites->queries, source.search, 0, 2048});
                        };
                        bind(2 * member.slot, source.imported);
                        if (counts[k+2]) bind(2 * member.slot + 1, sites->roots);
                    } });
            Geom::WallSearchCounters joint;
            const auto start = MPI_Wtime();
            auto found = W::DistributedBatch(batch.Context(), inputs, joint);
            const real elapsed = MPI_Wtime() - start;
            MPI::LocalStage(control, [&]
                            {
                for (CartesianWall &member : batch.members)
                    if (member.physical)
                    {
                        const auto k = 3 * member.slot;
                        auto &stats = found[2 * member.slot].counters;
                        stats.rounds = std::exchange(joint.rounds, 0);
                        stats.controlBytes = std::exchange(joint.controlBytes, 0);
                        maxima[k] = ResolvePhysical(member, found, 1 + counts[k+2]);
                        maxima[k+1] = member.options.immersedSampling->localRepresentationError;
                        maxima[k+2] = elapsed;
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{maxima.data(), maxima.size()}, control.comm);
            for (CartesianWall &member : batch.members)
                if (member.physical)
                {
                    const auto k = 3 * member.slot;
                    member.data->maximumSearchError = maxima[k];
                    member.data->maximumRepresentationError = maxima[k + 1];
                    member.data->maximumSearchSeconds = maxima[k + 2];
                }
        }

        void CartesianWall::PublishPhysical()
        {
            const auto read = plan.AcquireRead();
            read.VisitTyped([&](const auto &metric)
                            {
                if constexpr (!std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
                {
                    const auto &mesh = metric.mesh;
                    const auto topology = metric.NumericalTopology();
                    const auto nc = physical->nc, nf = physical->nf;
                const auto own = owned->Read(), imported = ghost.Read();
                const auto ownedRows = own.View(), ghostRows = imported.View();
                const auto row = [&](index cell) { return cell < mesh.ownedCells ? ownedRows[cell] : ghostRows[cell - mesh.ownedCells]; };
                auto cellOut = data->cells.Write(), faceOut = data->faces.Write(), meanOut = data->mean.Write();
                const auto cellRows = cellOut.View(), faceRows = faceOut.View(), meanRows = meanOut.View();
                OMP::ForSetupRows(0, mesh.localCells, [&](index cell)
                                  {
                    const auto values = row(cell);
                    meanRows(cell, 0) = values[0];
                    for (index q = 0; q < nc; ++q) cellRows(cell * nc + q, 0) = values[q + 2];
                });
                OMP::ForSetupRows(0, mesh.localFaces, [&](index face)
                                  {
                    const auto parents = topology.FaceCells(face);
                    const int slot = topology.ActiveParentSlot(face);
                    real scale = 0;
                    if (slot >= 0)
                    {
                        scale = row(parents[slot])[1];
                        if (parents[1 - slot] != UnInitIndex) scale = .5 * (scale + row(parents[1 - slot])[1]);
                    }
                    for (index q = 0; q < nf; ++q)
                    {
                        const auto id = physical->faces[face * nf + q];
                        faceRows(face * nf + q, 0) = slot < 0 ? 0 : options.centerQuadratureSamples || id < 0 ? scale :
                            std::max(options.minimumDistance, physical->distance[size_t(id)]);
                    }
                });
                if (options.retainFirstLayer)
                {
                    data->firstLayerCells.emplace(R::RowLayout::Dense(marked.size(), 1));
                    auto write = data->firstLayerCells->Write();
                    for (size_t i = 0; i < marked.size(); ++i) write.View()(i, 0) = marked[i];
                }
                } });
            physical.reset();
        }

        template <int dim>
        void CartesianWall::PrepareSites(const CartesianFiniteVolumeView<dim> &metric)
        {
            const auto &mesh = metric.mesh;
            const auto topology = metric.NumericalTopology();
            firstLayer.resize(size_t(mesh.localCells));
            DNDS_check_throw_info(options.integrationOrder >= 1 && options.integrationOrder <= Geom::Elem::INT_ORDER_MAX &&
                                      std::isfinite(options.minimumDistance) && options.minimumDistance >= 0,
                                  "invalid Cartesian wall sampling options");
            DNDS_check_throw_info(!(options.externalSampling && options.immersedSampling), "incompatible Cartesian wall sampling sources");
            DNDS_check_throw_info(!options.immersedSampling ||
                                      (options.immersedSampling->symmetrySide >= -1 && options.immersedSampling->symmetrySide < 2 * dim),
                                  "invalid immersed symmetry side");
            for (index cell = 0; cell < mesh.ownedCells; ++cell)
            {
                if (options.immersedSampling && !topology.IsActive(cell))
                    continue;
                for (index slot = 0; slot < topology.FaceCount(cell); ++slot)
                {
                    const auto incidence = topology.FaceInfo(cell, slot);
                    if (incidence.neighbor != UnInitIndex || !std::binary_search(zones.begin(), zones.end(), incidence.zone))
                        continue;
                    const auto rawParents = mesh.FaceCells(incidence.face);
                    const bool rootFace = rawParents[0] == UnInitIndex || rawParents[1] == UnInitIndex;
                    if (options.immersedSampling && rootFace && options.immersedSampling->symmetrySide >= 0)
                    {
                        const int side = options.immersedSampling->symmetrySide;
                        const int axis = side / 2;
                        Geom::Cartesian::Point<dim - 1> origin{};
                        const auto p = mesh.FacePointInParent(incidence.face, incidence.back ? 0 : 1, origin);
                        real coordinate = 0, magnitude = std::max(real(1), mesh.root.side);
                        for (int d = 0; d < dim; ++d)
                        {
                            coordinate += (p[d] - mesh.root.origin[d]) * mesh.root.axes[d][axis];
                            magnitude = std::max({magnitude, std::abs(p[d]), std::abs(mesh.root.origin[d])});
                        }
                        const real target = side % 2 ? mesh.root.side : 0;
                        const real tolerance = 256 * std::numeric_limits<real>::epsilon() * magnitude;
                        if (std::abs(coordinate - target) <= tolerance)
                            continue;
                    }
                    firstLayer[size_t(cell)] = 1;
                    if (options.externalSampling || (options.immersedSampling && !rootFace))
                        continue;
                    std::array<Geom::tPoint, 1 << (dim - 1)> corners;
                    for (unsigned corner = 0; corner < corners.size(); ++corner)
                    {
                        Geom::Cartesian::Point<dim - 1> reference;
                        for (int axis = 0; axis < dim - 1; ++axis)
                            reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                        const auto point = mesh.FacePointInParent(incidence.face, incidence.back ? 0 : 1, reference);
                        corners[corner].setZero();
                        for (int axis = 0; axis < dim; ++axis)
                            corners[corner][axis] = point[axis];
                    }
                    const auto append = [&](std::array<int, 3> nodes)
                    {
                        std::array<real, 9> values{};
                        for (int node = 0; node < dim; ++node)
                            for (int axis = 0; axis < 3; ++axis)
                                values[size_t(3 * node + axis)] = corners[size_t(nodes[node])][axis];
                        patches.push_back(values);
                    };
                    if constexpr (dim == 2)
                        append({0, 1, 0});
                    else
                    {
                        append({0, 1, 3});
                        append({0, 3, 2});
                    }
                }
            }
            const auto source = plan.MeshOwnerFacade();
            data->validateCartesian = [source]
            {
                source.VisitSource([](const auto &owner)
                                   {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(owner)>, ssp<Geom::UnstructuredMesh>>)
                        owner.ValidateFor(owner.Mesh()); });
            };
            data->intOrder = options.integrationOrder;
            const Geom::Elem::Quadrature cellRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Quad4 : Geom::Elem::Hex8}, options.integrationOrder);
            const Geom::Elem::Quadrature faceRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, options.integrationOrder);
            const index nc = cellRule.GetNumPoints(), nf = faceRule.GetNumPoints();
            data->cellLayout = QuadratureLayout::Uniform(mesh.localCells, nc);
            data->faceLayout = QuadratureLayout::Uniform(mesh.localFaces, nf);
            data->cells = R::Array<real>(R::RowLayout::Dense(mesh.localCells * nc, 1));
            data->faces = R::Array<real>(R::RowLayout::Dense(mesh.localFaces * nf, 1));
            data->mean = R::Array<real>(R::RowLayout::Dense(mesh.localCells, 1));
            data->cells.SetName("CFV/wallDistance/cellQuadrature", DNDS_ALLOCATION_SITE());
            data->faces.SetName("CFV/wallDistance/faceQuadrature", DNDS_ALLOCATION_SITE());
            data->mean.SetName("CFV/wallDistance/cellMean", DNDS_ALLOCATION_SITE());
            if (options.externalSampling)
                CollectFitted(*this, metric, cellRule, faceRule);
            else if (options.immersedSampling)
                PreparePhysical(*this, metric, cellRule, faceRule);
            else if (options.replaceFirstLayerSamples)
            {
                // Only a first-layer override affects ghost quadrature values.
                owned.emplace(R::RowLayout::Dense(mesh.ownedCells, 1));
                auto write = owned->Write();
                for (index cell = 0; cell < mesh.ownedCells; ++cell)
                    write.View()(cell, 0) = firstLayer[size_t(cell)];
            }
            if (owned)
            {
                order.Assign(plan.HaloRoute());
                std::get<0>(payloads).push_back(order.Column(*owned, ghost));
            }
        }

        void CartesianWall::Prepare()
        {
            const auto read = plan.AcquireRead();
            read.VisitTyped([&](const auto &metric)
                            {
                if constexpr (!std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
                    PrepareSites(metric); });
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR void PrepareCorners(CartesianWall &member, const CartesianFiniteVolumeView<dim> &metric)
        {
            const auto &mesh = metric.mesh;
            auto &nodes = member.nodes;
            auto &images = member.images;
            auto &maps = member.corners.emplace<WallCorners<dim>>();
            auto &cellNodes = maps.cells;
            auto &faceNodes = maps.faces;
            cellNodes.resize(size_t(mesh.localCells));
            faceNodes.resize(size_t(mesh.localFaces));
            member.height = mesh.height;
            std::map<std::array<real, 3>, index> nodeIds;
            const auto add = [&](const auto &point, real side)
            {
                std::array<real, 3> key{};
                for (int axis = 0; axis < dim; ++axis)
                    key[size_t(axis)] = point[axis];
                const auto [entry, inserted] = nodeIds.emplace(key, index(nodes.size()));
                if (inserted)
                    nodes.push_back({Geom::tPoint(key[0], key[1], key[2]), side});
                else
                    nodes[size_t(entry->second)].radius = std::min(nodes[size_t(entry->second)].radius, side);
                return entry->second;
            };
            for (index cell = 0; cell < mesh.localCells; ++cell)
                for (unsigned corner = 0; corner < (1u << dim); ++corner)
                {
                    Geom::Cartesian::Point<dim> reference;
                    for (int axis = 0; axis < dim; ++axis)
                        reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                    cellNodes[size_t(cell)][corner] = add(mesh.CellPoint(cell, reference), mesh.CellSide(cell));
                }
            for (index face = 0; face < mesh.localFaces; ++face)
                for (unsigned corner = 0; corner < (1u << (dim - 1)); ++corner)
                {
                    Geom::Cartesian::Point<dim - 1> reference;
                    for (int axis = 0; axis < dim - 1; ++axis)
                        reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                    faceNodes[size_t(face)][corner] = add(mesh.FacePointInParent(face, 0, reference), mesh.FaceSide(face));
                }
            images.emplace_back(Geom::tPoint::Zero());
            for (int axis = 0; axis < dim; ++axis)
                if (mesh.periodic.Mask() & (1u << axis))
                {
                    const auto original = images;
                    for (const auto &image : original)
                        for (int sign : {-1, 1})
                        {
                            Geom::tPoint shifted = image;
                            for (int physical = 0; physical < dim; ++physical)
                                shifted[physical] += sign * mesh.root.side * mesh.root.axes[physical][axis];
                            images.push_back(shifted);
                        }
                }
            const real maximumRadius = std::nextafter(std::sqrt(real(dim)) * mesh.root.side, std::numeric_limits<real>::infinity());
            DNDS_check_throw_info(std::isfinite(maximumRadius), "Cartesian wall search radius is unrepresentable");
            member.maximumRadius = maximumRadius;
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR void InterpolateCorners(CartesianWall &member, const CartesianFiniteVolumeView<dim> &metric)
        {
            const auto &mesh = metric.mesh;
            const auto topology = metric.NumericalTopology();
            const auto &nodes = member.nodes;
            const auto &maps = std::get<WallCorners<dim>>(member.corners);
            const auto &cellNodes = maps.cells;
            const auto &faceNodes = maps.faces;
            const auto &firstLayer = member.firstLayer;
            const auto &options = member.options;
            auto &data = member.data;
            const Geom::Elem::Quadrature cellRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Quad4 : Geom::Elem::Hex8}, options.integrationOrder);
            const Geom::Elem::Quadrature faceRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, options.integrationOrder);
            const index nc = cellRule.GetNumPoints(), nf = faceRule.GetNumPoints();
            auto cells = data->cells.Write(), faces = data->faces.Write(), means = data->mean.Write();
            std::vector<WallCellDistance> marked;
            std::vector<real> centers(size_t(mesh.localCells));
            const auto interpolate = [&](const auto &ids, const auto &reference, int dimension)
            {
                real value = 0;
                for (unsigned corner = 0; corner < ids.size(); ++corner)
                {
                    real weight = 1;
                    for (int axis = 0; axis < dimension; ++axis)
                        weight *= .5 * (1 + ((corner >> axis) & 1u ? 1 : -1) * reference[axis]);
                    value += weight * nodes[size_t(ids[corner])].distance;
                }
                return value;
            };
            for (index cell = 0; cell < mesh.localCells; ++cell)
            {
                const auto &ids = cellNodes[size_t(cell)];
                const real rawCenter = interpolate(ids, Geom::tPoint::Zero(), dim);
                const real center = centers[size_t(cell)] = std::max(options.minimumDistance, rawCenter);
                real first = center;
                if (firstLayer[size_t(cell)] && options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal)
                {
                    first = 0;
                    for (index node : ids)
                        first = std::max(first, .5 * nodes[size_t(node)].distance);
                    first = std::max(options.minimumDistance, first);
                }
                real sum = 0;
                for (index q = 0; q < nc; ++q)
                {
                    real value = options.centerQuadratureSamples ? center : firstLayer[size_t(cell)] && options.replaceFirstLayerSamples ? first
                                                                                                                                         : std::max(options.minimumDistance, interpolate(ids, std::get<0>(cellRule.GetQuadraturePointInfo(int(q))), dim));
                    cells.View()(cell * nc + q, 0) = value;
                    sum += value;
                }
                means.View()(cell, 0) = firstLayer[size_t(cell)] && options.replaceFirstLayerSamples ? first : sum / real(nc);
                if (cell < mesh.ownedCells && topology.IsActive(cell))
                {
                    data->localMinimumCellCenter = std::min(data->localMinimumCellCenter, rawCenter);
                    if (firstLayer[size_t(cell)])
                    {
                        data->localMinimumFirstLayer = std::min(data->localMinimumFirstLayer, first);
                        if (options.retainFirstLayer)
                        {
                            DNDS_check_throw_info(first > 0, "resolved omega requires positive first-layer wall distance");
                            marked.push_back({IndexBounds::Cast<LocalIndex>(cell, "Cartesian first-layer cell"), first});
                        }
                    }
                }
            }
            for (index face = 0; face < mesh.localFaces; ++face)
            {
                const auto parents = mesh.FaceCells(face);
                const int active = topology.ActiveParentSlot(face);
                for (index q = 0; q < nf; ++q)
                {
                    real value = 0;
                    if (active >= 0)
                    {
                        const auto other = parents[1 - active];
                        value = options.centerQuadratureSamples ? (other != UnInitIndex && topology.IsActive(other) ? .5 * (centers[size_t(parents[active])] + centers[size_t(other)]) : centers[size_t(parents[active])]) : std::max(options.minimumDistance, interpolate(faceNodes[size_t(face)], std::get<0>(faceRule.GetQuadraturePointInfo(int(q))), dim - 1));
                    }
                    faces.View()(face * nf + q, 0) = value;
                }
            }
            if (options.retainFirstLayer)
            {
                data->firstLayerCells.emplace(R::RowLayout::Dense(marked.size(), 1));
                auto write = data->firstLayerCells->Write();
                for (index row = 0; row < index(marked.size()); ++row)
                    write.View()(row, 0) = marked[size_t(row)];
            }
        }

        // Duplicate coordinates on a different tree must never compete.
        // Each dimension has one patch publication, then one bounded query
        // round per radius expansion across all unfinished slots.
        template <int dim>
        void SearchCorners(WallBatch &batch)
        {
            const auto &control = batch.control;
            const auto method = dim == 2 ? CartesianWall::Staircase2 : CartesianWall::Staircase3;
            std::vector<std::reference_wrapper<CartesianWall>> members;
            R::Array<real> coordinates;
            std::vector<index> groups;
            MPI::LocalStage(control, [&]
                            {
                size_t count = 0;
                for (CartesianWall &member : batch.members)
                    if (member.Method() == method)
                    {
                        count = CheckedSize::Add(count, member.patches.size());
                        members.emplace_back(member);
                    }
                coordinates = R::Array<real>(R::RowLayout::Dense(count, 3 * dim));
                groups.reserve(count);
                auto writer = coordinates.Write();
                for (CartesianWall &member : members)
                {
                    for (const auto &patch : member.patches)
                    {
                        std::copy_n(patch.data(), 3 * dim, writer.View().Row(index(groups.size())));
                        groups.push_back(index(member.slot));
                    }
                    member.patches.clear();
                    const auto read = member.plan.AcquireRead();
                    read.VisitTyped([&](const auto &metric)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CartesianFiniteVolumeView<dim>>)
                            PrepareCorners(member, metric);
                    });
                } });
            const auto boundary = Geom::BoundaryGeometry::FromOwnedPatchGroups(
                dim, std::move(coordinates), batch.Context(), batch.slots.size(), groups);
            const auto queries = Geom::PreparedBoundaryQueries::Prepare(boundary, batch.Context());
            for (CartesianWall &member : members)
                if (!boundary.Bodies().at(member.slot).primitives)
                    for (auto &node : member.nodes)
                    {
                        node.distance = veryLargeReal;
                        node.done = true;
                    }

            for (unsigned round = 0;; ++round)
            {
                std::vector<Geom::BoundaryNearestQuery> requests;
                std::vector<std::reference_wrapper<WallNode>> owners;
                MPI::LocalStage(control, [&]
                                {
                    for (CartesianWall &member : members)
                        for (auto &node : member.nodes)
                            if (!node.done)
                            {
                                DNDS_check_throw_info(round <= member.height + 2, "Cartesian wall distance expansion exceeded finite tree height");
                                for (const auto &image : member.images)
                                {
                                    requests.push_back({index(member.slot), Geom::ElementsGeometry::GeometryPoint::FromCoordinates(node.point + image),
                                                        std::min(member.maximumRadius, node.radius)});
                                    owners.emplace_back(node);
                                }
                            } });
                if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(!requests.empty()), control.comm))
                    break;
                const auto nearest = queries.NearestWithin(requests);
                MPI::LocalStage(control, [&]
                                {
                    DNDS_check_throw_info(nearest.size() == requests.size(), "incomplete Cartesian wall query result");
                    for (size_t row = 0; row < nearest.size(); ++row)
                        if (nearest[row])
                        {
                            const auto interval = nearest[row]->closest.Distance();
                            const real distance = interval.lower + .5 * (interval.upper - interval.lower);
                            auto &node = owners[row].get();
                            node.distance = node.done ? std::min(node.distance, distance) : distance;
                            node.done = true;
                        }
                    for (CartesianWall &member : members)
                        for (auto &node : member.nodes)
                            if (!node.done)
                            {
                                DNDS_check_throw_info(node.radius < member.maximumRadius, "Cartesian wall search did not cover its selected patch union");
                                node.radius = std::min(member.maximumRadius, 2 * node.radius);
                            } });
            }
            MPI::LocalStage(control, [&]
                            {
                for (CartesianWall &member : members)
                {
                    const auto read = member.plan.AcquireRead();
                    read.VisitTyped([&](const auto &metric)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CartesianFiniteVolumeView<dim>>)
                            InterpolateCorners(member, metric);
                    });
                } });
        }

        void ReportCoverage(WallBatch &batch)
        {
            std::vector<index> counts;
            MPI::LocalStage(batch.control, [&]
                            {
                DNDS_check_throw_info(batch.slots.size() <= INT_MAX / 6, "too many Cartesian wall slots");
                counts.resize(batch.slots.size() * 6);
                for (const CartesianWall &member : batch.members)
                {
                    auto row = counts.data() + 6 * member.slot;
                    std::copy_n(member.coverage.total.data(), 3, row);
                    std::copy_n(member.coverage.uncovered.data(), 3, row + 3);
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, batch.control.comm);
            MPI::LocalStage(batch.control, [&]
                            {
                for (CartesianWall &member : batch.members)
                    if (const auto &source = member.options.externalSampling; source && source->report)
                    {
                        const auto row = counts.data() + 6 * member.slot;
                        std::copy_n(row, 3, member.coverage.total.data());
                        std::copy_n(row + 3, 3, member.coverage.uncovered.data());
                        source->report(member.coverage);
                    } });
        }
    }

    std::vector<std::optional<WallDistanceSamples>> WallDistanceSamples::ConstructCartesianBatch(
        const MPIInfo &control, const std::vector<std::optional<Detail::CartesianWallInput>> &inputs,
        std::shared_ptr<R::CommunicationContext> context)
    {
        WallBatch batch(control, std::move(context), inputs);
        const auto methods = batch.Maxima([](const CartesianWall &member)
                                          { return member.Method(); });
        const auto has = [&](CartesianWall::Kind method)
        { return std::find(methods.begin(), methods.end(), method) != methods.end(); };
        MPI::LocalStage(control, [&]
                        { for (CartesianWall &member : batch.members) member.Prepare(); });
        if (has(CartesianWall::Immersed))
            SearchPhysical(batch);
        auto halo = S::PayloadRound<real>::Submit(batch);
        halo.Wait();
        MPI::LocalStage(control, [&]
                        { for (CartesianWall &member : batch.members) member.ConsumeHalo(); });
        if (has(CartesianWall::Staircase2))
            SearchCorners<2>(batch);
        if (has(CartesianWall::Staircase3))
            SearchCorners<3>(batch);
        if (has(CartesianWall::Fitted))
            ReportCoverage(batch);

        std::vector<std::optional<WallDistanceSamples>> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            for (CartesianWall &member : batch.members)
                result[member.slot].emplace(WallDistanceSamples(std::move(member.data))); });
        return result;
    }

    WallDistanceSamples WallDistanceSamples::ConstructCartesian(const FiniteVolumePlan &geometry, const WallDistanceOptions &options)
    {
        auto result = ConstructCartesianBatch(MPIInfo(geometry.Communicator()), {Detail::CartesianWallInput{geometry, options}},
                                              geometry.Communication());
        return std::move(result.front().value());
    }

    R::ArrayPair<uint8_t> Detail::MarkFirstLayer(Geom::UnstructuredMesh &mesh, const std::function<bool(int)> &isWallZone)
    {
        R::ArrayPair<uint8_t> flags;
        {
            auto access = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = access.HostView();
            flags.owned = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCell(), 1));
            flags.ghost = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCellGhost(), 1));
            auto write = flags.owned.Write();
            const auto marked = write.View<R::FixedRows<1>>();
            for (index iCell = 0; iCell < view.NumCell(); ++iCell)
            {
                const auto faces = view.CellFaces(iCell);
                marked(iCell, 0) = std::any_of(faces.begin(), faces.end(), [&](index iFace)
                                               {
                    const auto zone = view.GetFaceZone(iFace);
                    return Geom::FaceIDIsExternalBC(zone) && isWallZone(zone); });
            }
        }
        return flags;
    }
    R::ArrayPair<uint8_t> WallDistanceSamples::BuildFirstLayerMask(
        Geom::UnstructuredMesh &mesh, std::shared_ptr<R::CommunicationContext> communication,
        const std::function<bool(int)> &isWallZone)
    {
        R::ArrayPair<uint8_t> flags;
        communication->LocalStage([&]
                                  { flags = Detail::MarkFirstLayer(mesh, isWallZone); });
        const auto route = mesh.Entities(Geom::EntityKind::Cell).BuildRowTransferPlan(communication);
        R::PayloadPlan(route, flags.owned.Layout(), flags.ghost.Layout(), R::ElementSchema::For<uint8_t>())
            .Bind(flags.owned, flags.ghost, R::TransferTransport::Direct,
                  {R::TransferMode::Transient, communication})
            .Begin()
            .Wait();
        return flags;
    }
    WallDistanceSamples WallDistanceSamples::Construct(ssp<Geom::UnstructuredMesh> mesh, int intOrder,
                                                       real minimumDistance,
                                                       OptionalRef<const R::ArrayPair<uint8_t>> firstLayer,
                                                       FirstLayerWallDistance method, bool retainFirstLayer, bool replaceSamples,
                                                       bool centerQuadratureSamples, const QuadratureLayout *cellLayout,
                                                       const QuadratureLayout *faceLayout,
                                                       OptionalRef<const WallDistanceSamples> source, OptionalRef<DerivedDataTransfer> transfer, OptionalRef<Detail::ParentColumns> columns)
    {
        const auto build = [&]()
        {
            DNDS_check_throw_info(mesh && intOrder >= 1 && intOrder <= Geom::Elem::INT_ORDER_MAX &&
                                      std::isfinite(minimumDistance) && minimumDistance >= 0,
                                  "invalid wall-distance sampling setup");
            auto read = mesh->AcquireRead(Requirements());
            const auto view = read.HostView();
            std::optional<R::ArrayPair<uint8_t>::ReadLease> firstLayerRead;
            if (firstLayer)
            {
                DNDS_check_throw_info(firstLayer->owned.RowCount() == view.NumCell() &&
                                          firstLayer->ghost.RowCount() == view.NumCellGhost(),
                                      "wall-distance first-layer mask is not aligned to cell rows");
                firstLayerRead.emplace(firstLayer->Read());
            }
            using MaskView = R::PairReadView<uint8_t, R::AccessBoundsChecks, R::FixedRows<1>>;
            const MaskView selected = firstLayerRead ? firstLayerRead->View<R::FixedRows<1>>() : MaskView{};
            auto data = std::make_shared<Detail::WallDistanceData>();
            data->mesh = std::move(mesh);
            data->stamp = data->mesh->versions.Stamp(R::Change::All);
            data->intOrder = intOrder;
            std::vector<size_t> cellSizes(size_t(view.NumCellProc())), faceSizes(size_t(view.NumFaceProc()));
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
                cellSizes[size_t(iCell)] = Geom::Elem::Quadrature(view.GetCellElement(iCell), intOrder).GetNumPoints();
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
                faceSizes[size_t(iFace)] = Geom::Elem::Quadrature(view.GetFaceElement(iFace), intOrder).GetNumPoints();
            const auto prepareLayout = [](const std::vector<size_t> &sizes, const QuadratureLayout *shared, const char *name)
            {
                if (shared)
                    return *shared;
                QuadratureLayout result(R::Array<LocalIndex>(R::RowLayout::Dense(sizes.size() + 1, 1)));
                auto write = result.Write();
                const auto offsets = write.View();
                offsets(0, 0) = 0;
                for (size_t i = 0; i < sizes.size(); ++i)
                    offsets(i + 1, 0) = IndexBounds::Add<LocalIndex>(offsets(i, 0), sizes[i], "wall quadrature prefix");
                result.SetName(name, DNDS_ALLOCATION_SITE());
                return result;
            };
            data->cellLayout = prepareLayout(cellSizes, cellLayout, "CFV/wallDistance/cellOffsets");
            data->faceLayout = prepareLayout(faceSizes, faceLayout, "CFV/wallDistance/faceOffsets");
            const auto cellOffsetsRead = data->cellLayout.Read(), faceOffsetsRead = data->faceLayout.Read();
            const auto cellOffsets = cellOffsetsRead.View(), faceOffsets = faceOffsetsRead.View();
            DNDS_check_throw_info(cellOffsets.RowCount() == view.NumCellProc() + 1 && faceOffsets.RowCount() == view.NumFaceProc() + 1,
                                  "wall sampling prefix must cover the full local parent range");
            data->cells = R::Array<real>(R::RowLayout::Dense(cellOffsets(view.NumCellProc(), 0), 1));
            data->faces = R::Array<real>(R::RowLayout::Dense(faceOffsets(view.NumFaceProc(), 0), 1));
            data->mean = R::Array<real>(R::RowLayout::Dense(view.NumCellProc(), 1));
            data->cells.SetName("CFV/wallDistance/cellQuadrature", DNDS_ALLOCATION_SITE());
            data->faces.SetName("CFV/wallDistance/faceQuadrature", DNDS_ALLOCATION_SITE());
            data->mean.SetName("CFV/wallDistance/cellMean", DNDS_ALLOCATION_SITE());
            auto cellWrite = data->cells.Write(), faceWrite = data->faces.Write(), meanWrite = data->mean.Write();
            const SampledScalarRows<real> cells{cellWrite.View().data, cellOffsets.data, view.NumCellProc(), R::Device::Host()};
            const SampledScalarRows<real> faces{faceWrite.View().data, faceOffsets.data, view.NumFaceProc(), R::Device::Host()};
            const auto mean = meanWrite.View<R::FixedRows<1>>();
            std::vector<WallCellDistance> marked;
            const auto fill = [&](const auto &nodes, Geom::Elem::Element element, auto row, OptionalRef<real> center, OptionalRef<real> firstDistance, bool evaluate = true)
            {
                // At most one element's nodal scratch; reuse the shared reference
                // shape cache rather than caching shape matrices per mesh entity.
                std::array<real, Geom::Elem::CellNumNodeMax> distances{};
                for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                {
                    const real distance = view.NodeWallDist(nodes[iNode]).norm();
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite nodal wall distance");
                    distances[size_t(iNode)] = distance;
                }
                const auto sample = [&](int order, index iPoint)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, iPoint);
                    real distance = 0;
                    for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                        distance += shape(0, iNode) * distances[size_t(iNode)];
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite sampled wall distance");
                    return distance;
                };
                // Order-one volume quadrature uses the same reference center as
                // FiniteVolumePlan::GetCellCent, including higher-order geometry.
                if (center)
                    *center = sample(1, 0);
                const bool uniformVolume = center && centerQuadratureSamples;
                if (firstDistance)
                {
                    const real rawDistance = method == FirstLayerWallDistance::HalfMaxNodal
                                                 ? .5 * *std::max_element(distances.begin(), distances.end())
                                                 : *center;
                    const real distance = std::max(minimumDistance, rawDistance);
                    *firstDistance = distance;
                    if (replaceSamples)
                    {
                        std::fill(row.begin(), row.end(), uniformVolume ? std::max(minimumDistance, *center) : distance);
                        return distance;
                    }
                }
                if (!evaluate)
                    return real(0);
                if (uniformVolume)
                {
                    const real distance = std::max(minimumDistance, *center);
                    std::fill(row.begin(), row.end(), distance);
                    return distance;
                }
                real sum = 0;
                for (index iPoint = 0; iPoint < index(row.size()); ++iPoint)
                {
                    const real distance = center && intOrder == 1 && iPoint == 0 ? *center : sample(intOrder, iPoint);
                    row[iPoint] = std::max(minimumDistance, distance);
                    sum += row[iPoint];
                }
                return std::max(minimumDistance, sum / real(row.size()));
            };
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
            {
                real center = 0, firstDistance = 0;
                const bool replace = firstLayerRead && selected(iCell, 0);
                mean(iCell, 0) = fill(view.CellNodes(iCell), view.GetCellElement(iCell), cells[iCell], std::ref(center), replace ? OptionalRef<real>(firstDistance) : OptionalRef<real>{}, !source || iCell >= view.NumCell());
                if (iCell < view.NumCell())
                {
                    data->localMinimumCellCenter = std::min(data->localMinimumCellCenter, center);
                    if (replace)
                    {
                        data->localMinimumFirstLayer = std::min(data->localMinimumFirstLayer, firstDistance);
                        if (retainFirstLayer)
                        {
                            DNDS_check_throw_info(firstDistance > 0, "resolved cell omega requires positive first-layer wall distance");
                            marked.push_back({IndexBounds::Cast<LocalIndex>(iCell, "CFV first wall-layer cell", data->mesh->mpi.rank), firstDistance});
                        }
                    }
                }
            }
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
            {
                auto row = faces[iFace];
                if (centerQuadratureSamples)
                {
                    const auto parents = view.FaceCells(iFace);
                    const index left = parents[0], right = parents[1];
                    // CellFlux guarantees local parents on all flux faces. Extra
                    // outer ghost faces may have a parent beyond the cell halo.
                    if (left >= 0 && (right >= 0 || right == UnInitIndex))
                    {
                        // Migrated owned cell samples are copied after this local
                        // build. Reconstruct just the center inputs here so faces
                        // never observe their still-unfilled owned payload.
                        const auto center = [&](index cell)
                        {
                            if (!source || cell >= view.NumCell())
                                return cells(cell, 0);
                            real raw = 0, first = 0;
                            const bool replace = firstLayerRead && selected(cell, 0);
                            std::array<real, 1> scratch{};
                            fill(view.CellNodes(cell), view.GetCellElement(cell), SpanView<real>(scratch.data(), 1), std::ref(raw),
                                 replace ? OptionalRef<real>(first) : OptionalRef<real>{}, false);
                            return std::max(minimumDistance, raw);
                        };
                        const real leftCenter = center(left);
                        const real distance = right == UnInitIndex ? leftCenter : .5 * leftCenter + .5 * center(right);
                        std::fill(row.begin(), row.end(), distance);
                        continue;
                    }
                }
                fill(view.FaceNodes(iFace), view.GetFaceElement(iFace), row, {}, {});
            }
            if (retainFirstLayer)
            {
                data->firstLayerCells = R::Array<WallCellDistance>(R::RowLayout::Dense(index(marked.size()), 1));
                data->firstLayerCells->SetName("CFV/wallDistance/firstLayerCells", DNDS_ALLOCATION_SITE());
                auto write = data->firstLayerCells->Write();
                const auto rows = write.View<R::FixedRows<1>>();
                for (index i = 0; i < rows.RowCount(); ++i)
                    rows(i, 0) = marked[i];
            }
            return data;
        };
        std::shared_ptr<Detail::WallDistanceData> data;
        if (columns || !transfer)
            data = build();
        else
            transfer->Cells().Context()->LocalStage([&]
                                                    { data = build(); });
        if (source)
        {
            DNDS_check_throw_info(transfer, "wall migration needs its parent transaction");
            if (columns)
            {
                const auto n = columns->AddChildren<LocalIndex>(source->CellValues(), data->cells, 1, source->CellOffsets(), data->cellLayout);
                columns->Add(source->CellMeans(), data->mean, 1);
                transfer->Record("FV/wallDistance/cellMean", IndexBounds::Multiply<uint64_t>(transfer->Cells().DestinationRows(), sizeof(real), "wall mean bytes"), true);
                transfer->Record("FV/wallDistance/cellSamples", IndexBounds::Multiply<uint64_t>(n, sizeof(real), "wall sample bytes"), true);
                return WallDistanceSamples(std::move(data));
            }
            const auto oldOffsets = source->CellOffsets().To(R::Device::Host());
            const auto read = oldOffsets.Read();
            std::vector<index> prefix(size_t(transfer->Cells().SourceRows()) + 1);
            for (index i = 0; i < index(prefix.size()); ++i)
                prefix[i] = read.View()(i, 0);
            const auto &route = transfer->CellChildren("FV/volumeQ" + std::to_string(intOrder), std::move(prefix));
            route.Copy(source->CellValues(), data->cells, 1);
            transfer->CopyCells(source->CellMeans(), data->mean, 1, "FV/wallDistance/cellMean");
            transfer->Record("FV/wallDistance/cellSamples", IndexBounds::Multiply<uint64_t>(route.DestinationOffsets().back(), sizeof(real), "wall sample bytes"), true);
        }
        return WallDistanceSamples(std::move(data));
    }
    const R::Array<WallCellDistance> &WallDistanceSamples::FirstLayerCells() const
    {
        _data->Validate();
        return _data->firstLayerCells.value();
    }
    real WallDistanceSamples::LocalMinimumCellCenterDistance() const
    {
        _data->Validate();
        return _data->localMinimumCellCenter;
    }
    real WallDistanceSamples::LocalMinimumFirstLayerDistance() const
    {
        _data->Validate();
        return _data->localMinimumFirstLayer;
    }
    const R::Array<real> &WallDistanceSamples::CellValues() const
    {
        _data->Validate();
        return _data->cells;
    }
    const R::Array<real> &WallDistanceSamples::FaceValues() const
    {
        _data->Validate();
        return _data->faces;
    }
    const R::Array<real> &WallDistanceSamples::CellMeans() const
    {
        _data->Validate();
        return _data->mean;
    }
    const R::Array<LocalIndex> &WallDistanceSamples::CellOffsets() const { return _data->cellLayout.Offsets(); }
    const R::Array<LocalIndex> &WallDistanceSamples::FaceOffsets() const { return _data->faceLayout.Offsets(); }
    WallDistanceRead::WallDistanceRead(std::shared_ptr<const Detail::WallDistanceData> data, R::ExecutionContext context)
        : _data(std::move(data)), _mesh(_data->mesh ? std::optional<Geom::MeshReadAccess>(_data->mesh->AcquireRead(Requirements())) : std::nullopt),
          _cells(_data->cells.Read(context)), _faces(_data->faces.Read(context)), _mean(_data->mean.Read(context)),
          _cellOffsets(_data->cellLayout.IsUniform() ? std::nullopt : std::optional(_data->cellLayout.Read(context))),
          _faceOffsets(_data->faceLayout.IsUniform() ? std::nullopt : std::optional(_data->faceLayout.Read(context)))
    {
        // Pin first, then check the cache stamp: mutation cannot race this check.
        _data->Validate();
    }
    WallDistanceView WallDistanceRead::HostView() const DNDS_LIFETIME_BOUND
    {
        DNDS_check_throw_info(_data->cells.GetDevice() == R::Device::Host(), "host wall-distance view requires host placement");
        return View();
    }
    WallDistanceView WallDistanceRead::View() const DNDS_LIFETIME_BOUND
    {
        const auto cells = _cells.View(), faces = _faces.View();
        const auto rows = [](auto values, const QuadratureLayout &layout, const auto &prefix)
        {
            if (layout.IsUniform())
            {
                const auto uniform = layout.UniformView();
                return SampledScalarRows<const real>{values.data, nullptr, uniform.ParentCount(), values.device, uniform.RowSize(0)};
            }
            const auto offsets = prefix->View();
            return SampledScalarRows<const real>{values.data, offsets.data, offsets.rows - 1, values.device};
        };
        return {rows(cells, _data->cellLayout, _cellOffsets), rows(faces, _data->faceLayout, _faceOffsets), _mean.View<R::FixedRows<1>>()};
    }
    WallDistanceRead WallDistanceSamples::AcquireRead(R::ExecutionContext context) const { return WallDistanceRead(_data, context); }
    R::Device WallDistanceSamples::Device() const { return _data->cells.GetDevice(); }
    WallDistanceSamples WallDistanceSamples::Placed(R::Device device, R::ExecutionContext context,
                                                    const QuadratureLayout *cellLayout, const QuadratureLayout *faceLayout) const
    {
        const auto guard = _data->mesh ? std::optional<Geom::MeshReadAccess>(_data->mesh->AcquireRead(Requirements())) : std::nullopt;
        _data->Validate();
        if (device == Device())
            return *this;
        auto copy = std::make_shared<Detail::WallDistanceData>(*_data);
        copy->cells = _data->cells.To(device, context);
        copy->faces = _data->faces.To(device, context);
        copy->cellLayout = cellLayout ? *cellLayout : _data->cellLayout.To(device, context);
        copy->faceLayout = faceLayout ? *faceLayout : _data->faceLayout.To(device, context);
        if (_data->firstLayerCells)
            copy->firstLayerCells = _data->firstLayerCells->To(device, context);
        copy->mean = _data->mean.To(device, context);
        return WallDistanceSamples(std::move(copy));
    }
    int WallDistanceSamples::IntegrationOrder() const { return _data->intOrder; }
    const std::vector<Geom::WallSearchCounters> &WallDistanceSamples::SearchCounters() const
    {
        _data->Validate();
        return _data->searchCounters;
    }
    real WallDistanceSamples::MaximumSearchSeconds() const
    {
        _data->Validate();
        return _data->maximumSearchSeconds;
    }
    real WallDistanceSamples::MaximumSearchError() const
    {
        _data->Validate();
        return _data->maximumSearchError;
    }
    real WallDistanceSamples::MaximumRepresentationError() const
    {
        _data->Validate();
        return _data->maximumRepresentationError;
    }
}
