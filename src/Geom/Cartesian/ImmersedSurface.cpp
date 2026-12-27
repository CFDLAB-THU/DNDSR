#include "ImmersedSurface.hpp"
#include "ImmersedGeometry.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "StaticMesh.hpp"
#include "LogicalSymmetryPlane.hpp"
#include "Geom/Setup/ControlRecord.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/IO/ContentHash.hpp"
#include <map>
#include <numeric>

namespace DNDS::Geom::Cartesian
{
    namespace R = Runtime;
    using PointQuery = ElementsGeometry::GeometryPoint;

    namespace
    {
        // The physical site and the optional display cell use the same
        // material patch index, independent of rank count and body pose.
        struct AngularRule
        {
            int dim = 0, nPhi = 0, nZ = 0;
            bool half = false;
            tGPoint frame = tGPoint::Identity();

            tPoint Direction(real i, real j) const
            {
                const real pi = std::acos(real(-1));
                const real phi = half && dim == 2 ? (i / nPhi - .5) * pi : i * (2 * pi) / nPhi;
                const real z = dim == 2 ? 0 : half ? j / nZ
                                                   : 2 * j / nZ - 1;
                const real r = std::sqrt(std::max(real(0), 1 - z * z));
                const tPoint n{r * std::cos(phi), r * std::sin(phi), z};
                return frame * n;
            }

            void Corners(PhysicalWallCell &cell, const tPoint &center, real radius, const RigidPose &pose) const
            {
                const int i = int(cell.site % nPhi), j = int(cell.site / nPhi);
                auto append = [&](int u, int v)
                {
                    if (dim == 3 && ((!half && v == 0) || v == nZ))
                        u = 0; // one vertex at each pole
                    else if (u == nPhi && !(dim == 2 && half))
                        u = 0;
                    const int k = cell.nodeCount++;
                    cell.nodeIds[k] = v * (nPhi + 1) + u;
                    cell.nodes[k] = pose.Apply(center + radius * Direction(u, v));
                };
                append(i, j);
                if (dim == 2 || half || j != 0)
                    append(i + 1, j);
                if (dim == 3)
                {
                    append(i + 1, j + 1);
                    if (j + 1 != nZ)
                        append(i, j + 1);
                }
            }
        };
    }

    /// Rank-local predicate inputs. No directory, communicator or request state.
    struct MaterialBounds
    {
        int dim;
        index body;
        tPoint lower, upper;

        void Check(const RigidPose &pose, const tPoint &point) const
        {
            DNDS_check_throw_info(point.allFinite() && (dim == 3 || (point.z() == 0 && pose.translation.z() == 0 &&
                                                                     (pose.rotation.col(2) - tPoint::UnitZ()).squaredNorm() == 0)),
                                  "invalid immersed wall query or 2D pose");
        }

        /// A point outside the exact material bounds cannot be solid.
        /// Preserve the original row so a sparse reply can update its owner.
        DNDS_LOCAL_OPERATOR void AppendPoint(const RigidPose &pose, const tPoint &point, size_t row,
                                             std::vector<BoundaryPointQuery> &queries, std::vector<size_t> &rows) const
        {
            Check(pose, point);
            const tPoint x = pose.Inverse(point);
            if ((x.array() >= lower.array()).all() && (x.array() <= upper.array()).all())
            {
                rows.push_back(row);
                queries.push_back({body, PointQuery::FromCoordinates(x), 0});
            }
        }
    };

    struct ImmersedSurface::Data : MaterialBounds
    {
        int zone;
        uint64_t fingerprint = 0;
        std::shared_ptr<R::CommunicationContext> context;
        std::optional<PreparedBoundaryQueries> boundary;
        R::Array<real> normals;
        SolidGuardSettings guards;
        std::vector<WallIntercept> rule;
        AngularRule angular;
        int symmetrySide = -1;
        tPoint center = tPoint::Zero();
        real radius = 0;

        bool Outside(const RigidPose &pose, const tPoint &point) const
        {
            Check(pose, point);
            const tPoint x = pose.Inverse(point);
            return (x - center).squaredNorm() > radius * radius;
        }
    };

    ImmersedSurface ImmersedSurface::Prepare(int dim, const std::shared_ptr<R::CommunicationContext> &context,
                                             const CartesianInput::CartesianMeshSettings &settings,
                                             std::shared_ptr<const PreparedBoundaryQueries> imported, bool stationary)
    {
        context->LocalStage([&]
                            { DNDS_check_throw_info(settings.solids.size() <= 1, "immersed geometry needs a single surface"); });
        auto catalog = PrepareCatalog(dim, context, settings, std::move(imported), stationary);
        return std::move(catalog.front());
    }

    std::vector<ImmersedSurface> ImmersedSurface::PrepareCatalog(int dim, const std::shared_ptr<R::CommunicationContext> &context,
                                                                 const CartesianInput::CartesianMeshSettings &settings,
                                                                 std::shared_ptr<const PreparedBoundaryQueries> imported, bool stationary)
    {
        const MPIInfo mpi(context->Communicator());
        const bool analytic = settings.wall.file.empty();
        const size_t count = analytic ? settings.solids.size() : 1;
        std::vector<ImmersedSurface> catalog;
        std::shared_ptr<Data> boundary;
        Setup::ControlRecord controls;
        context->LocalStage([&]
                            {
            settings.Validate(dim);
            DNDS_check_throw_info((dim == 2 || dim == 3) &&
                (analytic ? count > 0 : settings.solids.empty() && settings.wall.bodies.size() == 1),
                "immersed geometry needs disks, spheres or one convex P1 wall");
            controls.Append(std::array<uint64_t, 5>{uint64_t(dim), analytic, count, bool(imported), stationary});
            catalog.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                auto data = std::make_shared<Data>();
                data->dim = dim;
                data->context = context;
                data->body = analytic ? settings.solids[i].id : settings.wall.bodies.front().id;
                data->zone = analytic ? settings.solids[i].zone : settings.wall.bodies.front().zone;
                data->guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
                data->guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
                for (const auto &p : settings.requiredFluidProbes)
                    data->guards.requiredFluidProbes.emplace_back(tPointConstMap(p.data()));
                controls.Append(uint64_t(data->body));
                controls.Append(uint64_t(data->zone));
                catalog.push_back(ImmersedSurface(data));
                if (!analytic)
                {
                    boundary = std::move(data);
                    continue;
                }
                DNDS_check_throw_info(settings.solids[i].region.kind == "sphere", "analytic immersed geometry needs disks or spheres");
                const auto &region = settings.solids[i].region;
                data->center = tPointConstMap(region.center.data());
                data->radius = region.radius;
                tPoint extent = tPoint::Constant(region.radius);
                if (dim == 2)
                    extent.z() = 0;
                data->lower = data->center - extent;
                data->upper = data->center + extent;
                controls.Append(SolidDetail::BoxControl({data->lower, data->upper}));
                const std::array<real, 4> shape{data->center.x(), data->center.y(), data->center.z(), region.radius};
                data->fingerprint = IO::ContentHash(uint64_t(dim), shape.data(), sizeof(shape));
                auto &a = data->angular;
                a.dim = dim;
                data->symmetrySide = settings.wall.symmetrySide;
                if (data->symmetrySide >= 0)
                {
                    const auto plane = LogicalSymmetryPlane::FromSettings(settings, dim);
                    const real distance = plane.Distance(data->center);
                    a.half = std::abs(distance) <= plane.tolerance;
                    DNDS_check_throw_info(a.half || distance + plane.tolerance >= data->radius,
                                          "a symmetry plane crossing a sphere must pass through its center");
                    if (a.half)
                    {
                        if (dim == 2)
                        {
                            a.frame.col(0) = plane.inward;
                            a.frame.col(1) = tPoint::UnitZ().cross(plane.inward);
                        }
                        else
                        {
                            a.frame.col(2) = plane.inward;
                            a.frame.col(0) = plane.inward.unitOrthogonal();
                            a.frame.col(1) = plane.inward.cross(a.frame.col(0));
                        }
                    }
                    data->fingerprint ^= IO::ContentHash(uint64_t(data->symmetrySide), plane.inward.data(), 3 * sizeof(real));
                }
                a.nPhi = dim == 2 ? (a.half ? 128 : 256) : 64;
                a.nZ = dim == 2 ? 1 : (a.half ? 16 : 32);
                const real weight = data->radius * (2 * std::acos(real(-1))) / (dim == 2 ? 256 : 64) *
                                    (dim == 2 ? 1 : 2 * data->radius / 32);
                for (int siteId = mpi.rank; siteId < a.nPhi * a.nZ; siteId += mpi.size)
                {
                    const auto n = a.Direction(siteId % a.nPhi + .5, siteId / a.nPhi + .5);
                    WallIntercept site{data->center + data->radius * n, n, weight};
                    site.site = site.primitive = siteId;
                    site.ownerRow = index(data->rule.size());
                    site.ownerRank = mpi.rank;
                    data->rule.push_back(std::move(site));
                }
            } });
        controls.Agree(context);
        if (const auto &data = boundary)
        {
            std::optional<BoundarySymmetry> symmetry;
            if (settings.wall.symmetrySide >= 0)
                symmetry = LogicalSymmetryPlane::FromSettings(settings, dim).AsBoundarySymmetry();
            data->boundary.emplace(imported ? *imported : ReadCartesianWall(dim, settings.wall, context, symmetry));
            const auto &surface = data->boundary->Source();
            context->LocalStage([&]
                                {
                surface.ValidateDistributedFor(*context);
                DNDS_check_throw_info(surface.PhysicalDimension() == dim && surface.Bodies().size() == 1 &&
                    surface.Bodies().front().id == data->body, "mismatched imported immersed body");
                DNDS_check_throw_info(surface.Bodies().front().convex || (stationary && imported),
                    "moving immersed walls require a convex closed surface"); });
            const auto &body = surface.Bodies().front();
            const int owner = MPIInfo(context->Communicator()).rank;
            data->lower = body.lower;
            data->upper = body.upper;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(body.components == 1 && body.orientation != 0, "immersed wall needs a single closed component");
                data->normals = R::BuildArrayRows<real>(size_t(surface.Size()), [](size_t) { return size_t(3); },
                    [&](size_t row, auto out)
                    {
                        tPoint n = tPoint::Zero();
                        if (surface.Primitive(index(row)).bodyId == data->body)
                        {
                            const auto x = surface.Geometry(index(row)).Coordinates();
                            const auto primitive = surface.Primitive(index(row));
                            data->fingerprint ^= IO::ContentHash(uint64_t(primitive.id), x.data(), size_t(x.size()) * sizeof(real));
                            const tPoint edge = x.col(1) - x.col(0);
                            if (dim == 2)
                                n = {edge.y(), -edge.x(), 0};
                            else
                                n = .5 * edge.cross(tPoint(x.col(2) - x.col(0)));
                            const real area = n.norm();
                            DNDS_check_throw_info(std::isfinite(area) && area > 0, "degenerate immersed wall facet");
                            n *= body.orientation / area;
                            WallIntercept site{x.rowwise().mean(), n, area};
                            site.site = site.primitive = primitive.id;
                            // Projected surfaces have no patch selection. Only
                            // StationaryWallSupport carries visible patch IDs.
                            site.ownerRank = owner;
                            site.ownerRow = index(data->rule.size());
                            data->rule.push_back(std::move(site));
                        }
                        for (int d = 0; d < 3; ++d) out[d] = n[d];
                    }, 3); });
            data->fingerprint = MPI::AllreduceValue<MPI::Reduction::BitXor>(data->fingerprint, context->Communicator());
        }
        return catalog;
    }

    bool ImmersedSurface::Analytic() const { return !_data->boundary; }
    uint64_t ImmersedSurface::Fingerprint() const { return _data->fingerprint; }
    int ImmersedSurface::Dimension() const { return _data->dim; }
    index ImmersedSurface::Body() const { return _data->body; }
    int ImmersedSurface::Zone() const { return _data->zone; }
    int ImmersedSurface::SymmetrySide() const { return _data->symmetrySide; }
    real ImmersedSurface::RadiusAbout(const tPoint &center) const
    {
        if (!_data->boundary)
            return (_data->center - center).norm() + _data->radius;
        return (_data->lower - center).cwiseAbs().cwiseMax((_data->upper - center).cwiseAbs()).norm();
    }

    std::pair<tPoint, real> ImmersedSurface::BoundingBall(const RigidPose &pose) const
    {
        const tPoint center = (_data->lower + _data->upper) / 2;
        return {pose.Apply(center), RadiusAbout(center)};
    }

    std::vector<uint8_t> ImmersedSurface::Fluid(const RigidPose &pose, const std::vector<tPoint> &points) const
    {
        std::vector<uint8_t> flags(points.size(), 1);
        std::vector<BoundaryPointQuery> queries;
        std::vector<size_t> slots;
        _data->context->LocalStage([&]
                                   {
            pose.Validate();
            if (!_data->boundary)
            {
                OMP::ForSetupRows(0, index(points.size()), [&](index i)
                                  {
                    flags[size_t(i)] = _data->Outside(pose, points[size_t(i)]);
                });
                return;
            }
            for (size_t i = 0; i < points.size(); ++i)
                _data->AppendPoint(pose, points[i], i, queries, slots); });
        if (_data->boundary)
        {
            const auto result = _data->boundary->ClassifyPoints(queries);
            OMP::ForRows(0, index(result.size()), [&](index j)
                         { flags[slots[size_t(j)]] = result[size_t(j)] == BoundaryPointRelation::Outside; });
        }
        return flags;
    }

    /// One sparse result per imported surface and time. The row just beyond
    /// the owned range denotes a required fluid probe, never a cell center.
    struct ImmersedClassification::Imported
    {
        size_t sample, body, count;
        std::vector<BoundaryPointQuery> queries;
        std::vector<size_t> rows;
        std::vector<BoundaryPointRelation> relations;
        std::vector<std::optional<BoundaryNearestWitness>> unused;
        BoundaryQueryCounters parity, nearest;

        template <int dim>
        DNDS_LOCAL_OPERATOR void Prepare(const CartesianCellSpace<dim> &space, const RigidPose &pose,
                                         const MaterialBounds &data, const std::vector<tPoint> &probes)
        {
            const auto &tree = space.Mesh().Topology();
            const RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
            const size_t n = size_t(tree.OwnedCount());
            for (size_t row = 0; row < n; ++row)
                data.AppendPoint(pose, root.Sample(tree.OwnedNode(index(row)), 1u << dim), row, queries, rows);
            for (const auto &point : probes)
                data.AppendPoint(pose, point, n, queries, rows);
        }

        DNDS_LOCAL_OPERATOR void Consume(ImmersedGeometryPhase &phase, index &covered) const
        {
            DNDS_check_throw_info(rows.size() == relations.size(), "incomplete immersed center replies");
            for (size_t i = 0; i < rows.size(); ++i)
                if (relations[i] != BoundaryPointRelation::Outside)
                {
                    const auto row = rows[i];
                    DNDS_check_throw_info(row < phase.owner.size(), "required fluid probe in immersed body");
                    DNDS_check_throw_info(phase.owner[row] == -1, "overlapping immersed center masks");
                    phase.owner[row] = int(body);
                    ++covered;
                }
        }
    };

    namespace
    {
        DNDS_LOCAL_OPERATOR index AssignAnalytic(ImmersedGeometryPhase &phase, size_t body, const std::vector<uint8_t> &fluid)
        {
            const index rows = index(fluid.size());
            const index parts = std::min(index(OMP::DistributedThreads()), std::max(rows, index(1)));
            const index stride = rows / parts, remainder = rows % parts;
            std::vector<index> partial(size_t(parts), 0);
            OMP::ForSetupRows(0, parts, [&](index part)
                              {
                const index first = part * stride + std::min(part, remainder);
                const index last = first + stride + (part < remainder);
                index owned = 0;
                for (index k = first; k < last; ++k)
                {
                    if (fluid[size_t(k)]) continue;
                    DNDS_check_throw_info(phase.owner[size_t(k)] == -1, "overlapping immersed center masks");
                    phase.owner[size_t(k)] = int(body);
                    ++owned;
                }
                partial[size_t(part)] = owned; });
            return std::accumulate(partial.begin(), partial.end(), index(0));
        }

        template <int dim>
        DNDS_LOCAL_OPERATOR void CheckEnvelope(const CartesianRoot<dim> &root, const std::vector<ImmersedGeometryBody> &bodies,
                                               size_t i, real travel, real support)
        {
            const auto &surface = *bodies[i].surface;
            const auto [center, radius] = surface.BoundingBall(bodies[i].pose);
            Point<dim> point;
            std::copy_n(center.data(), dim, point.begin());
            const auto x = root.Normalized(point);
            for (int side = 0; side < 2 * dim; ++side)
                if (side != surface.SymmetrySide())
                    DNDS_check_throw_info((side % 2 ? 1 - x[side / 2] : x[side / 2]) * root.side > radius + travel,
                                          "immersed wall travel envelope touches a Cartesian outer boundary");
            for (size_t j = 0; j < i; ++j)
            {
                const auto [other, r] = bodies[j].surface->BoundingBall(bodies[j].pose);
                DNDS_check_throw_info((center - other).norm() > radius + r + 2 * travel + support,
                                      "insufficient clearance for the swept immersed donor neighborhood");
            }
        }
    }

    template <int dim>
    std::vector<ImmersedGeometryPhase> ImmersedClassification::Run(
        const CartesianCellSpace<dim> &space, const std::vector<std::vector<ImmersedGeometryBody>> &samples,
        const std::vector<real> &travel, real support)
    {
        const auto &tree = space.Mesh().Topology();
        const auto &context = tree.Context();
        const MPIInfo control(context->Communicator());
        std::vector<ImmersedGeometryPhase> phases;
        std::vector<index> counts;
        std::vector<Imported> imported;
        const std::vector<BoundaryNearestQuery> empty;
        std::vector<BoundaryQueryBatch::Slot> slots;
        Setup::ControlRecord catalog;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(!samples.empty() && samples.size() == travel.size(), "invalid immersed geometry sample list");
            phases.resize(samples.size());
            catalog.Append(samples.size());
            catalog.Append(SolidDetail::Bits(support));
            for (size_t sample = 0; sample < samples.size(); ++sample)
            {
                const auto &bodies = samples[sample];
                auto &phase = phases[sample];
                phase.owner.assign(size_t(tree.OwnedCount()), -1);
                catalog.Append(bodies.size());
                catalog.Append(SolidDetail::Bits(travel[sample]));
                DNDS_check_throw_info(bodies.size() <= size_t(INT_MAX), "too many immersed bodies");
                for (size_t i = 0; i < bodies.size(); ++i)
                {
                    const auto &body = bodies[i];
                    const auto &surface = *body.surface;
                    DNDS_check_throw_info(surface.Dimension() == dim && surface._data->context == context,
                                          "immersed geometry belongs to another tree context");
                    body.pose.Validate();
                    catalog.Append(std::array<uint64_t,4>{uint64_t(surface.Body()), uint64_t(surface.Zone()), surface.Analytic(), surface.Fingerprint()});
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        catalog.Append(SolidDetail::Bits(body.pose.translation[axis]));
                        for (int j = 0; j < 3; ++j)
                            catalog.Append(SolidDetail::Bits(body.pose.rotation(axis,j)));
                    }
                    CheckEnvelope(space.Mesh().Root(), bodies, i, travel[sample], support);
                    counts.push_back(0);
                    if (surface.Analytic())
                        counts.back() = AssignAnalytic(phase, i, surface.ClassifyAnalytic(space, body.pose));
                    else
                    {
                        auto &work = imported.emplace_back();
                        work.sample = sample;
                        work.body = i;
                        work.count = counts.size() - 1;
                        work.Prepare(space, body.pose, *surface._data, surface._data->guards.requiredFluidProbes);
                    }
                }
            }
            // Finish growing the backing vectors before borrowing their rows.
            for (auto &work : imported)
            {
                const auto &surface = *samples[work.sample][work.body].surface;
                slots.emplace_back(BoundaryQueryBatch::Input{*surface._data->boundary, work.queries, empty, work.relations,
                                                            work.unused, work.parity, work.nearest});
            } });
        catalog.Agree(context);
        if (!slots.empty())
        {
            BoundaryQueryBatch::Run(context, slots);
            MPI::LocalStage(control, [&]
                            { for (const auto &work : imported) work.Consume(phases[work.sample], counts[work.count]); });
        }
        MPI::AllreduceInPlace<MPI::Reduction::Sum, index>({counts.data(), counts.size()}, control.comm);
        for (index count : counts)
            DNDS_check_throw_info(count > 0, "immersed body does not cover a cell center");
        return phases;
    }

    template std::vector<ImmersedGeometryPhase> ImmersedClassification::Run(
        const CartesianCellSpace<2> &, const std::vector<std::vector<ImmersedGeometryBody>> &, const std::vector<real> &, real);
    template std::vector<ImmersedGeometryPhase> ImmersedClassification::Run(
        const CartesianCellSpace<3> &, const std::vector<std::vector<ImmersedGeometryBody>> &, const std::vector<real> &, real);

    std::vector<WallIntercept> ImmersedSurface::ProjectAnalytic(const RigidPose &pose, const std::vector<tPoint> &points,
                                                                const std::vector<real> &ranges) const
    {
        DNDS_check_throw_info(Analytic(), "local projection requires an analytic surface");
        pose.Validate();
        DNDS_check_throw_info(points.size() == ranges.size(), "missing immersed query range");
        std::vector<WallIntercept> result(points.size());
        OMP::ForSetupRows(0, index(points.size()), [&](index row)
                          {
            const size_t i = size_t(row);
            _data->Check(pose, points[i]);
            DNDS_check_throw_info(std::isfinite(ranges[i]) && ranges[i] > 0, "invalid immersed query range");
            const tPoint x = pose.Inverse(points[i]);
            const tPoint dx = x - _data->center;
            const real distance = dx.norm();
            DNDS_check_throw_info(distance > 0 && std::abs(distance - _data->radius) <= ranges[i],
                                  "unresolved immersed sphere intercept");
            const tPoint n = dx / distance;
            result[i] = {pose.Apply(_data->center + _data->radius * n), pose.rotation * n}; });
        return result;
    }

    std::vector<WallIntercept> ImmersedSurface::Project(const RigidPose &pose, const std::vector<tPoint> &points,
                                                        const std::vector<real> &ranges) const
    {
        const auto &context = _data->context;
        std::vector<WallIntercept> result;
        std::vector<BoundaryNearestQuery> queries;
        context->LocalStage([&]
                            {
            if (Analytic())
            {
                result = ProjectAnalytic(pose, points, ranges);
                return;
            }
            pose.Validate();
            DNDS_check_throw_info(points.size() == ranges.size(), "missing immersed query range");
            result.resize(points.size());
            std::vector<std::optional<BoundaryNearestQuery>> prepared(points.size());
            OMP::ForSetupRows(0, index(points.size()), [&](index row)
                              {
                const size_t i = size_t(row);
                _data->Check(pose, points[i]);
                DNDS_check_throw_info(std::isfinite(ranges[i]) && ranges[i] > 0, "invalid immersed query range");
                const tPoint x = pose.Inverse(points[i]);
                prepared[i] = BoundaryNearestQuery{Body(), PointQuery::FromCoordinates(x), ranges[i]};
            });
            queries.reserve(prepared.size());
            for (auto &query : prepared) queries.push_back(std::move(*query)); });
        if (Analytic())
            return result;

        const auto hits = _data->boundary->NearestWithin(queries);
        std::vector<R::RowRequest> requests;
        std::vector<index> slots;
        context->LocalStage([&]
                            {
            std::map<std::pair<int, index>, index> unique;
            OMP::ForSetupRows(0, index(hits.size()), [&](index row)
                              {
                const size_t i = size_t(row);
                DNDS_check_throw_info(hits[i], "immersed surface outside projection range");
                result[i].point = pose.Apply(hits[i]->closest.Point().Rounded());
            });
            slots.resize(hits.size());
            for (size_t i = 0; i < hits.size(); ++i)
            {
                const auto &hit = *hits[i];
                const auto [it, inserted] = unique.try_emplace({hit.sourceRank, hit.sourceRow}, index(requests.size()));
                if (inserted) requests.push_back({hit.sourceRank, hit.sourceRow, it->second});
                slots[i] = it->second;
            } });
        const R::RowTransferPlan route(context, _data->normals.RowCount(), index(requests.size()), requests);
        const R::PayloadPlan plan(route, _data->normals.Layout(), R::ElementSchema::Arithmetic<real>());
        R::Array<real> normals(plan.DestinationLayout());
        auto binding = plan.Bind(_data->normals, normals);
        binding.Begin().Wait();
        const auto read = normals.Read();
        const auto values = read.View();
        OMP::ForRows(0, index(points.size()), [&](index row)
                     {
            const size_t i = size_t(row);
            tPoint n;
            for (int d = 0; d < 3; ++d)
                n[d] = values(slots[i], d);
            result[i].normal = pose.rotation * n; });
        return result;
    }

    std::vector<WallIntercept> ImmersedSurface::Quadrature(const RigidPose &pose) const
    {
        pose.Validate();
        auto points = _data->rule;
        OMP::ForRows(0, index(points.size()), [&](index i)
                     {
            auto &p = points[size_t(i)];
            p.point = pose.Apply(p.point);
            p.normal = pose.rotation * p.normal; });
        return points;
    }

    PhysicalWallCell PhysicalWallCell::Imported(const BoundaryPrimitive &id, int zone, const tSmallCoords &coordinates, const RigidPose &pose)
    {
        PhysicalWallCell result;
        result.body = id.bodyId;
        result.primitive = result.site = id.id;
        result.parent = id.sourceElement;
        result.source = id.sectionLabel;
        result.patch = id.boundaryLabel >= 0 ? id.boundaryLabel : id.sectionLabel;
        result.zone = zone;
        result.nodeCount = int(coordinates.cols());
        DNDS_check_throw_info(result.nodeCount == 2 || result.nodeCount == 3, "invalid physical wall primitive");
        for (int i = 0; i < result.nodeCount; ++i)
        {
            const tPoint material = coordinates.col(i);
            result.nodes[i] = pose.Apply(material);
            result.nodeIds[i] = index(IO::ContentHash(uint64_t(id.bodyId), material.data(), 3 * sizeof(real)) &
                                      uint64_t(std::numeric_limits<index>::max()));
        }
        return result;
    }

    void ImmersedSurface::VisitAngularPatches(const RigidPose &pose,
                                              const std::function<void(const PhysicalWallCell &, const tPoint &, int)> &visit) const
    {
        pose.Validate();
        DNDS_check_throw_info(!_data->boundary, "expected an analytical sphere or circle");
        const auto &a = _data->angular;
        const int ranks = MPIInfo(_data->context->Communicator()).size;
        for (int i = 0; i < a.nPhi * a.nZ; ++i)
        {
            PhysicalWallCell cell;
            cell.body = Body();
            cell.zone = Zone();
            cell.parent = cell.primitive = cell.site = i;
            a.Corners(cell, _data->center, _data->radius, pose);
            visit(cell, pose.rotation * a.Direction(i % a.nPhi + .5, i / a.nPhi + .5), i % ranks);
        }
    }

    std::vector<PhysicalWallCell> ImmersedSurface::OutputCells(const RigidPose &pose) const
    {
        pose.Validate();
        std::vector<PhysicalWallCell> result;
        result.reserve(_data->rule.size());
        if (_data->boundary)
        {
            const auto &wall = _data->boundary->Source();
            for (index r = 0; r < wall.Size(); ++r)
            {
                const auto id = wall.Primitive(r);
                if (id.bodyId == Body())
                    result.push_back(PhysicalWallCell::Imported(id, Zone(), wall.Geometry(r).Coordinates(), pose));
            }
        }
        else
            for (const auto &q : _data->rule)
            {
                auto &cell = result.emplace_back();
                cell.body = Body();
                cell.zone = Zone();
                cell.parent = cell.primitive = cell.site = q.site;
                _data->angular.Corners(cell, _data->center, _data->radius, pose);
            }
        return result;
    }

    template <int dim>
    std::vector<uint8_t> ImmersedSurface::ClassifyAnalytic(const CartesianCellSpace<dim> &space, const RigidPose &pose) const
    {
        const auto &tree = space.Mesh().Topology();
        DNDS_check_throw_info(Analytic() && _data->dim == dim && tree.Context() == _data->context,
                              "local classification requires an analytic surface on this tree context");
        const RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
        pose.Validate();
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                          { flags[size_t(row)] = _data->Outside(pose, root.Sample(tree.OwnedNode(row), 1u << dim)); });
        for (const auto &p : _data->guards.requiredFluidProbes)
            DNDS_check_throw_info(_data->Outside(pose, p), "required fluid probe in immersed body");
        return flags;
    }

    template <int dim>
    std::vector<uint8_t> ImmersedSurface::Classify(const CartesianCellSpace<dim> &space, const RigidPose &pose) const
    {
        const auto &tree = space.Mesh().Topology();
        const RootQueryGeometry<dim> root(space.Mesh().Root(), tree.Topology().Height());
        std::vector<tPoint> centers;
        _data->context->LocalStage([&]
                                   {
            DNDS_check_throw_info(_data->dim == dim && tree.Context() == _data->context, "immersed geometry belongs to another tree context");
            centers.resize(size_t(tree.OwnedCount()) + _data->guards.requiredFluidProbes.size());
            OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                              { centers[size_t(row)] = root.Sample(tree.OwnedNode(row), 1u << dim); });
            std::copy(_data->guards.requiredFluidProbes.begin(), _data->guards.requiredFluidProbes.end(), centers.begin() + tree.OwnedCount()); });
        auto flags = Fluid(pose, centers);
        _data->context->LocalStage([&]
                                   {
            for (size_t i = size_t(tree.OwnedCount()); i < flags.size(); ++i)
                DNDS_check_throw_info(flags[i], "required fluid probe in immersed body");
            flags.resize(size_t(tree.OwnedCount())); });
        return flags;
    }

    template <int dim>
    CartesianSolidMask<dim> ImmersedSurface::Mask(const CartesianCellSpace<dim> &space, const std::vector<uint8_t> &fluid,
                                                  uint64_t generation) const
    {
        auto settings = _data->guards;
        settings.generation = generation;
        auto mask = CartesianSolidMask<dim>::PrepareImmersed(space, fluid, Body(), Zone(), std::move(settings));
        DNDS_check_throw_info(mask.Summary().cells[2] > 0, "immersed wall does not cover a cell center");
        return mask;
    }

    template std::vector<uint8_t> ImmersedSurface::ClassifyAnalytic(const CartesianCellSpace<2> &, const RigidPose &) const;
    template std::vector<uint8_t> ImmersedSurface::ClassifyAnalytic(const CartesianCellSpace<3> &, const RigidPose &) const;
    template std::vector<uint8_t> ImmersedSurface::Classify(const CartesianCellSpace<2> &, const RigidPose &) const;
    template std::vector<uint8_t> ImmersedSurface::Classify(const CartesianCellSpace<3> &, const RigidPose &) const;
    template CartesianSolidMask<2> ImmersedSurface::Mask(const CartesianCellSpace<2> &, const std::vector<uint8_t> &, uint64_t) const;
    template CartesianSolidMask<3> ImmersedSurface::Mask(const CartesianCellSpace<3> &, const std::vector<uint8_t> &, uint64_t) const;
}
