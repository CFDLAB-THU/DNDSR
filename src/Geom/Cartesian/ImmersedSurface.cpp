#include "ImmersedSurface.hpp"
#include "StaticMesh.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/IO/ContentHash.hpp"
#include <map>

namespace DNDS::Geom::Cartesian
{
    namespace R = Runtime;
    using PointQuery = ElementsGeometry::GeometryPoint;

    namespace
    {
        // A supporting plane through an intercept separates all accepted
        // donors from the body. Verify this hypothesis once for imported
        // walls. Stream vertices so no rank retains the global surface.
        void CheckSupportingPlanes(const std::shared_ptr<R::CommunicationContext> &context,
                                   const std::vector<tPoint> &vertices, const std::vector<WallIntercept> &planes,
                                   real scale)
        {
            const MPIInfo mpi(context->Communicator());
            const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{vertices.size()});
            constexpr size_t batch = 256;
            std::array<real, batch * 3> buffer;
            real violation = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
                for (size_t first = 0; first < counts[peer][0]; first += batch)
                {
                    const size_t count = std::min<size_t>(batch, counts[peer][0] - first);
                    if (mpi.rank == peer)
                        for (size_t i = 0; i < count; ++i)
                            tPointMap(buffer.data() + 3 * i) = vertices[first + i];
                    DNDS_check_throw_info(MPI::Bcast(buffer.data(), int(count * 3), MPI_DOUBLE, peer, mpi.comm) == MPI_SUCCESS,
                                          "immersed wall convexity exchange failed");
                    for (const auto &plane : planes)
                        for (size_t i = 0; i < count; ++i)
                            violation = std::max(violation, plane.normal.dot(tPointConstMap(buffer.data() + 3 * i) - plane.point));
                }
            context->LocalStage([&]
                                { DNDS_check_throw_info(violation <= 256 * std::numeric_limits<real>::epsilon() * scale,
                                                        "immersed wall must be convex with consistently oriented supporting planes"); });
        }

        std::vector<WallIntercept> SphereRule(int dim, const MPIInfo &mpi, const tPoint &center, real radius)
        {
            // Midpoints in azimuth and cos(polar angle). Partition the rule
            // independently of the owners of the flow-field donors.
            std::vector<WallIntercept> result;
            const int nPhi = dim == 2 ? 256 : 64, nZ = dim == 2 ? 1 : 32;
            const real twoPi = 2 * std::acos(real(-1));
            for (int i = mpi.rank; i < nPhi * nZ; i += mpi.size)
            {
                const real phi = (i % nPhi + .5) * twoPi / nPhi;
                const real z = 2 * (i / nPhi + .5) / nZ - 1, r = std::sqrt(1 - z * z);
                const tPoint n{r * std::cos(phi), r * std::sin(phi), z};
                const real weight = radius * twoPi / nPhi * (dim == 2 ? 1 : 2 * radius / nZ);
                result.push_back({center + radius * n, n, weight});
            }
            return result;
        }
    }

    struct ImmersedSurface::Data
    {
        int dim, zone;
        index body;
        uint64_t fingerprint = 0;
        std::shared_ptr<R::CommunicationContext> context;
        std::optional<PreparedBoundaryQueries> boundary;
        R::Array<real> normals;
        SolidGuardSettings guards;
        std::vector<WallIntercept> rule;
        tPoint lower, upper, center = tPoint::Zero();
        real radius = 0;

        void Check(const RigidPose &pose, const tPoint &point) const
        {
            DNDS_check_throw_info(point.allFinite() && (dim == 3 || (point.z() == 0 && pose.translation.z() == 0 &&
                                                                     (pose.rotation.col(2) - tPoint::UnitZ()).squaredNorm() == 0)),
                                  "invalid immersed wall query or 2D pose");
        }
    };

    ImmersedSurface ImmersedSurface::Prepare(int dim, const std::shared_ptr<R::CommunicationContext> &context,
                                             const CartesianInput::CartesianMeshSettings &settings)
    {
        auto data = std::make_shared<Data>();
        data->dim = dim;
        data->context = context;
        const bool analytic = settings.wall.file.empty();
        context->LocalStage([&]
                            {
            settings.Validate(dim);
            DNDS_check_throw_info((dim == 2 || dim == 3) &&
                (analytic ? settings.solids.size() == 1 && settings.solids[0].region.kind == "sphere" :
                 settings.solids.empty() && settings.wall.bodies.size() == 1),
                "immersed geometry needs one disk, sphere or convex P1 wall");
            data->body = analytic ? settings.solids.front().id : settings.wall.bodies.front().id;
            data->zone = analytic ? settings.solids.front().zone : settings.wall.bodies.front().zone;
            data->guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
            data->guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
            for (const auto &p : settings.requiredFluidProbes)
                data->guards.requiredFluidProbes.emplace_back(tPointConstMap(p.data())); });
        Setup::AgreeControl(context, std::array<uint64_t, 4>{uint64_t(dim), analytic, uint64_t(data->body), uint64_t(data->zone)});
        if (analytic)
        {
            const auto &region = settings.solids.front().region;
            data->center = tPointConstMap(region.center.data());
            data->radius = region.radius;
            tPoint extent = tPoint::Constant(region.radius);
            if (dim == 2)
                extent.z() = 0;
            data->lower = data->center - extent;
            data->upper = data->center + extent;
            Setup::AgreeControl(context, SolidDetail::BoxControl({data->lower, data->upper}));
            const std::array<real, 4> shape{data->center.x(), data->center.y(), data->center.z(), region.radius};
            data->fingerprint = IO::ContentHash(uint64_t(dim), shape.data(), sizeof(shape));
            data->rule = SphereRule(dim, MPIInfo(context->Communicator()), data->center, data->radius);
        }
        else
        {
            data->boundary.emplace(ReadCartesianWall(dim, settings.wall, context));
            const auto &surface = data->boundary->Source();
            const auto &body = surface.Bodies().front();
            data->lower = body.lower;
            data->upper = body.upper;
            std::vector<tPoint> vertices;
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
                            data->rule.push_back({x.rowwise().mean(), n, area});
                            for (int k = 0; k < dim; ++k)
                                vertices.emplace_back(x.col(k));
                        }
                        for (int d = 0; d < 3; ++d) out[d] = n[d];
                    }, 3); });
            data->fingerprint = MPI::AllreduceValue<MPI::Reduction::BitXor>(data->fingerprint, context->Communicator());
            CheckSupportingPlanes(context, vertices, data->rule, body.lower.norm() + body.upper.norm());
        }
        return ImmersedSurface(std::move(data));
    }

    uint64_t ImmersedSurface::Fingerprint() const { return _data->fingerprint; }
    int ImmersedSurface::Dimension() const { return _data->dim; }
    index ImmersedSurface::Body() const { return _data->body; }
    int ImmersedSurface::Zone() const { return _data->zone; }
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
            for (size_t i = 0; i < points.size(); ++i)
            {
                _data->Check(pose, points[i]);
                const tPoint x = pose.Inverse(points[i]);
                if (!_data->boundary)
                    flags[i] = (x - _data->center).squaredNorm() > _data->radius * _data->radius;
                else if ((x.array() >= _data->lower.array()).all() && (x.array() <= _data->upper.array()).all())
                {
                    slots.push_back(i);
                    queries.push_back({Body(), PointQuery::FromCoordinates(x), 0});
                }
            } });
        if (_data->boundary)
        {
            const auto result = _data->boundary->ClassifyPoints(queries);
            for (size_t j = 0; j < result.size(); ++j)
                flags[slots[j]] = result[j] == BoundaryPointRelation::Outside;
        }
        return flags;
    }

    std::vector<WallIntercept> ImmersedSurface::Project(const RigidPose &pose, const std::vector<tPoint> &points,
                                                        const std::vector<real> &ranges) const
    {
        const auto &context = _data->context;
        std::vector<WallIntercept> result(points.size());
        std::vector<BoundaryNearestQuery> queries;
        context->LocalStage([&]
                            {
            pose.Validate();
            DNDS_check_throw_info(points.size() == ranges.size(), "missing immersed query range");
            for (size_t i = 0; i < points.size(); ++i)
            {
                _data->Check(pose, points[i]);
                DNDS_check_throw_info(std::isfinite(ranges[i]) && ranges[i] > 0, "invalid immersed query range");
                const tPoint x = pose.Inverse(points[i]);
                if (_data->boundary)
                    queries.push_back({Body(), PointQuery::FromCoordinates(x), ranges[i]});
                else
                {
                    const tPoint dx = x - _data->center;
                    const real distance = dx.norm();
                    DNDS_check_throw_info(distance > 0 && std::abs(distance - _data->radius) <= ranges[i],
                                          "unresolved immersed sphere intercept");
                    const tPoint n = dx / distance;
                    result[i] = {pose.Apply(_data->center + _data->radius * n), pose.rotation * n};
                }
            } });
        if (!_data->boundary)
            return result;

        const auto hits = _data->boundary->NearestWithin(queries);
        std::vector<R::RowRequest> requests;
        std::vector<index> slots;
        context->LocalStage([&]
                            {
            std::map<std::pair<int, index>, index> unique;
            for (size_t i = 0; i < hits.size(); ++i)
            {
                DNDS_check_throw_info(hits[i], "immersed surface outside projection range");
                const auto &hit = *hits[i];
                result[i].point = pose.Apply(hit.closest.Point().Approximate().value);
                const auto [it, inserted] = unique.try_emplace({hit.sourceRank, hit.sourceRow}, index(requests.size()));
                if (inserted) requests.push_back({hit.sourceRank, hit.sourceRow, it->second});
                slots.push_back(it->second);
            } });
        const R::RowTransferPlan route(context, _data->normals.RowCount(), index(requests.size()), requests);
        const R::PayloadPlan plan(route, _data->normals.Layout(), R::ElementSchema::Arithmetic<real>());
        R::Array<real> normals(plan.DestinationLayout());
        auto binding = plan.Bind(_data->normals, normals);
        binding.Begin().Wait();
        const auto read = normals.Read();
        for (size_t i = 0; i < points.size(); ++i)
        {
            tPoint n;
            for (int d = 0; d < 3; ++d)
                n[d] = read.View()(slots[i], d);
            result[i].normal = pose.rotation * n;
        }
        return result;
    }

    std::vector<WallIntercept> ImmersedSurface::Quadrature(const RigidPose &pose) const
    {
        pose.Validate();
        auto points = _data->rule;
        for (auto &p : points)
        {
            p.point = pose.Apply(p.point);
            p.normal = pose.rotation * p.normal;
        }
        return points;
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
            for (index row = 0; row < tree.OwnedCount(); ++row)
                centers.push_back(root.Sample(tree.OwnedNode(row), 1u << dim));
            centers.insert(centers.end(), _data->guards.requiredFluidProbes.begin(), _data->guards.requiredFluidProbes.end()); });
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

    template std::vector<uint8_t> ImmersedSurface::Classify(const CartesianCellSpace<2> &, const RigidPose &) const;
    template std::vector<uint8_t> ImmersedSurface::Classify(const CartesianCellSpace<3> &, const RigidPose &) const;
    template CartesianSolidMask<2> ImmersedSurface::Mask(const CartesianCellSpace<2> &, const std::vector<uint8_t> &, uint64_t) const;
    template CartesianSolidMask<3> ImmersedSurface::Mask(const CartesianCellSpace<3> &, const std::vector<uint8_t> &, uint64_t) const;
}
