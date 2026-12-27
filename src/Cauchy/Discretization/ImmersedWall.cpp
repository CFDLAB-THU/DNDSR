#include "ImmersedWall.hpp"
#include "ImmersedLeafSizes.hpp"
#include "ImmersedLoadBatch.hpp"
#include "FiniteVolume.hpp"
#include "Geom/Setup/ControlRecord.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Context = std::shared_ptr<Runtime::CommunicationContext>;

        template <class Result, class F>
        Result Cartesian(const PreparedDomainGeometry &geometry, F &&fn)
        {
            DNDS_check_throw_info(geometry.IsCartesian() && !geometry.Activity(), "immersed wall requires bare Cartesian geometry");
            return geometry.VisitSource([&](const auto &source) -> Result
                                        {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                    throw std::logic_error("immersed wall on unstructured mesh");
                else
                    return fn(source); });
        }

    }

    CFV::ImmersedSite ImmersedWall::Stage::Site(const C::WallIntercept &wall, const tPoint &x, real h, real targetSide) const
    {
        DNDS_check_throw_info(sample.acceleration && sample.angularAcceleration, "incomplete immersed wall kinematics");
        const tPoint r = wall.point - tPointConstMap(sample.center.data());
        const tPoint omega = tPointConstMap(sample.angularVelocity.data());
        const tPoint velocity = tPointConstMap(sample.velocity.data()) + omega.cross(r);
        const tPoint acceleration = tPointConstMap(sample.acceleration->data()) +
                                    tPointConstMap(sample.angularAcceleration->data()).cross(r) + omega.cross(omega.cross(r));
        return {wall, x, h, targetSide, velocity, acceleration};
    }

    namespace
    {
        ImmersedWall::Stage SampleStage(const ImmersedWall::Body &body, real time, Geom::Setup::ControlRecord &control)
        {
            const auto &motion = body.motion;
            const auto &surface = body.surface;
            ImmersedWall::Stage stage;
            auto &s = stage.sample;
            s = motion.Sample(time);
            DNDS_check_throw_info(s.acceleration && s.angularAcceleration, "immersed motion requires linear and angular accelerations");
            DNDS_check_throw_info(surface.Dimension() == 3 || ((*s.acceleration)[2] == 0 && (*s.angularAcceleration)[0] == 0 &&
                                                               (*s.angularAcceleration)[1] == 0),
                                  "immersed accelerations must preserve the mesh plane");
            stage.pose = motion.At(time).pose;
            // The geometry of a centered analytical sphere is independent
            // of spin. Avoid reclassifying ties through a rotation roundtrip.
            if (body.centeredSphere)
            {
                stage.pose.rotation.setIdentity();
                stage.pose.translation = tPointConstMap(s.center.data()) - tPointConstMap(motion.Settings().center.data());
            }
            control.Append(uint64_t(surface.Body()));
            control.Append(motion.Settings().trajectory ? motion.Settings().trajectory->revision : 0);
            control.Append(C::SolidDetail::Bits(time));
            for (const auto &v : {s.center, s.velocity, s.angularVelocity, *s.acceleration, *s.angularAcceleration})
                for (real x : v)
                    control.Append(C::SolidDetail::Bits(x));
            for (real x : s.orientation)
                control.Append(C::SolidDetail::Bits(x));
            return stage;
        }
    }

    ImmersedWall::Stage ImmersedWall::Body::At(real time, const Context &context) const
    {
        Stage stage;
        Geom::Setup::ControlRecord control;
        context->LocalStage([&]
                            { stage = SampleStage(*this, time, control); });
        control.Agree(context);
        return stage;
    }

    bool ImmersedWall::HasZone(int zone) const
    {
        return std::any_of(bodies.begin(), bodies.end(), [zone](const Body &b)
                           { return b.surface.Zone() == zone; });
    }

    std::vector<ImmersedWall::Stage> ImmersedWall::At(real time, const Context &context) const
    {
        auto result = Stages({time}, context);
        return std::move(result.front());
    }

    std::vector<std::vector<ImmersedWall::Stage>> ImmersedWall::Stages(const std::vector<real> &times, const Context &context) const
    {
        std::vector<std::vector<Stage>> result;
        Geom::Setup::ControlRecord control;
        context->LocalStage([&]
                            {
            control.Append(times.size());
            control.Append(bodies.size());
            result.reserve(times.size());
            for (real time : times)
            {
                auto &poses = result.emplace_back();
                poses.reserve(bodies.size());
                for (const auto &body : bodies)
                    poses.push_back(SampleStage(body, time, control));
            } });
        control.Agree(context);
        return result;
    }

    void ImmersedWall::Project(const std::vector<Stage> &poses, std::vector<Projection> &queries, const Context &context) const
    {
        // A prepared catalog contains either one imported wall or only
        // analytic surfaces. Keep the distributed query outside local stages.
        if (bodies.size() == 1 && !bodies.front().surface.Analytic())
        {
            auto &query = queries.front();
            query.hits = bodies.front().surface.Project(poses.front().pose, query.points, query.ranges);
            return;
        }
        context->LocalStage([&]
                            {
            for (size_t b = 0; b < bodies.size(); ++b)
            {
                auto &query = queries.at(b);
                query.hits = bodies[b].surface.ProjectAnalytic(poses.at(b).pose, query.points, query.ranges);
            } });
    }

    void ImmersedWall::CheckSupport(const std::vector<Stage> &poses, size_t body, const CFV::ImmersedSite &site) const
    {
        for (size_t i = 0; i < bodies.size(); ++i)
            if (i != body)
            {
                const auto [center, radius] = bodies[i].surface.BoundingBall(poses[i].pose);
                DNDS_check_throw_info((site.wall.point - center).norm() > radius + CFV::ImmersedExtension::SupportRadius * site.scale,
                                      "another body intersects the one-sided immersed donor neighborhood");
            }
    }

    Runtime::TransferBinding ImmersedTrace::Prepare(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time,
                                                    Runtime::TransferOptions options)
    {
        const auto &geometry = volume.PreparedGeometry();
        const auto &wall = *geometry.Immersed();
        if (!_plan || (!wall.stationary && _time != time))
        {
            _plan = Cartesian<CFV::ImmersedExtension>(geometry, [&](const auto &source)
                                                      {
                const auto &context = source.space.Mesh().Topology().Context();
                const auto stage = wall.At(time, context);
                const auto faces = volume.BoundaryFaces();
                const auto read = source.space.Mesh().AcquireRead();
                const auto view = read.HostView();
                std::vector<CFV::ImmersedSite> sites;
                _faces.clear();
                std::vector<ImmersedWall::Projection> queries;
                context->LocalStage([&]
                                    {
                    queries.resize(wall.bodies.size());
                    for (size_t b = 0; b < wall.bodies.size(); ++b)
                    {
                        auto &query = queries[b];
                        const auto &surface = wall.bodies[b].surface;
                        for (size_t i = 0; i < faces.size(); ++i)
                            if (faces[i].zone == surface.Zone())
                            {
                                _faces.push_back(index(i));
                                query.points.emplace_back(tPointConstMap(faces[i].point.data()));
                                const auto leaf = source.numbering->CellToLeaf(faces[i].cell);
                                query.sizes.push_back(view.CellSide(leaf));
                                query.ranges.push_back(2 * query.sizes.back());
                                if (wall.stationary)
                                {
                                    const auto center = view.CellCenter(leaf);
                                    tPoint owner = tPoint::Zero();
                                    std::copy(center.begin(), center.end(), owner.data());
                                    query.hits.push_back(wall.stationary->Project(query.points.back(), query.ranges.back(), owner));
                                }
                            }
                    } });
                if (!wall.stationary)
                    wall.Project(stage, queries, context);
                context->LocalStage([&]
                                    {
                    for (size_t b = 0; b < queries.size(); ++b)
                    {
                        const auto &query = queries[b];
                        for (size_t i = 0; i < query.points.size(); ++i)
                        {
                            sites.push_back(stage[b].Site(query.hits[i], query.points[i], query.sizes[i], 0));
                            wall.CheckSupport(stage, b, sites.back());
                        }
                    } });
                _rows = index(faces.size());
                _values.reset();
                return CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites, source.numbering.get()); });
            _donors = Runtime::Array<real>(_plan->DonorPlan().DestinationLayout());
            _time = time;
        }
        return _plan->DonorPlan().Bind(owned, _donors, Runtime::TransferTransport::Direct, std::move(options));
    }

    const Runtime::Array<real> &ImmersedTrace::Evaluate(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time)
    {
        auto binding = Prepare(volume, owned, time, {});
        binding.Begin().Wait();
        return ApplyReady(volume.PreparedGeometry().Immersed()->viscosity);
    }

    const Runtime::Array<real> &ImmersedTrace::ApplyReady(real viscosity)
    {
        return ApplyReady(viscosity, _values);
    }

    const Runtime::Array<real> &ImmersedTrace::ApplyReady(real viscosity, std::optional<Runtime::Array<real>> &output) const
    {
        const auto result = _plan->ApplyReady(_donors, viscosity);
        if (!output)
            output.emplace(Runtime::RowLayout::Dense(_rows, 4));
        DNDS_check_throw_info(output->RowCount() == _rows && output->Layout().Width() == 4, "immersed trace shape changed");
        auto write = output->Write();
        for (size_t i = 0; i < result.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                write.View()(_faces[i], d) = result[i].velocity[d];
            write.View()(_faces[i], 3) = result[i].pressure;
        }
        return *output;
    }

    ImmersedLoads ImmersedWall::Measure(const PreparedDomainGeometry &geometry, const Runtime::Array<real> &state, real time, std::optional<index> body,
                                        OptionalRef<std::vector<ImmersedSiteObservation>> rows) const
    {
        return Cartesian<ImmersedLoads>(geometry, [&](const auto &source)
                                        {
            ImmersedLoadBatch batch(source.space.Mesh().Topology().Context(), {body}, rows);
            return batch.Projected(*this, geometry, state, time).front(); });
    }

    std::vector<ImmersedLoads> ImmersedLoadBatch::Projected(const ImmersedWall &wall,
                                                            const PreparedDomainGeometry &geometry,
                                                            const Runtime::Array<real> &state, real time) const
    {
        // Flatten the requested ranges before any tree query or donor pull.
        // Body order and shared donors have no effect on the ordered local fits.
        const auto stage = wall.At(time, _context);
        ImmersedDetail::WallQuadrature quadrature;
        CFV::ImmersedFitGroups groups;
        _context->LocalStage([&]
                             {
            for (const auto body : _bodies)
            {
                auto part = ImmersedDetail::Quadrature(wall, stage, body);
                std::move(part.rule.begin(), part.rule.end(), std::back_inserter(quadrature.rule));
                std::move(part.owners.begin(), part.owners.end(), std::back_inserter(quadrature.owners));
                groups.ends.push_back(quadrature.rule.size());
            } });
        const auto &owners = quadrature.owners;
        const auto &rule = quadrature.rule;
        std::vector<CFV::ImmersedSite> sites;
        const auto values = Cartesian<std::vector<CFV::ImmersedValue>>(geometry, [&](const auto &source)
                                                                       {
            const auto sizes = ImmersedDetail::LeafSizes(source.space, rule);
            _context->LocalStage([&]
                                 {
                sites.reserve(rule.size());
                for (size_t i = 0; i < rule.size(); ++i)
                {
                    sites.push_back(stage[owners[i]].Site(rule[i], rule[i].point, sizes[i], 0));
                    wall.CheckSupport(stage, owners[i], sites.back());
                } });
            const auto plan = CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites,
                                                               source.numbering.get(), &groups);
            return plan.Apply(state, wall.viscosity); });
        std::vector<ImmersedLoads> result;
        _context->LocalStage([&]
                             {
                result.resize(groups.ends.size());
                size_t i = 0;
                for (size_t slot = 0; slot < groups.ends.size(); ++slot)
                {
                    auto &loads = result[slot];
                    const auto &counters = groups.counters[slot];
                    loads.worstCondition = counters.worstCondition;
                    loads.maximumAmplification = counters.maximumAmplification;
                    loads.remoteDonors = counters.remoteDonors;
                    loads.minimumPressure = std::numeric_limits<real>::infinity();
                    loads.maximumPressure = -loads.minimumPressure;
                    for (; i < groups.ends[slot]; ++i)
                    {
                        const auto &b = sites[i].wall;
                        const auto &v = values[i];
                        const tPoint pressure = -v.wallPressure * b.weight * b.normal;
                        const tPoint shear = wall.viscosity * b.weight * (v.wallGradient + v.wallGradient.transpose()) * b.normal;
                        const tPoint arm = b.point - tPointConstMap(stage[owners[i]].sample.center.data());
                        if (_rows)
                        {
                            ImmersedSiteObservation row;
                            row.body = wall.bodies[owners[i]].surface.Body(); row.zone = wall.bodies[owners[i]].surface.Zone();
                            row.primitive = b.primitive; row.site = b.site; row.ownerRank = b.ownerRank; row.ownerRow = b.ownerRow;
                            std::copy(b.point.data(), b.point.data() + 3, row.point.begin());
                            std::copy(b.normal.data(), b.normal.data() + 3, row.normal.begin());
                            for (int d = 0; d < 3; ++d) row.pivot[d] = b.point[d] - arm[d];
                            const tPoint moment = arm.cross(pressure + shear);
                            std::copy(pressure.data(), pressure.data() + 3, row.loads.pressureForce.begin());
                            std::copy(shear.data(), shear.data() + 3, row.loads.viscousForce.begin());
                            std::copy(moment.data(), moment.data() + 3, row.loads.moment.begin());
                            row.loads.area = b.weight; row.loads.sites = 1;
                            row.loads.minimumPressure = row.loads.maximumPressure = v.wallPressure;
                            row.mechanicalPower = (pressure + shear).dot(sites[i].velocity);
                            row.powerAvailable = row.shearAvailable = true;
                            _rows->push_back(row);
                        }
                        Geom::tPointMap(loads.pressureForce.data()) += pressure;
                        Geom::tPointMap(loads.viscousForce.data()) += shear;
                        Geom::tPointMap(loads.moment.data()) += arm.cross(pressure + shear);
                        loads.area += b.weight;
                        loads.maximumSpeed = std::max(loads.maximumSpeed, sites[i].velocity.norm());
                        loads.minimumPressure = std::min(loads.minimumPressure, v.wallPressure);
                        loads.maximumPressure = std::max(loads.maximumPressure, v.wallPressure);
                    }
                } });
        Combine(result);
        return result;
    }
}
