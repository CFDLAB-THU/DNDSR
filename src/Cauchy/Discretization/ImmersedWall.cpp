#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Solver/TimeIntegration/DIRKTableau.hpp"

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

        template <int dim>
        void RequireInterior(const C::CartesianCellSpace<dim> &space, const C::ImmersedSurface &surface,
                             const Geom::RigidPose &pose, real travel)
        {
            const auto [center, radius] = surface.BoundingBall(pose);
            const auto &root = space.Mesh().Root();
            C::Point<dim> point;
            std::copy_n(center.data(), dim, point.begin());
            for (auto x : root.Normalized(point))
                DNDS_check_throw_info(std::min(x, 1 - x) * root.side > radius + travel,
                                      "immersed wall travel envelope touches a Cartesian outer boundary");
        }

        template <int dim>
        std::vector<real> LeafSizes(const C::CartesianCellSpace<dim> &space, const std::vector<C::WallIntercept> &rule)
        {
            const auto &tree = space.Mesh().Topology();
            const auto &root = space.Mesh().Root();
            std::vector<std::array<uint32_t, dim>> cells(rule.size());
            tree.Context()->LocalStage([&]
                                       {
                for (size_t i = 0; i < rule.size(); ++i)
                {
                    C::Point<dim> p;
                    std::copy_n(rule[i].point.data(), dim, p.begin());
                    const auto q = root.Normalized(p);
                    for (int j = 0; j < dim; ++j)
                    {
                        DNDS_check_throw_info(q[j] > 0 && q[j] < 1, "immersed force point outside tree");
                        cells[i][j] = uint32_t(q[j] * tree.Topology().LatticeSize());
                    }
                } });
            const auto hits = tree.LocateLeaves(cells);
            std::vector<real> sizes;
            tree.Context()->LocalStage([&]
                                       {
                const auto read = hits.leaves.Read();
                for (size_t i = 0; i < rule.size(); ++i)
                {
                    const auto leaves = read.View()[i];
                    DNDS_check_throw_info(leaves.size() == 1, "missing immersed force leaf");
                    sizes.push_back(std::ldexp(root.side, -int(leaves[0].key.level)));
                } });
            return sizes;
        }

        template <int dim>
        void Count(const C::CartesianSolidMask<dim> &mask, ImmersedUpdate &result)
        {
            result.fluid = index(mask.Summary().cells[0]);
            result.solid = index(mask.Summary().cells[2]);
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

    ImmersedWall::Stage ImmersedWall::At(real time, const Context &context) const
    {
        Stage stage;
        std::array<uint64_t, 21> control{};
        context->LocalStage([&]
                            {
            auto &s = stage.sample;
            s = motion.Sample(time);
            DNDS_check_throw_info(s.acceleration && s.angularAcceleration, "immersed motion requires linear and angular accelerations");
            DNDS_check_throw_info(surface.Dimension() == 3 || ((*s.acceleration)[2] == 0 && (*s.angularAcceleration)[0] == 0 &&
                                      (*s.angularAcceleration)[1] == 0), "immersed accelerations must preserve the mesh plane");
            stage.pose = motion.At(time).pose;
            // The geometry of a centered analytical sphere is independent
            // of spin. Avoid reclassifying ties through a rotation roundtrip.
            if (centeredSphere)
            {
                stage.pose.rotation.setIdentity();
                stage.pose.translation = tPointConstMap(s.center.data()) - tPointConstMap(motion.Settings().center.data());
            }
            size_t i = 0;
            control[i++] = motion.Settings().trajectory ? motion.Settings().trajectory->revision : 0;
            control[i++] = C::SolidDetail::Bits(time);
            for (const auto &v : {s.center, s.velocity, s.angularVelocity, *s.acceleration, *s.angularAcceleration})
                for (real x : v) control[i++] = C::SolidDetail::Bits(x);
            for (real x : s.orientation) control[i++] = C::SolidDetail::Bits(x); });
        Geom::Setup::AgreeControl(context, control);
        return stage;
    }

    PreparedDomainGeometry ImmersedWall::Initialize(const PreparedDomainGeometry &input, const DomainSettings &settings,
                                                    real time, ImmersedUpdate &update)
    {
        return Cartesian<PreparedDomainGeometry>(input, [&](const auto &source)
                                                 {
            const auto &tree = source.space.Mesh().Topology();
            const auto &context = tree.Context();
            const auto &cart = settings.mesh.cartesian;
            const auto &control = settings.immersedWall;
            const int dim = settings.mesh.dimension;
            auto surface = C::ImmersedSurface::Prepare(dim, context, cart);
            real finest = source.space.Mesh().Root().side;
            for (index i = 0; i < tree.OwnedCount(); ++i)
                finest = std::min(finest, std::ldexp(source.space.Mesh().Root().side, -int(tree.OwnedNode(i).level)));
            finest = MPI::AllreduceValue<MPI::Reduction::Min>(finest, context->Communicator());
            const real radius = surface.RadiusAbout(tPointConstMap(control.motion.center.data()));
            const bool centered = !cart.solids.empty() && cart.solids.front().region.center == control.motion.center;
            auto wall = std::make_shared<const ImmersedWall>(ImmersedWall{std::move(surface), RigidMotion(control.motion, dim),
                radius, finest, settings.equation.viscosity, control.maximumTravelFraction * finest, centered});
            const auto stage = wall->At(time, context);
            RequireInterior(source.space, wall->surface, stage.pose, 0);
            const auto flags = wall->surface.Classify(source.space, stage.pose);
            auto mask = wall->surface.Mask(source.space, flags, 1);
            update.finestSide = finest;
            Count(mask, update);
            return PreparedDomainGeometry(source.space, std::move(mask), std::move(wall)); });
    }

    std::optional<ImmersedWall::Replacement> ImmersedWall::Prepare(const PreparedDomainGeometry &geometry,
                                                                   const Runtime::Array<real> &accepted, real begin, real end, const TimeSettings &time, ImmersedUpdate &update) const
    {
        const bool backwardEuler = time.method == "bdf1";
        return Cartesian<std::optional<Replacement>>(geometry, [&](const auto &source) -> std::optional<Replacement>
                                                     {
            const auto &space = source.space;
            const auto &tree = space.Mesh().Topology();
            const auto &context = tree.Context();
            const auto comm = context->Communicator();
            context->LocalStage([&]
                                {
                update.finestSide = finest;
                update.travelBound = motion.TravelUpper(begin, end, radius);
                DNDS_check_throw_info(update.travelBound <= maximumTravel * (1 + 1e-12),
                                      "immersed wall travel exceeds maximumTravelFraction of the finest tree leaf");
                // For a spin around the center of an analytic disk/sphere
                // the material points move but the surface does not. The
                // zero-radius envelope must certify the center over the whole
                // interval. Endpoint coincidence alone would be insufficient.
                const auto &m = motion.Settings();
                bool spin = centeredSphere && !m.trajectory && m.translationVelocity == Vector3{};
                if (!backwardEuler && centeredSphere && m.trajectory &&
                    m.trajectory->travelUpper(begin, end, 0) == 0)
                {
                    motion.ValidateTravelSample(begin, begin + .5 * (end - begin), 0, 0);
                    motion.ValidateTravelSample(begin, end, 0, 0);
                    spin = true;
                }
                DNDS_check_throw_info(backwardEuler || spin || update.travelBound == 0,
                    "moving immersed geometry needs BDF1. Higher stages require fixed geometry and fixed equation rows");
                if (!backwardEuler && m.trajectory)
                {
                    // The midpoint and endpoint checks on the path bound
                    // do not include all DIRK abscissae. Audit the same
                    // stage times used by the shared integrator, in order.
                    const auto abscissae = time.method == "ditr" ? std::vector<real>{time.ditr.fraction} :
                                           ODE::DIRKTableau(time.method).c;
                    for (real c : abscissae)
                    {
                        const real t = begin + c * (end - begin);
                        motion.ValidateTravelSample(begin, t, radius, update.travelBound);
                        if (spin)
                            motion.ValidateTravelSample(begin, t, 0, 0);
                    }
                } });
            Geom::Setup::AgreeControl(context, std::array<uint64_t, 1>{C::SolidDetail::Bits(update.travelBound)});
            const auto old = At(begin, context), next = At(end, context);
            RequireInterior(space, surface, old.pose, update.travelBound);
            const auto &active = source.solid.Activity();
            const auto flags = surface.Classify(space, next.pose);
            std::vector<index> fresh;
            for (size_t i = 0; i < flags.size(); ++i)
                if (flags[i] && !active.Flags()[i])
                    fresh.push_back(index(i));
                else if (!flags[i] && active.Flags()[i])
                    ++update.retired;
            update.fresh = MPI::AllreduceValue<MPI::Reduction::Sum>(index(fresh.size()), comm);
            update.retired = MPI::AllreduceValue<MPI::Reduction::Sum>(update.retired, comm);
            if (!update.fresh && !update.retired)
            {
                Count(source.solid, update);
                return std::nullopt;
            }
            DNDS_check_throw_info(backwardEuler, "cannot create a multistage rate at an immersed crossing");
            auto mask = surface.Mask(space, flags, source.solid.Generation() + 1);
            Count(mask, update);
            std::vector<CFV::ImmersedValue> history;
            if (update.fresh)
            {
                std::vector<tPoint> centers;
                std::vector<real> sizes;
                const auto read = space.Mesh().AcquireRead();
                const auto view = read.HostView();
                for (auto row : fresh)
                {
                    const auto x = view.CellCenter(row);
                    tPoint point = tPoint::Zero();
                    std::copy(x.begin(), x.end(), point.data());
                    centers.push_back(point);
                    sizes.push_back(view.CellSide(row));
                }
                const auto intercepts = surface.Project(old.pose, centers, sizes);
                std::vector<CFV::ImmersedSite> sites;
                for (size_t i = 0; i < fresh.size(); ++i)
                    sites.push_back(old.Site(intercepts[i], centers[i], sizes[i], sizes[i]));
                const auto plan = CFV::ImmersedExtension::Prepare(space, active, sites);
                history = plan.Apply(accepted, viscosity);
                update.remoteHistoryDonors = MPI::AllreduceValue<MPI::Reduction::Sum>(plan.Counters().remoteDonors, comm);
            }
            return Replacement{PreparedDomainGeometry(space, std::move(mask), geometry.Immersed()), std::move(fresh), std::move(history)}; });
    }

    const Runtime::Array<real> &ImmersedTrace::Evaluate(const FiniteVolume &volume, const Runtime::Array<real> &owned, real time)
    {
        const auto &geometry = volume.PreparedGeometry();
        const auto &wall = *geometry.Immersed();
        if (!_plan || _time != time)
        {
            _plan = Cartesian<CFV::ImmersedExtension>(geometry, [&](const auto &source)
                                                      {
                const auto &context = source.space.Mesh().Topology().Context();
                const auto stage = wall.At(time, context);
                const auto faces = volume.BoundaryFaces();
                const auto read = source.space.Mesh().AcquireRead();
                const auto view = read.HostView();
                std::vector<tPoint> points;
                std::vector<real> sizes, ranges;
                _faces.clear();
                for (size_t i = 0; i < faces.size(); ++i)
                    if (faces[i].zone == wall.surface.Zone())
                    {
                        _faces.push_back(index(i));
                        points.emplace_back(tPointConstMap(faces[i].point.data()));
                        sizes.push_back(view.CellSide(faces[i].cell));
                        ranges.push_back(2 * sizes.back());
                    }
                const auto intercepts = wall.surface.Project(stage.pose, points, ranges);
                std::vector<CFV::ImmersedSite> sites;
                for (size_t i = 0; i < points.size(); ++i)
                    sites.push_back(stage.Site(intercepts[i], points[i], sizes[i], 0));
                _values = Runtime::Array<real>(Runtime::RowLayout::Dense(faces.size(), 4));
                return CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites); });
            _time = time;
        }
        const auto result = _plan->Apply(owned, wall.viscosity);
        auto write = _values.Write();
        for (size_t i = 0; i < result.size(); ++i)
        {
            for (int d = 0; d < 3; ++d)
                write.View()(_faces[i], d) = result[i].velocity[d];
            write.View()(_faces[i], 3) = result[i].pressure;
        }
        return _values;
    }

    ImmersedLoads ImmersedWall::Measure(const PreparedDomainGeometry &geometry, const Runtime::Array<real> &state, real time) const
    {
        return Cartesian<ImmersedLoads>(geometry, [&](const auto &source)
                                        {
            const auto &context = source.space.Mesh().Topology().Context();
            const auto comm = context->Communicator();
            const auto stage = At(time, context);
            const auto rule = surface.Quadrature(stage.pose);
            const auto sizes = LeafSizes(source.space, rule);
            std::vector<CFV::ImmersedSite> sites;
            for (size_t i = 0; i < rule.size(); ++i)
                sites.push_back(stage.Site(rule[i], rule[i].point, sizes[i], 0));
            const auto plan = CFV::ImmersedExtension::Prepare(source.space, source.solid.Activity(), sites);
            const auto values = plan.Apply(state, viscosity);
            ImmersedLoads loads;
            loads.minimumPressure = std::numeric_limits<real>::infinity();
            loads.maximumPressure = -loads.minimumPressure;
            for (size_t i = 0; i < rule.size(); ++i)
            {
                const auto &b = rule[i];
                const auto &v = values[i];
                const tPoint pressure = -v.wallPressure * b.weight * b.normal;
                const tPoint shear = viscosity * b.weight * (v.wallGradient + v.wallGradient.transpose()) * b.normal;
                const tPoint arm = b.point - tPointConstMap(stage.sample.center.data());
                Geom::tPointMap(loads.pressureForce.data()) += pressure;
                Geom::tPointMap(loads.viscousForce.data()) += shear;
                Geom::tPointMap(loads.moment.data()) += arm.cross(pressure + shear);
                loads.area += b.weight;
                loads.maximumSpeed = std::max(loads.maximumSpeed, sites[i].velocity.norm());
                loads.minimumPressure = std::min(loads.minimumPressure, v.wallPressure);
                loads.maximumPressure = std::max(loads.maximumPressure, v.wallPressure);
            }
            for (auto *v : {&loads.pressureForce, &loads.viscousForce, &loads.moment})
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(*v, comm);
            loads.area = MPI::AllreduceValue<MPI::Reduction::Sum>(loads.area, comm);
            loads.maximumSpeed = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumSpeed, comm);
            loads.minimumPressure = MPI::AllreduceValue<MPI::Reduction::Min>(loads.minimumPressure, comm);
            loads.maximumPressure = MPI::AllreduceValue<MPI::Reduction::Max>(loads.maximumPressure, comm);
            loads.worstCondition = MPI::AllreduceValue<MPI::Reduction::Max>(plan.Counters().worstCondition, comm);
            loads.maximumAmplification = MPI::AllreduceValue<MPI::Reduction::Max>(plan.Counters().maximumAmplification, comm);
            loads.remoteDonors = MPI::AllreduceValue<MPI::Reduction::Sum>(plan.Counters().remoteDonors, comm);
            return loads; });
    }
}
