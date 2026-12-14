#include "ImmersedWall.hpp"
#include "CFV/Transition/CellAverageTransfer.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Solver/TimeIntegration/DIRKTableau.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Array = Runtime::Array<real>;
        using Context = ImmersedWall::Context;
        using Poses = std::vector<ImmersedWall::Stage>;

        /// Material catalog offset or -1 for fluid. No sampled distance field.
        struct Phase
        {
            Poses poses;
            std::vector<int> owner;
        };

        template <int dim>
        Phase Classify(const ImmersedWall &wall, const C::CartesianCellSpace<dim> &space, real time, real travel = 0)
        {
            const auto &tree = space.Mesh().Topology();
            const auto &context = tree.Context();
            Phase phase{wall.At(time, context), std::vector<int>(size_t(tree.OwnedCount()), -1)};
            const auto &root = space.Mesh().Root();
            std::vector<index> counts(wall.bodies.size());
            for (size_t i = 0; i < wall.bodies.size(); ++i)
            {
                const auto &surface = wall.bodies[i].surface;
                const auto &pose = phase.poses[i].pose;
                const auto [center, radius] = surface.BoundingBall(pose);
                C::Point<dim> point;
                std::copy_n(center.data(), dim, point.begin());
                for (auto x : root.Normalized(point))
                    DNDS_check_throw_info(std::min(x, 1 - x) * root.side > radius + travel,
                                          "immersed wall travel envelope touches a Cartesian outer boundary");
                for (size_t j = 0; j < i; ++j)
                {
                    const auto [other, r] = wall.bodies[j].surface.BoundingBall(phase.poses[j].pose);
                    DNDS_check_throw_info((center - other).norm() > radius + r + 2 * travel + CFV::ImmersedExtension::SupportRadius * wall.finest,
                                          "insufficient clearance for the swept immersed donor neighborhood");
                }
                const auto fluid = surface.Classify(space, pose);
                context->LocalStage([&]
                                    {
                    for (size_t k = 0; k < fluid.size(); ++k)
                        if (!fluid[k])
                        {
                            DNDS_check_throw_info(phase.owner[k] == -1, "overlapping immersed center masks");
                            phase.owner[k] = int(i);
                            ++counts[i];
                        } });
            }
            MPI::AllreduceInPlace<MPI::Reduction::Sum, index>({counts.data(), counts.size()}, context->Communicator());
            for (index count : counts)
                DNDS_check_throw_info(count > 0, "immersed body does not cover a cell center");
            return phase;
        }

        template <int dim>
        C::CartesianSolidMask<dim> Mask(const C::CartesianCellSpace<dim> &space, const ImmersedWall &wall,
                                        const Phase &phase, const CartesianMeshSettings &settings, uint64_t generation)
        {
            C::SolidGuardSettings guards;
            guards.generation = generation;
            guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
            guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
            for (const auto &p : settings.requiredFluidProbes)
                guards.requiredFluidProbes.emplace_back(tPointConstMap(p.data()));
            std::vector<C::SolidCellRecord> records(phase.owner.size());
            for (size_t i = 0; i < records.size(); ++i)
                if (phase.owner[i] >= 0)
                {
                    const auto &body = wall.bodies.at(phase.owner[i]).surface;
                    records[i] = {body.Body(), body.Zone(), C::SolidCellKind::Hole};
                }
            return C::CartesianSolidMask<dim>::PrepareImmersed(space, records, std::move(guards));
        }

        template <int dim>
        void Count(const C::CartesianSolidMask<dim> &mask, ImmersedUpdate &result)
        {
            result.fluid = index(mask.Summary().cells[0]);
            result.solid = index(mask.Summary().cells[2]);
        }

        template <int dim>
        real Finest(const C::CartesianCellSpace<dim> &space)
        {
            const auto &tree = space.Mesh().Topology();
            const real side = space.Mesh().Root().side;
            real local = side;
            for (index i = 0; i < tree.OwnedCount(); ++i)
                local = std::min(local, std::ldexp(side, -int(tree.OwnedNode(i).level)));
            return MPI::AllreduceValue<MPI::Reduction::Min>(local, tree.Context()->Communicator());
        }

        // A history value is needed only where some consuming stage has an
        // equation. This includes temporary gains even if endpoint masks agree.
        template <int dim>
        ImmersedStage Extension(const C::CartesianCellSpace<dim> &space, const C::CellActivity &active,
                                const ImmersedWall &wall, const Phase &phase, const std::vector<uint8_t> &needed,
                                ImmersedUpdate &update, bool means, bool rates)
        {
            const auto &context = space.Mesh().Topology().Context();
            const auto comm = context->Communicator();
            ImmersedStage result;
            result.viscosity = wall.viscosity;
            index count = 0;
            for (size_t i = 0; i < needed.size(); ++i)
                count += needed[i] && phase.owner[i] >= 0;
            count = MPI::AllreduceValue<MPI::Reduction::Sum>(count, comm);
            if (!count)
                return result;
            if (means)
                update.extendedMeans += count;
            if (rates)
                update.extendedRates += count;
            std::vector<CFV::ImmersedSite> sites;
            const auto read = space.Mesh().AcquireRead();
            const auto view = read.HostView();
            for (size_t b = 0; b < wall.bodies.size(); ++b)
            {
                std::vector<tPoint> points;
                std::vector<real> sizes;
                for (size_t i = 0; i < needed.size(); ++i)
                    if (needed[i] && phase.owner[i] == int(b))
                    {
                        result.rows.push_back(index(i));
                        const auto x = view.CellCenter(index(i));
                        tPoint point = tPoint::Zero();
                        std::copy(x.begin(), x.end(), point.data());
                        points.push_back(point);
                        sizes.push_back(view.CellSide(index(i)));
                    }
                const auto &stage = phase.poses[b];
                const auto hits = wall.bodies[b].surface.Project(stage.pose, points, sizes);
                context->LocalStage([&]
                                    {
                    for (size_t i = 0; i < points.size(); ++i)
                    {
                        sites.push_back(stage.Site(hits[i], points[i], sizes[i], sizes[i]));
                        wall.CheckSupport(phase.poses, b, sites.back());
                    } });
            }
            result.extension.emplace(CFV::ImmersedExtension::Prepare(space, active, sites));
            update.remoteHistoryDonors += MPI::AllreduceValue<MPI::Reduction::Sum>(result.extension->Counters().remoteDonors, comm);
            return result;
        }

        // Fresh and retired are counted independently of adaptation. At the
        // old pose the overlap of any fluid and solid leaf must be empty.
        template <int dim>
        void Transfer(const CartesianDomainSource<dim> &old, const C::CartesianCellSpace<dim> &space,
                      const C::CellActivity &active, const Array &accepted, const ImmersedWall::Sample &sample,
                      ImmersedWall::Replacement &out, ImmersedUpdate &update)
        {
            const auto &from = old.solid.Activity();
            const auto &context = space.Mesh().Topology().Context();
            if (space.Cells().SameOrder(old.space.Cells()))
            {
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(active.Flags() == from.Flags(), "old immersed mask changed without a tree transition");
                    out.history = Array(Runtime::RowLayout::Dense(accepted.RowCount(), 4));
                    const auto read = accepted.Read();
                    auto write = out.history.Write();
                    for (index i = 0; i < accepted.RowCount(); ++i)
                        for (int j = 0; j < 4; ++j)
                            write.View()(i, j) = from.Flags()[i] ? read.View()(i, j) : 0; });
                return;
            }
            const C::CartesianTransition<dim> change(old.space, space, &from, &active);
            std::array<index, 3> counts{};
            context->LocalStage([&]
                                {
                const auto &forward = change.Forward();
                DNDS_check_throw_info(forward.GainedSlots().empty() && forward.LostSlots().empty(),
                                      "immersed refinement crosses old center roles. Resolve the wall band or reduce travel");
                for (index row = 0; row < space.Cells().NumOwned(); ++row)
                {
                    const auto start = forward.Offsets()[row];
                    const auto &pair = forward.Pairs()[start];
                    counts[0] += pair.levelChange > 0;
                    counts[1] += pair.levelChange < 0;
                    bool migrated = false;
                    for (index s = start; s < forward.Offsets()[row + 1]; ++s)
                        migrated |= forward.Pairs()[s].migrated;
                    counts[2] += migrated;
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(counts, context->Communicator());
            update.refined = counts[0];
            update.coarsened = counts[1];
            update.migrated = counts[2];
            // Restrict full boxes by volume. The direct P1 polynomial is
            // affine so its child average equals its centroid value.
            const auto plan = CFV::CellAverageTransferPlan<dim>::Prepare(change, 1);
            out.history = plan.Apply({accepted}, 4, [&](size_t, const auto &route)
                                     { return sample(route); })
                              .front();
            if (out.initialRate)
                out.initialRate = plan.Apply({out.initialRate}, 4).front();
        }

        std::vector<real> StageTimes(real begin, real dt, real end, const TimeSettings &time)
        {
            if (time.method == "bdf1")
                return {begin, end};
            if (time.method == "ditr")
                return {begin, begin + time.ditr.fraction * dt, end};
            auto times = ODE::DIRKTableau(time.method).c;
            for (auto &t : times)
                t = begin + t * dt;
            times.back() = end;
            return times;
        }
    }

    std::vector<CFV::ImmersedValue> ImmersedStage::Extend(const Array &means, Array *rate) const
    {
        if (!extension)
            return {};
        auto values = extension->Apply(means, viscosity);
        if (rate)
        {
            const auto momentum = extension->ApplyMomentumRate(*rate, values);
            auto write = rate->Write();
            for (size_t i = 0; i < rows.size(); ++i)
            {
                for (int j = 0; j < 3; ++j)
                    write.View()(rows[i], j) = momentum[i][j];
                write.View()(rows[i], 3) = 0;
            }
        }
        return values;
    }

    void ImmersedStage::WriteMeans(Array &means, const std::vector<CFV::ImmersedValue> &values) const
    {
        if (!extension)
            return;
        auto write = means.Write();
        for (size_t i = 0; i < rows.size(); ++i)
        {
            for (int j = 0; j < 3; ++j)
                write.View()(rows[i], j) = values.at(i).velocity[j];
            write.View()(rows[i], 3) = values.at(i).pressure;
        }
    }

    CartesianMeshSettings ImmersedWall::Sizing(const DomainSettings &settings, real time)
    {
        auto cart = settings.mesh.cartesian;
        cart.excludeSolidInteriorFromSizing = true;
        for (auto &solid : cart.solids)
        {
            const auto &motion = settings.immersedWall.Motion(solid.id);
            const RigidMotion model(motion, settings.mesh.dimension);
            if (motion.center == solid.region.center)
                solid.region.center = model.Sample(time).center;
            else
            {
                const tPoint center = model.At(time).pose.Apply(tPointConstMap(solid.region.center.data()));
                std::copy_n(center.data(), 3, solid.region.center.begin());
            }
            auto region = solid.region;
            region.radius += settings.immersedWall.followBand;
            cart.sizeRegions.push_back({region, cart.wallResolution});
        }
        return cart;
    }

    PreparedDomainGeometry ImmersedWall::Initialize(const PreparedDomainGeometry &input, const DomainSettings &settings,
                                                    real time, ImmersedUpdate &update)
    {
        DNDS_check_throw_info(input.IsCartesian() && !input.Activity(), "immersed wall requires bare Cartesian geometry");
        return input.VisitSource([&](const auto &source) -> PreparedDomainGeometry
                                 {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed wall on unstructured mesh");
            else
            {
                const auto &space = source.space;
                const auto &context = space.Mesh().Topology().Context();
                const auto &cart = settings.mesh.cartesian;
                const auto &control = settings.immersedWall;
                const int dim = settings.mesh.dimension;
                auto wall = std::make_shared<ImmersedWall>();
                for (size_t i = 0; i < std::max<size_t>(1, cart.solids.size()); ++i)
                {
                    auto single = cart;
                    if (!cart.solids.empty()) single.solids = {cart.solids[i]};
                    auto surface = C::ImmersedSurface::Prepare(dim, context, single);
                    const auto &law = control.Motion(surface.Body());
                    const real radius = surface.RadiusAbout(tPointConstMap(law.center.data()));
                    const bool centered = !cart.solids.empty() && cart.solids[i].region.center == law.center;
                    wall->bodies.push_back({std::move(surface), RigidMotion(law, dim), radius, centered});
                }
                wall->finest = Finest(space);
                wall->viscosity = settings.equation.viscosity;
                wall->maximumTravel = control.maximumTravelFraction * wall->finest;
                DNDS_check_throw_info(!control.followBand || wall->finest <= cart.wallResolution, "unresolved moving wall band");
                const auto phase = Classify(*wall, space, time);
                auto mask = Mask(space, *wall, phase, cart, 1);
                update.finestSide = wall->finest;
                Count(mask, update);
                return PreparedDomainGeometry(space, std::move(mask), std::move(wall));
            } });
    }

    std::optional<ImmersedWall::Replacement> ImmersedWall::Prepare(
        const PreparedDomainGeometry &geometry, const DomainSettings &settings, const Array &accepted,
        const std::function<Array()> &oldRate, const Sample &sample, real begin, real dt, real end,
        const TimeSettings &time, ImmersedUpdate &update) const
    {
        const bool backwardEuler = time.method == "bdf1", coupled = time.method == "ditr";
        return geometry.VisitSource([&](const auto &source) -> std::optional<Replacement>
                                    {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed wall on unstructured mesh");
            else
            {
                auto space = source.space;
                const auto context = space.Mesh().Topology().Context();
                const auto comm = context->Communicator();
                const auto times = StageTimes(begin, dt, end, time);
                update.finestSide = finest;
                for (const auto &body : bodies)
                {
                    real bound = 0;
                    context->LocalStage([&]
                                        {
                        bound = body.motion.TravelUpper(begin, std::max(begin + dt, end), body.radius);
                        DNDS_check_throw_info(bound <= maximumTravel * (1 + 1e-12),
                                              "immersed wall travel exceeds maximumTravelFraction of the finest tree leaf");
                        for (real t : times) body.motion.ValidateTravelSample(begin, t, body.radius, bound);
                        body.motion.ValidateTravelSample(begin, begin + dt, body.radius, bound);
                    });
                    Geom::Setup::AgreeControl(context, std::array<uint64_t, 1>{C::SolidDetail::Bits(bound)});
                    update.travelBound = std::max(update.travelBound, bound);
                }
                const auto &cart = settings.mesh.cartesian;
                if (settings.immersedWall.followBand > 0)
                {
                    CartesianMeshSettings posed;
                    context->LocalStage([&] { posed = Sizing(settings, end); });
                    space = C::UpdateAnalyticalSizing(space, posed);
                    DNDS_check_throw_info(Finest(space) == finest, "moving wall sizing changed the finest travel scale");
                }
                const bool regrid = !space.Cells().SameOrder(source.space.Cells());
                std::vector<Phase> phases;
                for (real t : times)
                    phases.push_back(Classify(*this, space, t, t == begin ? update.travelBound : 0));
                const auto &start = phases.front(), &last = phases.back();
                // The driver may snap the accepted clock by a few ulps.
                // An exact center tie can give a different equation set
                // at the tableau's unsnapped time. Never mix the two.
                if (end != begin + dt)
                {
                    const auto raw = Classify(*this, space, begin + dt);
                    context->LocalStage([&]
                                        { DNDS_check_throw_info(raw.owner == last.owner, "exact output time crosses an immersed center. Use the exact target interval"); });
                }
                const auto n = start.owner.size();
                std::vector<uint8_t> initial(n), needed(n);
                for (size_t row = 0; row < n; ++row)
                {
                    initial[row] = start.owner[row] < 0;
                    update.fresh += !initial[row] && last.owner[row] < 0;
                    update.retired += initial[row] && last.owner[row] >= 0;
                    for (size_t j = 1; j < phases.size(); ++j)
                        needed[row] |= phases[j].owner[row] < 0;
                }
                update.fresh = MPI::AllreduceValue<MPI::Reduction::Sum>(update.fresh, comm);
                update.retired = MPI::AllreduceValue<MPI::Reduction::Sum>(update.retired, comm);
                std::vector<int> different(phases.size());
                for (size_t j = 0; j + 1 < phases.size(); ++j)
                    different[j] = phases[j].owner != last.owner;
                MPI::AllreduceInPlace<MPI::Reduction::Max, int>({different.data(), different.size()}, comm);
                update.stageMaskChanges = std::accumulate(different.begin() + 1, different.end(), index(0));
                if (!regrid && !different.front() && !update.stageMaskChanges)
                {
                    Count(source.solid, update);
                    return std::nullopt;
                }
                const auto generation = source.solid.Generation() + 1;
                auto mask = Mask(space, *this, last, cart, generation);
                Count(mask, update);
                Replacement out{PreparedDomainGeometry(space, mask, geometry.Immersed()), {}, {}, {}};
                if (!backwardEuler)
                    out.initialRate.emplace(oldRate());
                const C::CellActivity atStart(space.Cells(), initial);
                Transfer(source, space, atStart, accepted, sample, out, update);
                const auto prior = Extension(space, atStart, *this, start, needed, update, true, !backwardEuler);
                const auto history = prior.Extend(out.history, out.initialRate ? &*out.initialRate : nullptr);
                prior.WriteMeans(out.history, history);
                if (backwardEuler)
                    return out;

                // DIRK consumes earlier rates in method order. DITR also
                // consumes the other stage on every nonlinear sweep.
                out.stages.resize(coupled ? 2 : phases.size());
                for (size_t j = 1; j < phases.size(); ++j)
                {
                    const auto &phase = phases[j];
                    auto active = different[j] ? Mask(space, *this, phase, cart, generation + j) : mask;
                    std::fill(needed.begin(), needed.end(), 0);
                    for (size_t k = coupled ? 1 : j + 1; k < phases.size(); ++k)
                        if (k != j)
                            for (size_t row = 0; row < n; ++row)
                                needed[row] |= phases[k].owner[row] < 0;
                    auto &entry = out.stages[coupled ? j - 1 : j];
                    entry = Extension(space, active.Activity(), *this, phase, needed, update,
                                      coupled && j + 1 == phases.size(), true);
                    if (different[j])
                        entry.geometry.emplace(space, std::move(active), geometry.Immersed());
                }
                return out;
            } });
    }
}
