#include "Cauchy/Geometry/MaterialMotion.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include "ImmersedWall.hpp"
#include "CFV/Transition/CellAverageTransfer.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/ImmersedGeometry.hpp"
#include "Geom/Setup/ControlRecord.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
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

        // Cost the numerical center activity, not whole-box certificates.
        // Return no route when the existing cuts already meet the trigger.
        template <int dim>
        std::optional<std::pair<C::CartesianCellSpace<dim>, Runtime::RowTransferPlan>> Place(
            const C::CartesianCellSpace<dim> &space, const std::vector<uint8_t> &active, real ratio)
        {
            const auto &tree = space.Mesh().Topology();
            const auto &context = tree.Context();
            Geom::Setup::AgreeControl(context, std::array<uint64_t, 1>{C::SolidDetail::Bits(ratio)});
            std::vector<double> weights;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(std::isfinite(ratio) && ratio >= 1, "invalid IBM placement ratio");
                DNDS_check_throw_info(active.size() == size_t(tree.OwnedCount()), "IBM placement activity size differs from the tree");
                weights.reserve(active.size());
                for (auto flag : active) weights.push_back(flag ? ratio : 1.0); });
            const double local = std::accumulate(weights.begin(), weights.end(), 0.0);
            const double total = MPI::AllreduceValue<MPI::Reduction::Sum>(local, context->Communicator());
            const double peak = MPI::AllreduceValue<MPI::Reduction::Max>(local, context->Communicator());
            DNDS_check_throw_info(std::isfinite(total), "IBM placement weights exceed the distributed weight range");
            if (peak <= 1.1 * total / tree.Size() + ratio)
                return {};
            const auto cuts = tree.WeightedCuts(weights);
            std::optional<Runtime::RowTransferPlan> route;
            auto next = tree.Repartition(cuts, &route);
            if (!route)
                return {};
            auto target = C::CartesianCellSpace<dim>::Build(space.Mesh().Rebuilt(std::move(next)));
            return std::make_pair(std::move(target), std::move(*route));
        }

        template <int dim>
        C::CartesianSolidMask<dim> RouteMask(const C::CartesianCellSpace<dim> &source,
                                             const C::CartesianSolidMask<dim> &mask,
                                             const C::CartesianCellSpace<dim> &target,
                                             const Runtime::RowTransferPlan &route)
        {
            return C::CartesianSolidSnapshot<dim>::Capture(source, mask).Routed(route, target).Replay(target);
        }

        std::vector<C::ImmersedGeometryBody> GeometryBodies(const ImmersedWall &wall, const Poses &poses)
        {
            std::vector<C::ImmersedGeometryBody> bodies;
            for (size_t i = 0; i < wall.bodies.size(); ++i)
                bodies.push_back({std::cref(wall.bodies[i].surface), poses[i].pose});
            return bodies;
        }

        template <int dim>
        C::CartesianSolidMask<dim> Mask(const C::ImmersedGeometry<dim> &geometry, size_t sample,
                                        const CartesianMeshSettings &settings, uint64_t generation)
        {
            C::SolidGuardSettings guards;
            guards.generation = generation;
            guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
            guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
            for (const auto &p : settings.requiredFluidProbes)
                guards.requiredFluidProbes.emplace_back(tPointConstMap(p.data()));
            return geometry.Mask(sample, std::move(guards));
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
                                const ImmersedWall &wall, const Poses &poses, const std::vector<int> &owner,
                                const std::vector<uint8_t> &needed,
                                const C::CartesianCellNumbering &numbering, ImmersedUpdate &update, bool means, bool rates)
        {
            const auto &context = space.Mesh().Topology().Context();
            const auto comm = context->Communicator();
            ImmersedStage result;
            result.viscosity = wall.viscosity;
            index count = 0;
            for (size_t i = 0; i < needed.size(); ++i)
                count += needed[i] && owner[i] >= 0;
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
            std::vector<ImmersedWall::Projection> queries;
            context->LocalStage([&]
                                {
                queries.resize(wall.bodies.size());
                for (size_t b = 0; b < wall.bodies.size(); ++b)
                {
                    auto &query = queries[b];
                    for (size_t i = 0; i < needed.size(); ++i)
                        if (needed[i] && owner[i] == int(b))
                        {
                            const auto row = numbering.LeafToCell(index(i));
                            DNDS_check_throw_info(row >= 0, "immersed extension target missing union row");
                            result.rows.push_back(row);
                            const auto x = view.CellCenter(index(i));
                            tPoint point = tPoint::Zero();
                            std::copy(x.begin(), x.end(), point.data());
                            query.points.push_back(point);
                            query.ranges.push_back(view.CellSide(index(i)));
                        }
                } });
            wall.Project(poses, queries, context);
            context->LocalStage([&]
                                {
                for (size_t b = 0; b < queries.size(); ++b)
                {
                    const auto &query = queries[b];
                    for (size_t i = 0; i < query.points.size(); ++i)
                    {
                        sites.push_back(poses[b].Site(query.hits[i], query.points[i], query.ranges[i], query.ranges[i]));
                        wall.CheckSupport(poses, b, sites.back());
                    }
                } });
            result.extension.emplace(CFV::ImmersedExtension::Prepare(space, active, sites, &numbering));
            update.remoteHistoryDonors += MPI::AllreduceValue<MPI::Reduction::Sum>(result.extension->Counters().remoteDonors, comm);
            return result;
        }

        // Fresh and retired are counted independently of adaptation. At the
        // old pose the overlap of any fluid and solid leaf must be empty.
        template <int dim>
        void Transfer(const CartesianDomainSource<dim> &old, const C::CartesianCellSpace<dim> &space,
                      const C::CellActivity &active, const C::CartesianCellNumbering &numbering,
                      const Array &accepted, const ImmersedWall::Sample &sample,
                      ImmersedWall::Replacement &out, ImmersedUpdate &update)
        {
            const auto &from = old.solid.Activity();
            const auto &context = space.Mesh().Topology().Context();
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
            const auto plan = CFV::CellAverageTransferPlan<dim>::Prepare(change, 1, old.numbering.get(), &numbering);
            sample.prepare();
            out.history = plan.TryApply({accepted}, 4, [&](size_t, const auto &route)
                                        { return sample.local(route); }, {}, {}, CFV::CellAverageTransferPlan<dim>::SampleOrder::Donor)
                              .value()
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

    std::vector<CFV::ImmersedValue> ImmersedStage::Extend(const Array &means, OptionalRef<Array> rate) const
    {
        if (!extension)
            return {};
        if (!rate)
            return extension->Apply(means, viscosity);
        auto result = extension->ApplyWithMomentumRate(means, *rate, viscosity);
        const auto &momentum = result.second;
        DNDS_check_throw_info(rows.size() == momentum.size(), "immersed stage target count changed");
        auto write = rate->Write();
        for (size_t i = 0; i < rows.size(); ++i)
        {
            for (int j = 0; j < 3; ++j)
                write.View()(rows[i], j) = momentum[i][j];
            write.View()(rows[i], 3) = 0;
        }
        return std::move(result.first);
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

    C::SourceMotion ImmersedWall::PassiveMotion(const DomainSettings &settings, real begin, real end)
    {
        return [&settings, begin, end](const std::string &binding, real radius)
        {
            const auto &control = settings.immersedWall;
            DNDS_check_throw_info(control.enabled && control.followBand > 0, "a moving passive source requires IBM followBand");
            for (const auto &solid : settings.mesh.cartesian.solids)
                if (binding == std::to_string(solid.id))
                    return MaterialMotion(control.Motion(solid.id), settings.mesh.dimension, begin, end, radius);
            DNDS_check_throw_info(false, "unknown passive IBM body " + binding);
            return C::SourcePose{};
        };
    }

    real ImmersedWall::MinimumPassiveCap(const DomainSettings &settings)
    {
        if (!settings.immersedWall.enabled || settings.immersedWall.followBand <= 0)
            return 0;
        const auto &cart = settings.mesh.cartesian;
        auto h = cart.side;
        for (int level = 0; level < cart.maximumLevel && h > cart.wallResolution; ++level)
            h *= .5;
        return h;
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
                                                    real time, ImmersedUpdate &update, bool place)
    {
        DNDS_check_throw_info(input.IsCartesian() && !input.Activity(), "immersed wall requires bare Cartesian geometry");
        return input.VisitSource([&](const auto &source) -> PreparedDomainGeometry
                                 {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed wall on unstructured mesh");
            else
            {
                auto space = source.space;
                const auto context = space.Mesh().Topology().Context();
                const auto &cart = settings.mesh.cartesian;
                const auto &control = settings.immersedWall;
                const int dim = settings.mesh.dimension;
                auto wall = std::make_shared<ImmersedWall>();
                auto passive=input.PassiveSizing();
                if(!passive && !cart.meshSizeSources.empty())
                {
                    passive=std::make_shared<C::PreparedMeshSizing>(dim,cart,context);
                    const auto restored=passive->Contributions(PassiveMotion(settings,time,time));
                    context->LocalStage([&]{
                        for(const auto &source:restored)DNDS_check_throw_info(source.cap>=MinimumPassiveCap(settings),
                            "restored passive source would change IBM travel scale");
                    });
                }
                const bool stationaryImport = input.ImportedWall() && control.Stationary();
                auto surfaces = C::ImmersedSurface::PrepareCatalog(dim, context, cart, input.ImportedWall(), stationaryImport);
                if (stationaryImport)
                    wall->stationary.emplace(C::StationaryWallSupport::Prepare(space, source.solid, *input.ImportedWall(),
                        surfaces.front().Body(), surfaces.front().Zone(), size_t(cart.wall.maximumFacetsPerRound)));
                context->LocalStage([&]
                                    {
                    for (size_t i = 0; i < surfaces.size(); ++i)
                    {
                        auto &surface = surfaces[i];
                        const auto &law = control.Motion(surface.Body());
                        const real radius = surface.RadiusAbout(tPointConstMap(law.center.data()));
                        const bool centered = !cart.solids.empty() && cart.solids[i].region.center == law.center;
                        wall->bodies.push_back({std::move(surface), RigidMotion(law, dim), radius, centered});
                    } });
                wall->finest = Finest(space);
                wall->viscosity = settings.equation.viscosity;
                wall->maximumTravel = control.maximumTravelFraction * wall->finest;
                DNDS_check_throw_info(!control.followBand || wall->finest <= cart.wallResolution, "unresolved moving wall band");
                if (wall->stationary)
                {
                    const auto &surface = wall->bodies.front().surface;
                    std::vector<uint8_t> fluid;
                    context->LocalStage([&] {
                        for (const auto &record : wall->stationary->Centers())
                            fluid.push_back(record.IsActive());
                    });
                    auto mask = surface.Mask(space, fluid, 1);
                    if (place)
                        if (auto change = Place(space, mask.Activity().Flags(), control.activeToInactiveWeight))
                        {
                            auto solid = RouteMask(space, source.solid, change->first, change->second);
                            mask = RouteMask(space, mask, change->first, change->second);
                            space = std::move(change->first);
                            wall->stationary.emplace(C::StationaryWallSupport::Prepare(space, solid, *input.ImportedWall(),
                                surface.Body(), surface.Zone(), size_t(cart.wall.maximumFacetsPerRound)));
                        }
                    wall->stationary->ValidateFaces(space, mask, settings.numerics.RHSIntegrationOrder(), settings.numerics.cfv.intOrder,
                                                    cart.wall.requireInteriorFaceVisibility);
                    wall->stationary->ReleaseSetup(settings.equation.rans.model != "none");
                    update.finestSide = wall->finest;
                    Count(mask, update);
                    return PreparedDomainGeometry(space, std::move(mask), std::move(wall),nullptr,input.ImportedWall(),passive);
                }
                const auto poses = wall->At(time, context);
                const C::ImmersedGeometry geometry(space,
                    std::vector<std::vector<C::ImmersedGeometryBody>>{GeometryBodies(*wall, poses)},
                    std::vector<real>{0}, CFV::ImmersedExtension::SupportRadius * wall->finest);
                auto mask = Mask(geometry, 0, cart, 1);
                if (place)
                    if (auto change = Place(space, mask.Activity().Flags(), control.activeToInactiveWeight))
                    {
                        mask = RouteMask(space, mask, change->first, change->second);
                        space = std::move(change->first);
                    }
                update.finestSide = wall->finest;
                Count(mask, update);
                return PreparedDomainGeometry(space, std::move(mask), std::move(wall),nullptr,input.ImportedWall(),passive);
            } });
    }

    std::optional<ImmersedWall::Replacement> ImmersedWall::Prepare(
        const PreparedDomainGeometry &geometry, const DomainSettings &settings, const Array &accepted,
        const std::function<Array()> &oldRate, const Sample &sample, real begin, real dt, real end,
        const TimeSettings &time, ImmersedUpdate &update) const
    {
        if (stationary)
        {
            update.finestSide = finest;
            geometry.VisitSource([&](const auto &source)
                                 {
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                    Count(source.solid, update); });
            return {};
        }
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
                Geom::Setup::ControlRecord bounds;
                context->LocalStage([&]
                                    {
                    bounds.Append(bodies.size());
                    for (const auto &body : bodies)
                    {
                        const real bound = body.motion.TravelUpper(begin, std::max(begin + dt, end), body.radius);
                        DNDS_check_throw_info(bound <= maximumTravel * (1 + 1e-12),
                                              "immersed wall travel exceeds maximumTravelFraction of the finest tree leaf");
                        for (real t : times) body.motion.ValidateTravelSample(begin, t, body.radius, bound);
                        body.motion.ValidateTravelSample(begin, begin + dt, body.radius, bound);
                        bounds.Append(uint64_t(body.surface.Body()));
                        bounds.Append(C::SolidDetail::Bits(bound));
                        update.travelBound = std::max(update.travelBound, bound);
                    } });
                bounds.Agree(context);
                const auto &cart = settings.mesh.cartesian;
                if (settings.immersedWall.followBand > 0)
                {
                    CartesianMeshSettings posed;
                    context->LocalStage([&] { posed = Sizing(settings, end); });
                    space = C::UpdateAnalyticalSizing(space, posed,geometry.PassiveSizing().get(),PassiveMotion(settings,begin,end), false);
                    DNDS_check_throw_info(Finest(space) == finest, "moving wall sizing changed the finest travel scale");
                }
                const auto poses = Stages(times, context);
                std::vector<std::vector<C::ImmersedGeometryBody>> samples;
                std::vector<real> travel;
                context->LocalStage([&]
                                    {
                    for (size_t j = 0; j < times.size(); ++j)
                    {
                        samples.push_back(GeometryBodies(*this, poses[j]));
                        travel.push_back(times[j] == begin ? update.travelBound : 0);
                    } });
                const auto makeInterval = [&](const auto &candidate)
                {
                    return C::ImmersedGeometry(candidate, samples, travel,
                                               CFV::ImmersedExtension::SupportRadius * finest);
                };
                auto intervalStorage = makeInterval(space);
                if (auto change = Place(space, intervalStorage.Support(), settings.immersedWall.activeToInactiveWeight))
                {
                    space = std::move(change->first);
                    intervalStorage = makeInterval(space);
                }
                const auto &interval = intervalStorage;
                const bool regrid = MPI::AllreduceValue<MPI::Reduction::Max>(
                    int(!space.Cells().SameOrder(source.space.Cells())), comm);
                const auto &start = interval.Phase(0).owner, &last = interval.Phase(interval.Samples() - 1).owner;
                // Preserve the exact endpoint tie check at the unsnapped time.
                if (end != begin + dt)
                {
                    const auto rawPoses = At(begin + dt, context);
                    const auto raw = C::ClassifyImmersedGeometry(space, GeometryBodies(*this, rawPoses), 0,
                                                                 CFV::ImmersedExtension::SupportRadius * finest);
                    context->LocalStage([&]
                                        { DNDS_check_throw_info(raw.owner == last, "exact output time crosses an immersed center. Use the exact target interval"); });
                }
                const auto n = start.size();
                const auto &initial = interval.Activity(0);
                const auto &support = interval.Support();
                std::vector<uint8_t> needed(n);
                for (size_t row = 0; row < n; ++row)
                {
                    update.fresh += !initial[row] && last[row] < 0;
                    update.retired += initial[row] && last[row] >= 0;
                    for (size_t j = 1; j < interval.Samples(); ++j)
                        needed[row] |= interval.Activity(j)[row];
                }
                update.fresh = MPI::AllreduceValue<MPI::Reduction::Sum>(update.fresh, comm);
                update.retired = MPI::AllreduceValue<MPI::Reduction::Sum>(update.retired, comm);
                std::vector<int> different(interval.Samples());
                for (size_t j = 0; j + 1 < interval.Samples(); ++j)
                    different[j] = interval.Phase(j).owner != last;
                MPI::AllreduceInPlace<MPI::Reduction::Max, int>({different.data(), different.size()}, comm);
                update.stageMaskChanges = std::accumulate(different.begin() + 1, different.end(), index(0));
                int supportChanged = regrid;
                if (!regrid)
                {
                    context->LocalStage([&] {
                        DNDS_check_throw_info(source.numbering, "immersed source missing numerical numbering");
                        for (size_t row = 0; row < n; ++row)
                            supportChanged |= (source.numbering->LeafToCell(index(row)) >= 0) != bool(support[row]);
                    });
                    supportChanged = MPI::AllreduceValue<MPI::Reduction::Max>(supportChanged, comm);
                }
                if (!regrid && !supportChanged && !different.front() && !update.stageMaskChanges)
                {
                    Count(source.solid, update);
                    return std::nullopt;
                }
                const auto numbering = interval.BuildNumbering();
                const auto generation = source.solid.Generation() + 1;
                auto mask = Mask(interval, interval.Samples() - 1, cart, generation);
                Count(mask, update);
                Replacement out{PreparedDomainGeometry(space, mask, geometry.Immersed(),nullptr,geometry.ImportedWall(),geometry.PassiveSizing()).WithCartesianNumbering(numbering), {}, {}, {}};
                if (!backwardEuler)
                    out.initialRate.emplace(oldRate());
                const C::CellActivity atStart(space.Cells(), initial);
                if (regrid)
                    Transfer(source, space, atStart, numbering, accepted, sample, out, update);
                else
                    context->LocalStage([&]
                    {
                        // An unchanged tree needs only a local gather. Carry the
                        // start-fluid rows and leave fresh rows for extension.
                        DNDS_check_throw_info(initial == source.solid.Activity().Flags(),
                                              "immersed start mask differs from accepted endpoint");
                        const auto copy = [&](const Array &input)
                        {
                            DNDS_check_throw_info(input.RowCount() == source.numbering->Cells().NumOwned() &&
                                                  input.Layout().Width() == 4, "immersed history row layout changed");
                            Array result(Runtime::RowLayout::Dense(numbering.Cells().NumOwned(), 4));
                            const auto read = input.Read();
                            auto write = result.Write();
                            const auto in = read.View();
                            const auto dst = write.View();
                            for (index cell = 0; cell < result.RowCount(); ++cell)
                            {
                                const auto leaf = numbering.CellToLeaf(cell);
                                const auto row = source.numbering->LeafToCell(leaf);
                                DNDS_check_throw_info(!initial[leaf] || (row >= 0 && row < input.RowCount()),
                                                      "immersed start-fluid leaf has no accepted history");
                                for (int k = 0; k < 4; ++k)
                                    dst(cell, k) = initial[leaf] ? in(row, k) : 0;
                            }
                            return result;
                        };
                        out.history = copy(accepted);
                        if (out.initialRate)
                            out.initialRate = copy(*out.initialRate);
                    });
                const auto prior = Extension(space, atStart, *this, poses.front(), start, needed, numbering, update, true, !backwardEuler);
                const auto history = prior.Extend(out.history, out.initialRate ? OptionalRef<Array>(*out.initialRate) : nullptr);
                prior.WriteMeans(out.history, history);
                if (backwardEuler)
                    return out;

                // DIRK consumes earlier rates in method order. DITR also
                // consumes the other stage on every nonlinear sweep.
                out.stages.resize(coupled ? 2 : interval.Samples());
                for (size_t j = 1; j < interval.Samples(); ++j)
                {
                    auto active = different[j] ? Mask(interval, j, cart, generation + j) : mask;
                    std::fill(needed.begin(), needed.end(), 0);
                    for (size_t k = coupled ? 1 : j + 1; k < interval.Samples(); ++k)
                        if (k != j)
                            for (size_t row = 0; row < n; ++row)
                                needed[row] |= interval.Activity(k)[row];
                    auto &entry = out.stages[coupled ? j - 1 : j];
                    entry = Extension(space, active.Activity(), *this, poses[j], interval.Phase(j).owner, needed, numbering, update,
                                      coupled && j + 1 == interval.Samples(), true);
                    if (different[j])
                        entry.geometry = PreparedDomainGeometry(space, std::move(active), geometry.Immersed(), nullptr, geometry.ImportedWall(), geometry.PassiveSizing()).WithCartesianNumbering(numbering);
                }
                return out;
            } });
    }
}
