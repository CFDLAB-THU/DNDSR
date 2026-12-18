#include "TreeOversetRuntime.hpp"
#include "OversetResume.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Geom/TreeOverset/OversetFaceGeometryPlan.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <algorithm>

namespace DNDS::Cauchy
{
    namespace
    {
        namespace O = Geom::TreeOverset;
        namespace CT = Geom::Cartesian;
        namespace DT = Geom::DyadicTree;
        namespace R = Runtime;
        using Sources = std::vector<std::optional<PreparedDomainGeometry>>;

        // A wall patch and a visible interior point form one solid simplex
        // (or pyramid). The FG cell and the seed must be on opposite sides.
        O::MaterialCell SolidPiece(int dim, uint32_t body, index parent, index slot,
                                   Geom::tSmallCoords face, Geom::tPoint fluid, Geom::tPoint seed)
        {
            O::MaterialCell piece;
            piece.body = body;
            piece.role = O::MaterialRole::Solid;
            DNDS_check_throw_info(slot >= 0 && slot < 8 && parent >= 0 && parent <= (INT64_MAX - slot) / 8,
                                  "invalid persistent wall parent");
            piece.persistentId = parent * 8 + slot;
            const auto count = face.cols();
            DNDS_check_throw_info(dim == 2 ? count == 2 : count == 3 || count == 4, "expected P1 wall facets");
            piece.type = dim == 2 ? Geom::Elem::Tri3 : count == 3 ? Geom::Elem::Tet4
                                                                  : Geom::Elem::Pyramid5;
            const Geom::tPoint edge = face.col(1) - face.col(0);
            Geom::tPoint normal(-edge[1], edge[0], 0);
            if (dim == 3)
                normal = edge.cross(Geom::tPoint(face.col(2) - face.col(0)));
            const real sign = normal.dot(seed - face.col(0));
            DNDS_check_throw_info(sign * normal.dot(fluid - face.col(0)) < 0,
                                  "treeOverset solidPoint must see every wall facet from inside the solid");
            if (sign < 0)
                face.col(0).swap(face.col(count == 4 ? 3 : 1));
            if (sign < 0 && count == 4)
                face.col(1).swap(face.col(2));
            std::copy_n(face.data(), 3 * count, piece.coordinates.data());
            std::copy_n(seed.data(), 3, piece.coordinates.data() + 3 * count);
            piece.Validate(dim);
            return piece;
        }

        O::NativeForeground PrepareForeground(ssp<Geom::UnstructuredMesh> mesh, int dim,
                                              const TreeForegroundSettings &settings,
                                              uint32_t body, std::vector<O::MaterialCell> &solid)
        {
            const auto wall = [&](int zone)
            { return std::find(settings.wallZones.begin(), settings.wallZones.end(), zone) != settings.wallZones.end(); };
            const auto comm = mesh->getMPI().comm;
            const int hasDistance = MPI::AllreduceValue<MPI::Reduction::Min>(int(mesh->HasNodeWallDist()), comm);
            // A single filled patch has no competitors and no solid to reserve.
            const bool hasWall = !settings.wallZones.empty();
            if (hasWall && !hasDistance)
                mesh->BuildNodeWallDist(wall);
            const auto nodes = mesh->Entities(Geom::EntityKind::Node);
            const auto cells = mesh->Entities(Geom::EntityKind::Cell);
            R::Array<real> nodal(R::RowLayout::Dense(nodes.NumOwned(), 2));
            R::Array<real> error(R::RowLayout::Dense(cells.NumOwned(), 1));
            std::vector<index> counts(settings.wallZones.size() + settings.farZones.size());
            R::CommunicationDetail::LocalStage(comm, true, [&]
                                               {
                auto requirements = Geom::MeshReadRequirements::CellFlux();
                requirements.wallDistance = hasWall;
                const auto lease = mesh->AcquireRead(requirements);
                const auto view = lease.HostView();
                auto n = nodal.Write(), e = error.Write();
                for (index node = 0; node < nodes.NumOwned(); ++node)
                {
                    n.View()(node, 0) = hasWall ? view.NodeWallDist(node).norm() : 0;
                    n.View()(node, 1) = hasWall ? settings.nodalDistanceError + 1e-10 : 0;
                }
                const Geom::tPoint seed = Eigen::Map<const Geom::tPoint>(settings.solidPoint.data());
                for (index cell = 0; cell < cells.NumOwned(); ++cell)
                {
                    Geom::tSmallCoords coords;
                    view.GetCoordsOnCell(cell, coords);
                    real diameter2 = 0;
                    for (index a = 0; a < coords.cols(); ++a)
                        for (index b = 0; b < a; ++b)
                            diameter2 = std::max(diameter2, (coords.col(a) - coords.col(b)).squaredNorm());
                    // For nonnegative P1 weights, the weighted mean squared
                    // radius equals half the mean squared pairwise distance.
                    e.View()(cell, 0) = hasWall ? std::sqrt(.5 * diameter2) : 0;
                    const auto faces = view.CellFaces(cell);
                    for (index slot = 0; slot < index(faces.size()); ++slot)
                    {
                        const auto face = faces[slot];
                        const int zone = view.GetFaceZone(face);
                        if (wall(zone))
                        {
                            ++counts[std::find(settings.wallZones.begin(), settings.wallZones.end(), zone) - settings.wallZones.begin()];
                            Geom::tSmallCoords facet;
                            view.GetCoordsOnFace(face, facet);
                            solid.push_back(SolidPiece(dim, body, mesh->OriginalEntityId(Geom::EntityKind::Cell, cell),
                                                       slot, facet, coords.rowwise().mean(), seed));
                        }
                        const auto far = std::find(settings.farZones.begin(), settings.farZones.end(), zone);
                        if (far != settings.farZones.end())
                            ++counts[settings.wallZones.size() + (far - settings.farZones.begin())];
                    }
                } }, "another rank rejected the solid or distance field");
            MPI_Allreduce(MPI_IN_PLACE, counts.data(), int(counts.size()), MPI_INT64_T, MPI_SUM, comm);
            DNDS_check_throw_info(*std::min_element(counts.begin(), counts.end()) > 0, "treeOverset wall or far zone is empty");
            O::NativeForeground result;
            result.mesh = mesh;
            result.fields.Add(*mesh, "distance", Geom::EntityKind::Node, std::make_shared<Geom::EntityField<real>>(nodes, nodal));
            result.fields.Add(*mesh, "error", Geom::EntityKind::Cell, std::make_shared<Geom::EntityField<real>>(cells, error));
            return result;
        }

        struct Lane
        {
            std::vector<VolumeReceiver> rows;
            std::vector<Geom::DonorPointMatch> matches;
        };

        template <int dim>
        struct RuntimeOwner final : TreeOversetRuntime
        {
            using Manager = O::TreeOversetManager<dim>;
            using Active = O::ActiveAssembly<dim>;
            using Background = std::optional<CartesianDomainSource<dim>>;
            struct Frame
            {
                Active active;
                Background bg;
                real begin = 0, end = 0;
                std::optional<O::FaceSamplingLayout<dim>> layout;
                uint64_t sizeVersion = 0;
            };

            ssp<R::CommunicationContext> context;
            Manager manager;
            std::vector<index> ids;
            std::vector<int> ranks;
            std::vector<std::vector<int32_t>> farZones;
            std::shared_ptr<const Frame> current;

            explicit RuntimeOwner(ssp<R::CommunicationContext> coupling)
                : context(std::move(coupling)), manager(context) {}

            using Plan = O::OversetFaceGeometryPlan<dim>;
            real EndTime() const override
            {
                return current->end > current->begin ? current->end : std::numeric_limits<real>::infinity();
            }

            Json Checkpoint(const SimulationConfig &config, real time) const override
            {
                const auto &epoch = current->active.AssemblyEpoch();
                Json bodies = Json::array();
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                {
                    const auto &settings = config.Domains()[ids[i]].settings;
                    RigidMotion provider(settings.motion, dim);
                    const auto &motion = epoch.Motion().Bodies()[i];
                    Json samples = Json::array();
                    for (real t : {current->begin, time, current->end})
                    {
                        const auto sample = provider.Sample(t);
                        samples.push_back({{"center", sample.center}, {"orientation", sample.orientation}, {"velocity", sample.velocity}, {"omega", sample.angularVelocity}});
                    }
                    bodies.push_back({{"external", bool(settings.motion.trajectory)}, {"revision", motion.revision}, {"travel", motion.travelUpper}, {"samples", std::move(samples)}});
                }
                return {{"format", 1}, {"epoch", epoch.Id()}, {"time", time}, {"begin", current->begin}, {"end", current->end}, {"nextPending", time + 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(time)) >= EndTime()}, {"sizeVersion", current->sizeVersion}, {"partition", OversetPartitionRecord(epoch.Policy())}, {"lastMigration", epoch.LastMigration().value_or(UINT64_MAX)}, {"bodies", std::move(bodies)}};
            }

            static real StageTime(real begin, real end, real fraction)
            {
                return fraction == 1 ? end : begin + (end - begin) * fraction;
            }

            std::vector<O::BodyMotion> Motion(const SimulationConfig &config, real begin, real end) const
            {
                std::vector<O::BodyMotion> result;
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                {
                    const auto &body = config.TreeOverset()->foreground[i];
                    const RigidMotion provider(config.Domains()[ids[i]].settings.motion, dim);
                    auto &motion = result.emplace_back();
                    motion.referenceRadius = body.motionRadius;
                    motion.path.dimension = dim;
                    context->LocalStage([&]
                                        {
                        const auto start = provider.Sample(begin);
                        std::copy_n(start.center.begin(), dim, motion.path.center.data());
                        motion.travelUpper = provider.TravelUpper(begin, end, body.motionRadius);
                        motion.revision = provider.Settings().trajectory ? provider.Settings().trajectory->revision : 1;
                        motion.absolutePose = [provider, begin, end](real fraction)
                        {
                            const real time = StageTime(begin, end, fraction);
                            return Geom::ElementsGeometry::RigidPose::FromQuaternion(
                                provider.Sample(time).orientation, provider.At(time).pose.translation);
                        }; });
                }
                return result;
            }

            void CheckSamples(const SimulationConfig &config, real time, const Frame *frame = nullptr) const
            {
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                {
                    std::array<uint64_t, 21> bits{};
                    context->LocalStage([&]
                                        {
                        const RigidMotion provider(config.Domains()[ids[i]].settings.motion, dim);
                        const auto p = provider.Sample(time);
                        if (frame)
                        {
                            const auto &motion=frame->active.AssemblyEpoch().Motion().Bodies()[i];
                            provider.ValidateTravelSample(frame->begin,time,motion.referenceRadius,motion.travelUpper);
                        }
                        size_t k = 0;
                        for (const auto &v : {p.center, p.velocity, p.angularVelocity})
                            for (auto x : v)
                                bits[k++] = O::RealBits(x);
                        for (auto x : p.orientation)
                            bits[k++] = O::RealBits(x);
                        for (const auto &extra:{p.acceleration,p.angularAcceleration})
                        {
                            bits[k++]=bool(extra);
                            for (auto x:extra.value_or(Vector3{})) bits[k++]=O::RealBits(x);
                        } });
                    Geom::Setup::AgreeControl(context, bits);
                }
            }

            std::vector<Lane> Locate(const SimulationConfig &config, const Frame &frame, real time,
                                     ssp<Plan> &plan, std::unordered_map<index, int> &bgZones,
                                     OversetDiagnostics &diagnostics) const
            {
                const auto &group = *config.TreeOverset();
                const size_t bodies = group.foreground.size();
                real lambda = 0;
                if (frame.end > frame.begin)
                {
                    const real eps = 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(frame.end));
                    DNDS_check_throw_info(time >= frame.begin - eps && time <= frame.end + eps,
                                          "requested stage outside the admitted overset interval");
                    lambda = std::clamp((time - frame.begin) / (frame.end - frame.begin), real(0), real(1));
                    CheckSamples(config, StageTime(frame.begin, frame.end, lambda), &frame);
                }
                plan = std::make_shared<Plan>(Plan::Prepare(*frame.layout, lambda, O::RealBits(time), 65536, false));
                std::vector<Lane> lanes(2 * bodies);
                context->LocalStage([&]
                                    {
                    const auto &samples = plan->Layout().Samples();
                    const auto &locations = plan->Donors().Locations();
                    for (size_t i = 0; i < samples.size(); ++i)
                    {
                        const auto &sample = samples[i];
                        const auto &location = locations.at(i);
                        const auto face = sample.receiver.incidence.face;
                        if (sample.domain == bodies)
                        {
                            const int zone = location.solid ? group.exposedWallZone : 0;
                            DNDS_check_throw_info(!location.solid || zone > 0, "exposed background wall needs exposedWallZone");
                            DNDS_check_throw_info(bgZones.emplace(face, zone).first->second == zone,
                                                  "mixed fluid and solid samples at BG face "+std::to_string(face)+" sample "+std::to_string(sample.sample));
                        }
                        if (location.solid)
                        {
                            DNDS_check_throw_info(sample.domain == bodies, "foreground receiver lies inside a solid");
                            ++diagnostics.solidSamples;
                            continue;
                        }
                        auto &lane = lanes.at(sample.domain == bodies ? 2 * location.donorDomain : 2 * sample.domain + 1);
                        lane.rows.push_back({sample.receiver.cell, face, sample.sample - 1});
                        auto match = location.match;
                        match.donorRank = ranks.at(match.donorRank);
                        lane.matches.push_back(match);
                    } });
                return lanes;
            }

            std::vector<VolumeConnection> Connect(const DomainPlacement &placement, const Frame &frame, real time,
                                                  const ssp<Plan> &plan, std::vector<Lane> &lanes) const
            {
                const auto &epoch = frame.active.AssemblyEpoch();
                const size_t bodies = ids.size() - 1;
                std::vector<VolumeConnection> result;
                for (size_t i = 0; i < lanes.size(); ++i)
                {
                    const size_t donor = i % 2 ? bodies : i / 2;
                    const size_t receiver = i % 2 ? i / 2 : bodies;
                    std::optional<Geom::EntitySpace> cells;
                    if (donor == bodies)
                    {
                        if (frame.bg)
                            cells = frame.bg->space.Cells();
                    }
                    else if (frame.active.Foreground()[donor])
                        cells = frame.active.Foreground()[donor]->Cells();
                    auto route = Geom::DistributedDonorPointRoute::Prepare(placement.ControlContext(), std::move(cells), std::move(lanes[i].matches), plan, [plan]
                                                                           { plan->Donors().Validate(); }, [epoch, donor, bodies](index cell)
                                                                           { return donor == bodies ? epoch.BackgroundCells().OwnedRouteCellId(cell)
                                                                                                    : epoch.Snapshots()[donor]->cells.at(cell).persistentId; }, {uint64_t(ids[donor]), epoch.Id(), O::RealBits(time), i + 1}, true);
                    result.push_back({ids[donor], ids[receiver], std::move(lanes[i].rows), std::move(route)});
                }
                return result;
            }

            std::vector<VolumeConnection> Routes(const SimulationConfig &config, const DomainPlacement &placement, real time) const override
            {
                ssp<Plan> plan;
                std::unordered_map<index, int> zones;
                OversetDiagnostics diagnostics;
                auto lanes = Locate(config, *current, time, plan, zones, diagnostics);
                return Connect(placement, *current, time, plan, lanes);
            }

            // The BG has no fitted physical faces of its own. Publish each
            // no-slip facet once to a BG member. The standard distributed
            // Cartesian distance search owns the spatial queries and halos.
            using Patches = std::vector<std::array<real, 9>>;
            std::shared_ptr<const Patches> FittedWalls(const SimulationConfig &config, const DomainPlacement &placement,
                                                       const Active &active, real time) const
            {
                const auto &background = config.Domains()[ids.back()];
                if (background.settings.equation.rans.model == "none")
                    return {};
                const auto &members = placement.Group(ids.back()).ranks;
                const auto &control = placement.ControlContext();
                Patches local;
                const auto &epoch = active.AssemblyEpoch();
                control->LocalStage([&]
                                    {
                    for (size_t b = 0; b + 1 < ids.size(); ++b)
                    {
                        const auto &mesh = epoch.Foreground()[b].mesh;
                        if (!mesh)
                            continue;
                        const auto &settings = config.Domains()[ids[b]].settings;
                        const auto pose = RigidMotion(settings.motion, dim).At(time).pose;
                        const auto read = mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
                        const auto view = read.HostView();
                        const auto count = mesh->Entities(Geom::EntityKind::Cell).NumOwned();
                        for (index i = 0; i < count; ++i)
                            for (const auto face : view.CellFaces(i))
                            {
                                const auto zone = view.GetFaceZone(face);
                                if (!Geom::FaceIDIsExternalBC(zone))
                                    continue;
                                const auto found = settings.boundaries.find(std::to_string(zone));
                                if (found == settings.boundaries.end() || found->second.kind != "noSlipWall")
                                    continue;
                                Geom::tSmallCoords points;
                                view.GetCoordsOnFace(face, points);
                                DNDS_check_throw_info(dim == 2 ? points.cols() == 2 : (points.cols() == 3 || points.cols() == 4),
                                                      "invalid fitted RANS wall facet");
                                for (index j = 0; j < points.cols(); ++j)
                                    points.col(j) = pose.Apply(points.col(j));
                                const auto append = [&](Geom::tPoint a, Geom::tPoint b, Geom::tPoint c)
                                {
                                    std::array<real, 9> patch;
                                    std::copy_n(a.data(), 3, patch.data());
                                    std::copy_n(b.data(), 3, patch.data() + 3);
                                    std::copy_n(c.data(), 3, patch.data() + 6);
                                    local.push_back(patch);
                                };
                                if constexpr (dim == 2)
                                    append(points.col(0), points.col(1), Geom::tPoint::Zero());
                                else if (points.cols() == 3)
                                    append(points.col(0), points.col(1), points.col(2));
                                else
                                {
                                    const Geom::tPoint center = points.rowwise().mean();
                                    for (int j = 0; j < 4; ++j)
                                        append(points.col(j), points.col((j + 1) % 4), center);
                                }
                            }
                    } });
                // Preserve locality under common SFC placement. A disjoint
                // configuration scatters the additional patches across BG ranks.
                if (members.size() == size_t(placement.Size()))
                    return std::make_shared<Patches>(std::move(local));
                std::vector<std::vector<index>> targets(placement.Size());
                R::Array<real> coordinates(R::RowLayout::Dense(local.size(), 3 * dim));
                {
                    auto write = coordinates.Write();
                    for (index row = 0; row < index(local.size()); ++row)
                    {
                        targets[members[(row + placement.Rank()) % members.size()]].push_back(row);
                        for (int j = 0; j < 3 * dim; ++j)
                            write.View()(row, j) = local[row][j];
                    }
                }
                const auto batch = R::SparseBatchExchange::Build(control, index(local.size()), std::move(targets));
                const auto received = batch.Exchange(coordinates);
                const auto read = received.Read();
                auto result = std::make_shared<Patches>(received.RowCount());
                for (index row = 0; row < received.RowCount(); ++row)
                    for (int j = 0; j < 3 * dim; ++j)
                        (*result)[row][j] = read.View()(row, j);
                return result;
            }

            std::vector<VolumeConnection> Project(const SimulationConfig &config, const DomainPlacement &placement,
                                                  Sources &sources, OversetDiagnostics &diagnostics,
                                                  Frame &frame, bool adapted, real acceptedTime) const
            {
                const auto &group = *config.TreeOverset();
                const auto bodies = group.foreground.size();
                const auto background = ids.back();
                auto &bg = frame.bg;
                const auto &active = frame.active;
                const auto &epoch = active.AssemblyEpoch();
                using Tree = DT::DistributedDyadicTree<dim>;
                diagnostics.epoch = epoch.Id();
                diagnostics.deferredForeground = epoch.Masks().Counters().handoff.deferredForeground;
                const auto &mask = epoch.Masks().Counters();
                diagnostics.heldActive = mask.heldActiveBackground;
                diagnostics.atRisk = mask.handoff.atRiskBackground;
                diagnostics.suppressed = mask.handoff.suppressedBackground;
                diagnostics.unsupportedSites = mask.handoff.unsupportedSites;
                diagnostics.assemblies = epoch.Counters().assemblies;
                diagnostics.repartitioned = epoch.Decision().action == O::PartitionAction::Repartition;
                diagnostics.migrated = epoch.Migration().Total();
                diagnostics.migratedForegroundCells = epoch.Counters().migratedForegroundCells;
                diagnostics.imbalanceBefore = epoch.BeforePlacement().imbalance;
                diagnostics.imbalance = epoch.Placement().imbalance;
                diagnostics.rhoBefore = epoch.BeforePlacement().rho;
                diagnostics.rho = epoch.Placement().rho;
                diagnostics.rhoAnchorBefore = epoch.BeforePlacement().rhoAnchor;
                diagnostics.rhoAnchor = epoch.Placement().rhoAnchor;
                const auto &counters = epoch.Counters();
                for (const auto &pass : counters.overlays)
                    diagnostics.overlayBytes += pass.headers.sentBytes + pass.geometrySentBytes;
                for (const auto &pass : counters.partitionPasses)
                    diagnostics.partitionBytes += pass.anchorWeights.sentBytes + pass.anchorCodeSentBytes;
                diagnostics.solidAndBackgroundBytes = counters.solidMigration.sentBytes + counters.backgroundMigration.sentBytes;

                // A large requested overlap can make the whole-cell cover
                // certificate fail even deep inside a body. Reject an unresolved
                // wall instead of placing a fluid unknown at a solid center.
                context->LocalStage([&]
                                    {
                    const auto &overlay=epoch.Masks().Overlay();
                    const auto &repeated = epoch.Masks().RepeatedDeferralRows();
                    for (const size_t row : epoch.Masks().DeferredForegroundRows())
                    {
                        const auto &cell = overlay.Owned().at(row);
                        const bool again = std::binary_search(repeated.begin(), repeated.end(), row);
                        diagnostics.deferrals.push_back({ids.at(cell.body), cell.persistentId, again});
                        DNDS_check_throw_info(!again || !group.rejectRepeatedDeferral,
                                              "repeated FG deferral for domain " + group.foreground.at(cell.body).domain +
                                              " material cell " + std::to_string(cell.persistentId));
                    }
                    const auto membership=overlay.ReadLeafSupport();
                    const auto cells=active.Background().AcquireRead();
                    const auto mesh=epoch.Background().AcquireRead();
                    const auto activeView=cells.HostView();
                    const auto meshView=mesh.HostView();
                    const O::RootGeometry<dim> world(overlay.Root(),overlay.Tree().Topology().Height());
                    for (index i=0;i<activeView.ownedCells;++i)
                    {
                        if (!activeView.IsActive(i)) continue;
                        for (auto entry:membership.View()[i])
                        {
                            const auto &cell=overlay.Support()[entry].material;
                            if (cell.role!=O::MaterialRole::Solid) continue;
                            if (group.motionInterval>0)
                            {
                                // No IBM closure is available. Exclude the
                                // complete swept solid, including sub-cell
                                // intersections missed by a center test.
                                const auto box=world.CellBounds(overlay.Tree().OwnedNode(i));
                                const auto padded=world.Expand(box,group.foreground[cell.body].displacement);
                                DNDS_check_throw_info(overlay.Geometry(cell).ClipCellBox(padded).status==Geom::ElementsGeometry::QueryStatus::Outside,
                                                      "active BG leaf may intersect a swept solid. Refine the fitted overlap");
                                continue;
                            }
                            const auto center=meshView.CellCenter(i);
                            Geom::tPoint point=Geom::tPoint::Zero();
                            std::copy_n(center.begin(),dim,point.data());
                            DNDS_check_throw_info(cell.Geometry().PointCell(epoch.Masks().Overlay().Poses()[cell.body].Inverse(Geom::ElementsGeometry::GeometryPoint::FromCoordinates(point))).status==Geom::ElementsGeometry::QueryStatus::Outside,
                                "active BG center in unresolved solid of foreground "+std::to_string(cell.body)+
                                " at local leaf "+std::to_string(i)+". Refine the background or reduce the overlap");
                        }
                    } });
                auto layout = O::FaceSamplingLayout<dim>::Build(active, 1, [&](uint32_t d, const auto &, Geom::Elem::ElemType type)
                                                                {
                    std::vector<O::FacialSamplePoint> points(1);
                    const auto &numerics = config.Domains()[ids[d]].settings.numerics;
                    if (numerics.reconstruction == "variational")
                    {
                        const Geom::Elem::Quadrature rule(Geom::Elem::Element{type}, numerics.RHSIntegrationOrder());
                        for (int q = 0; q < rule.GetNumPoints(); ++q)
                            points.push_back({false, std::get<0>(rule.GetQuadraturePointInfo(q)), 1});
                    }
                    return points; }, true);
                if (group.motionInterval > 0)
                    context->LocalStage([&]
                                        {
                        for (size_t b = 0; b < bodies; ++b)
                        {
                            if (!epoch.Foreground()[b].mesh)
                                continue;
                            const auto &zones = group.foreground[b].wallZones;
                            const auto read = epoch.Foreground()[b].mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
                            const auto mesh = read.HostView();
                            const auto mask = active.Foreground()[b]->AcquireRead();
                            const auto cells = mask.HostView();
                            for (index row = 0; row < cells.ownedCells; ++row)
                                if (!cells.IsActive(row))
                                    for (auto face : mesh.CellFaces(row))
                                        DNDS_check_throw_info(std::find(zones.begin(), zones.end(), mesh.GetFaceZone(face)) == zones.end(),
                                                              "moving overset exposed a fitted wall without an immersed boundary model");
                        } });
                const auto fittedWalls = FittedWalls(config, placement, active, acceptedTime);
                frame.layout.emplace(std::move(layout));
                std::unordered_map<index, int> bgZones;
                ssp<Plan> plan;
                auto lanes = Locate(config, frame, acceptedTime, plan, bgZones, diagnostics);
                context->LocalStage([&]
                                    {
                    for (size_t b = 0; b < bodies; ++b)
                        if (epoch.Foreground()[b].mesh)
                            sources[ids[b]] = PreparedDomainGeometry(epoch.Foreground()[b].mesh)
                                .WithActivity(*active.Foreground()[b], farZones[b].front()); });
                O::RunForegroundDomain(context, bool(bg), [&]
                                       {
                    const auto domainContext = bg->space.Mesh().Topology().Context();
                    if (diagnostics.repartitioned || adapted)
                    {
                        auto replacement = Tree::FromOwnedArray(domainContext, epoch.Background().Topology().Topology().Height(), epoch.Background().Topology().Codec().Ordering(),
                                                                epoch.Background().Topology().OwnedKeys());
                        const auto space = CT::CartesianCellSpace<dim>::Build(bg->space.Mesh().Rebuilt(std::move(replacement)));
                        bg = CartesianDomainSource<dim>{space, CT::CartesianSolidMask<dim>::Prepare(space, {})};
                    }
                    std::vector<uint8_t> mask(bg->space.Cells().NumOwned());
                    const auto activity = active.Background().AcquireRead();
                    const auto original = activity.HostView();
                    domainContext->LocalStage([&]
                    {
                        DNDS_check_throw_info(original.ownedCells == index(mask.size()), "background placement changed");
                        for (index cell = 0; cell < original.ownedCells; ++cell)
                        {
                            DNDS_check_throw_info(bg->space.Mesh().Topology().OwnedNode(cell) == epoch.Background().Topology().OwnedNode(cell),
                                                  "background SFC order changed");
                            mask[cell] = original.IsActive(cell);
                        }
                    });
                    O::InactiveBoundaryPolicy policy;
                    policy.kind = O::InactiveBoundaryPolicy::Kind::Classified;
                    policy.identity = 1;
                    policy.oversetZone = group.interfaceZone;
                    policy.physicalZone = [&](index, index face, index) { return bgZones.at(face); };
                    const auto &mesh = bg->space.Mesh();
                    const auto read = mesh.AcquireRead();
                    auto projection = O::ActiveCellFaces::Prepare(domainContext, bg->space.Cells(), read.HostView().Incidence(),
                        std::move(mask), {}, mesh.Publication(), active.Publication(), [active] { active.Validate(); }, policy);
                    sources[background] = PreparedDomainGeometry(bg->space, bg->solid, {}, fittedWalls).WithActivity(std::move(projection), group.interfaceZone,epoch.Masks().BackgroundAge()); }, "background active topology failed on a domain member");

                auto result = Connect(placement, frame, acceptedTime, plan, lanes);
                for (auto id : ids)
                    if (sources[id])
                    {
                        const auto &faces = *sources[id]->Activity();
                        diagnostics.owned += faces.Cells().NumOwned();
                        diagnostics.active += faces.NumActiveOwned();
                        diagnostics.receivers += faces.NumReceivers();
                    }
                return result;
            }

            void Publish(typename Manager::PreparedOversetUpdate &prepared, std::shared_ptr<Frame> next)
            {
                prepared.AttachConsumer(next, [next]
                                        { next->active.Validate(); });
                prepared.Commit();
                current = std::move(next);
            }

            void Update(const SimulationConfig &config, const DomainPlacement &placement, const OversetUpdateRequest &request,
                        OversetDiagnostics &diagnostics, real acceptedTime, const PrepareConsumer &consume) override
            {
                const auto start = MPI_Wtime();
                const auto &group = *config.TreeOverset();
                const auto &epoch = current->active.AssemblyEpoch();
                context->LocalStage([&]
                                    {
                    DNDS_check_throw_info(!request.partition || group.placement == "weightedSFC",
                                          "joint partition control requires weightedSFC placement");
                    DNDS_check_throw_info(!request.size || !request.size->settings.redistributeRefinement ||
                                          placement.Group(ids.back()).ranks.size() == ranks.size(),
                                          "refinement redistribution requires all coupling ranks in the background"); });
                const auto begin = current->end, end = real(epoch.Id() + 2) * group.motionInterval;
                if (group.motionInterval > 0)
                {
                    DNDS_check_throw_info(std::isfinite(end) && end > begin, "overset interval clock exhausted");
                    CheckSamples(config, begin);
                    CheckSamples(config, end);
                }
                const auto motion = group.motionInterval > 0 ? Motion(config, begin, end) : epoch.Motion().Bodies();
                auto prepared = manager.PrepareNext(motion, epoch.Motion().EndTimeId() + 1, request.size, request.partition);
                auto next = std::make_shared<Frame>(Frame{Active::Build(prepared.Candidate(), farZones), current->bg, begin, end, {}});
                Sources sources(config.Domains().size());
                next->sizeVersion = request.size ? request.size->version : current->sizeVersion;
                const auto projected = MPI_Wtime();
                diagnostics.assemblySeconds = projected - start;
                auto volume = Project(config, placement, sources, diagnostics, *next, bool(request.size), acceptedTime);
                const auto planned = MPI_Wtime();
                diagnostics.projectionSeconds = planned - projected;
                const O::OversetTransition<dim> transition(prepared, current->active, next->active, false);
                std::optional<Geom::EntitySpace> bgCells;
                if (current->bg)
                    bgCells = current->bg->space.Cells();
                const auto transfer = CFV::CellAverageTransferPlan<dim>::Prepare(transition, group.transferOrder, bgCells);
                const auto &stats = transfer.Counters();
                diagnostics.copies = stats.copies;
                diagnostics.prolongations = stats.prolongations;
                diagnostics.restrictions = stats.restrictions;
                diagnostics.foregroundGains = stats.foregroundGains;
                diagnostics.backgroundGains = stats.backgroundGains;
                diagnostics.backgroundGainPieces = stats.backgroundGainPieces;
                diagnostics.remoteSamples = stats.remoteSamples;
                diagnostics.samples = stats.samples;
                diagnostics.coordinateError = stats.coordinateError;
                diagnostics.foregroundLosses = stats.foregroundLosses;
                diagnostics.backgroundLossPieces = stats.backgroundLossPieces;
                diagnostics.mixedParents = stats.mixedParents;
                diagnostics.overlapSlots = stats.overlapSlots;
                diagnostics.closureError = stats.closureError;
                diagnostics.transferPlanSeconds = MPI_Wtime() - planned;
                consume(ids, transfer, std::move(sources), std::move(volume));
                transition.ValidateFor(prepared);
                Publish(prepared, std::move(next));
                diagnostics.seconds = MPI_Wtime() - start;
            }
        };

        template <int dim>
        std::vector<VolumeConnection> Assemble(const SimulationConfig &config, const DomainPlacement &placement,
                                               Sources &sources, OversetDiagnostics &diagnostics, std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume)
        {
            const auto &group = *config.TreeOverset();
            const size_t bodies = group.foreground.size();
            const auto domain = [&](const std::string &name)
            {
                const auto &domains = config.Domains();
                return index(std::find_if(domains.begin(), domains.end(), [&](const auto &d)
                                          { return d.placement.name == name; }) -
                             domains.begin());
            };
            std::vector<index> ids;
            for (const auto &fg : group.foreground)
                ids.push_back(domain(fg.domain));
            const index background = domain(group.background);
            ids.push_back(background);

            // BG owners form the ordered prefix. Absent domains contribute
            // zero cells. Translate every result back to control ranks once.
            auto ranks = placement.Group(background).ranks;
            std::vector<int> position(placement.Size(), -1);
            for (size_t r = 0; r < ranks.size(); ++r)
                position[ranks[r]] = int(r);
            for (int rank = 0; rank < placement.Size(); ++rank)
                if (position[rank] < 0)
                {
                    position[rank] = int(ranks.size());
                    ranks.push_back(rank);
                }
            MPI_Comm ordered = MPI_COMM_NULL;
            MPI_Comm_split(placement.Control(), 0, position[placement.Rank()], &ordered);
            const auto context = R::CommunicationContext::Adopt(ordered);
            using Tree = DT::DistributedDyadicTree<dim>;
            std::optional<CartesianDomainSource<dim>> bg;
            struct Description
            {
                CT::CartesianRoot<dim> root;
                std::array<int32_t, 2 * dim> zones;
                std::array<bool, dim> periodic;
                unsigned height;
                DT::SfcOrdering ordering;
            } description{};
            R::Array<uint32_t> keys(R::RowLayout::Dense(0, dim + 1));
            context->LocalStage([&]
                                {
                if (sources[background])
                {
                    sources[background]->VisitSource([&](const auto &source)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(source)>, CartesianDomainSource<dim>>)
                            bg = source;
                    });
                    DNDS_check_throw_info(bg && bg->solid.Faces().NumActiveOwned() == bg->space.Cells().NumOwned(),
                                          "treeOverset requires an initially fluid background");
                    const auto &mesh = bg->space.Mesh();
                    const auto &tree = mesh.Topology();
                    description = {mesh.Root(), mesh.BoundaryZones(), mesh.Periodic().enabled,
                                   tree.Topology().Height(), tree.Codec().Ordering()};
                    keys = tree.OwnedKeys();
                } });
            static_assert(std::is_trivially_copyable_v<Description>);
            MPI_Bcast(&description, sizeof(description), MPI_BYTE, 0, context->Communicator());
            auto tree = Tree::FromOwnedArray(context, description.height, description.ordering, std::move(keys));
            std::vector<O::NativeForeground> foreground(bodies);
            std::vector<O::MaterialCell> solid;
            std::vector<std::vector<int32_t>> farZones;
            std::vector<O::BodyMotion> stationary(bodies);
            for (size_t b = 0; b < bodies; ++b)
            {
                const auto &body = group.foreground[b];
                const auto &source = sources[ids[b]];
                O::RunForegroundDomain(context, bool(source), [&]
                                       { foreground[b] = PrepareForeground(source->UnstructuredOwner(), dim, body, uint32_t(b), solid); }, "another foreground failed geometry preparation");
                farZones.emplace_back(body.farZones.begin(), body.farZones.end());
                stationary[b].path.dimension = dim;
                std::copy_n(description.root.origin.begin(), dim, stationary[b].path.center.data());
                stationary[b].referenceRadius = 2 * description.root.side;
            }
            O::OversetSettings settings;
            settings.backgroundZones.assign(description.zones.begin(), description.zones.end());
            std::copy_n(description.periodic.begin(), dim, settings.backgroundPeriodic.begin());
            settings.partition.loadEnabled = settings.partition.localityEnabled = group.placement == "weightedSFC";
            settings.partition.hardLoad = settings.partition.hardLocality = false;
            settings.partition.loadTolerance = group.loadTolerance;
            settings.partition.localityTolerance = group.localityTolerance;
            settings.forceInitialPartition = group.forceCuts;
            settings.margins.displacement.assign(bodies, 0);
            settings.margins.backgroundMinActiveIntervals = uint32_t(group.backgroundMinActiveIntervals);
            settings.margins.overlap = group.overlap;
            settings.margins.clearance = group.clearance;
            settings.margins.buildErodedPermission = group.foregroundPolicy == "A";
            if (settings.margins.buildErodedPermission)
                settings.margins.foregroundPolicy = O::ForegroundPolicy::Staircase;

            if (group.foregroundPolicy == "B")
            {
                settings.margins.handoff.mode = group.suppressCompetition ? O::CompetitionMode::Suppress : O::CompetitionMode::Observe;
                settings.margins.handoff.nextGapError = group.nextGapError;
                settings.margins.handoff.additionalSites = [rule = CFV::TransferQuadrature{dim, group.transferOrder}](const auto &cell)
                { return rule.Sites(cell); };
            }
            auto owner = std::make_unique<RuntimeOwner<dim>>(context);
            owner->ids = std::move(ids);
            owner->ranks = std::move(ranks);
            owner->farZones = std::move(farZones);
            std::vector<Geom::ElementsGeometry::RigidPose> initial;
            uint64_t id = 0;
            real time = 0, begin = 0, end = group.motionInterval;
            std::optional<typename O::TreeOversetManager<dim>::AcceptedInterval> restore;
            if (resume)
                context->LocalStage([&]
                                    {
                    const auto &header=resume->header;
                    id=header.at("epoch").get<uint64_t>();
                    time=header.at("time").get<real>();
                    begin=header.at("begin").get<real>();
                    end=header.at("end").get<real>();
                    DNDS_check_throw_info(id<UINT64_MAX-1 && begin==real(id)*group.motionInterval &&
                                          end==real(id+1)*group.motionInterval &&
                                          (!group.motionInterval || end>begin),
                                          "incompatible overset restart interval");
                    settings.partition=ReadOversetPartition(header.at("partition"));
                    DNDS_check_throw_info(group.placement=="weightedSFC" ||
                                          (!settings.partition.loadEnabled && !settings.partition.localityEnabled),
                                          "restored partition policy requires joint placement");
                    auto &history=restore.emplace();
                    history.epoch=id;
                    const auto last=header.at("lastMigration").get<uint64_t>();
                    if (last!=UINT64_MAX) history.lastMigration=last;
                    history.masks=[&](const auto &overlay)
                    {return resume->Join(owner->ids,overlay,group.backgroundMinActiveIntervals>0);}; });
            if (group.motionInterval > 0)
            {
                owner->CheckSamples(config, begin);
                owner->CheckSamples(config, end);
                stationary = owner->Motion(config, begin, end);
                for (size_t b = 0; b < bodies; ++b)
                {
                    initial.push_back(stationary[b].absolutePose(0));
                    settings.margins.displacement[b] = group.foreground[b].displacement;
                }
            }
            auto prepared = owner->manager.PrepareInitial(std::move(tree), description.root, std::move(foreground),
                                                          std::move(solid), settings, std::move(stationary), id, id + 1, std::move(initial), {}, {}, restore);
            using Frame = typename RuntimeOwner<dim>::Frame;
            auto next = std::make_shared<Frame>(Frame{O::ActiveAssembly<dim>::Build(prepared.Candidate(), owner->farZones), std::move(bg), begin, end, {}});
            if (resume)
                next->sizeVersion = resume->header.at("sizeVersion").get<uint64_t>();
            auto result = owner->Project(config, placement, sources, diagnostics, *next, false, time);
            owner->Publish(prepared, std::move(next));
            if (resume)
                context->LocalStage([&]
                                    { DNDS_check_throw_info(owner->Checkpoint(config, time) == resume->header,
                                                            "overset restart trajectory, phase or controller history differs"); });
            runtime = std::move(owner);
            return result;
        }
    }

    std::vector<VolumeConnection> PrepareStaticTreeOverset(const SimulationConfig &config, const DomainPlacement &placement,
                                                           Sources &sources, OversetDiagnostics &diagnostics, std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume)
    {
        if (!config.TreeOverset())
            return {};
        const auto start = MPI_Wtime();
        const auto &name = config.TreeOverset()->background;
        const auto &domains = config.Domains();
        const auto bg = std::find_if(domains.begin(), domains.end(), [&](const auto &d)
                                     { return d.placement.name == name; });
        auto result = bg->settings.mesh.dimension == 2 ? Assemble<2>(config, placement, sources, diagnostics, runtime, resume)
                                                       : Assemble<3>(config, placement, sources, diagnostics, runtime, resume);
        diagnostics.seconds = MPI_Wtime() - start;
        return result;
    }
}
