#include "WallStationSelection.hpp"
#include "Cauchy/Boundary/WallRaySearch.hpp"
#include <set>
#include "Cauchy/Boundary/BoundarySystem.hpp"
#include "Geom/Elements/Geometry/RayIntersection.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include <cstring>
#include <sstream>
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        void RequireFittedSampling(const WallRaySearchSettings &search)
        {
            DNDS_check_throw_info(!search.Fixed() && search.heights.empty(), "fitted wall rays require cell-center sampling");
        }
    }

    WallModel::WallTables WallModel::ReadWallArchive(const WallRayInput &input, Runtime::RowTransferPlan::KnownRows &route)
    {
        RequireFittedSampling(input.search);
        const auto mpi = input.mesh.getMPI();
        const auto original = input.mesh.CurrentNativeState()->ReadOriginalEntityIds(Geom::EntityKind::Cell);
        const auto ids = original->View();
        std::set<std::pair<int, int>> keys;
        const auto validate = [&](RayRow ray, WallReference ref)
        {
            const auto &bc = input.boundary.At(ray.zone);
            DNDS_check_throw_info(bc.kind == BoundaryKind::NoSlipWall && bc.isothermal && bc.velocity == Vector3{} &&
                                      std::abs(bc.temperature - ref.temperature) < 1e-8 && keys.emplace(ray.parent, ray.zone).second,
                                  "invalid or duplicate isothermal wall-model ray");
        };
        return WallTables::ReadLocal(input.archive, mpi.rank, mpi.size, input.mesh.NumCell(), [&](index i)
                                     { return ids(i, 0); }, validate, route, input.placement);
    }

    void WallRaySearchSettings::Validate() const
    {
        const auto interval = [](real lo, real hi)
        {
            DNDS_check_throw_info(std::isfinite(lo) && std::isfinite(hi) && lo >= 0 && hi > lo, "invalid wall-ray height interval");
        };
        interval(minHeight, maxHeight);
        DNDS_check_throw_info(!Fixed() || sampling == "fixedRay" || sampling == "fixedReconstruction",
                              "wall-ray sampling must be cellCenters, fixedRay or fixedReconstruction");
        DNDS_check_throw_info(Fixed() == !heights.empty() && heights.size() <= size_t(INT32_MAX),
                              "wall-ray heights must be nonempty only for fixed sampling");
        real previous = 0;
        for (real h : heights)
        {
            DNDS_check_throw_info(std::isfinite(h) && h > previous, "wall-ray heights must be finite, positive and strictly increasing");
            previous = h;
        }
        DNDS_check_throw_info(std::isfinite(maxThirdDistance) && maxThirdDistance >= 0, "invalid wall-ray maxThirdDistance");
        DNDS_check_throw_info(std::isfinite(maxCenterOffset) && maxCenterOffset >= 0 && skipLayers >= 0 && stations >= 0,
                              "invalid wall-ray offset, skip count or station count");
        for (const auto &region : regions)
        {
            interval(region.minHeight, region.maxHeight);
            for (int d = 0; d < 3; ++d)
                DNDS_check_throw_info(std::isfinite(region.lower[d]) && std::isfinite(region.upper[d]) && region.lower[d] <= region.upper[d],
                                      "invalid wall-ray region bounds");
        }
    }
}

namespace DNDS::Cauchy::WallModel
{
    namespace
    {
        using Geom::tPoint;
        namespace Setup = Geom::Setup;
        using Route = Runtime::RowTransferPlan;

        int Slot(index i)
        {
            DNDS_check_throw_info(i >= 0 && i <= INT32_MAX, "wall-ray local table exceeds int32 capacity");
            return int(i);
        }

        template <class T>
        Runtime::Array<T> Place(const std::vector<T> &rows, Runtime::ExecutionContext place = {})
        {
            Runtime::Array<T> storage(Runtime::RowLayout::Dense(rows.size(), 1));
            if (!rows.empty())
            {
                auto w = storage.Write();
                std::copy(rows.begin(), rows.end(), w.View().data);
            }
            return place.device == Runtime::Device::Host() ? storage : storage.To(place.device, place);
        }

        // Only station metadata goes back to the wall owner. No flow state or
        // global mesh rows are gathered in the search.
        struct Station
        {
            int donor, cell, depth;
            real height;
        };
        struct Column
        {
            RayRow row;
            WallReference wall;
            std::vector<Station> stations;
        };

        std::array<tPoint, 4> Corners(const Geom::UnstructuredMeshView &view, index face)
        {
            const auto nodes = view.FaceNodes(face);
            DNDS_check_throw_info(nodes.size() == 3 || nodes.size() == 4, "wall-ray march supports Tri3 and Quad4 faces");
            std::array<tPoint, 4> result;
            for (size_t j = 0; j < nodes.size(); ++j)
                result[j] = view.GetCoordNodeOnFace(face, j);
            return result;
        }

        // MeshRecords carries signed index words. Preserve each binary64
        // scalar exactly and keep 64-bit face IDs out of floating point.
        index Bits(real x)
        {
            static_assert(sizeof(index) == sizeof(real));
            index value;
            std::memcpy(&value, &x, sizeof(x));
            return value;
        }
        real Scalar(index word)
        {
            real x;
            std::memcpy(&x, &word, sizeof(word));
            return x;
        }

        struct RayFront
        {
            Direction origin, direction;
            real entry, low, high;
            index entryFace, depth;
            int home, ray, cell, peer = -1;

            static constexpr int width = 14;
            void Pack(SpanView<index> row) const
            {
                for (int d = 0; d < 3; ++d)
                {
                    row[d] = Bits(origin[d]);
                    row[d + 3] = Bits(direction[d]);
                }
                row[6] = Bits(entry);
                row[7] = Bits(low);
                row[8] = Bits(high);
                row[9] = entryFace;
                row[10] = depth;
                row[11] = home;
                row[12] = ray;
                row[13] = cell;
            }
            static RayFront Unpack(int peer, SpanView<const index> row)
            {
                return {{Scalar(row[0]), Scalar(row[1]), Scalar(row[2])},
                        {Scalar(row[3]), Scalar(row[4]), Scalar(row[5])},
                        Scalar(row[6]),
                        Scalar(row[7]),
                        Scalar(row[8]),
                        row[9],
                        row[10],
                        Slot(row[11]),
                        Slot(row[12]),
                        Slot(row[13]),
                        peer};
            }
        };

        /// All borrowed host views remain pinned across the march, including
        /// rounds where this member has no current ray but may receive one.
        struct Geometry
        {
            Geom::MeshReadAccess mesh;
            CFV::FiniteVolumeRead metrics;
            Geom::EntitySpace::NumberingRead faceIds, cellIds;
            index limit;

            explicit Geometry(const WallRayInput &input)
                : mesh(input.mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux())),
                  metrics(input.metrics.AcquireRead()),
                  faceIds(input.mesh.Entities(Geom::EntityKind::Face).ReadNumbering()),
                  cellIds(input.metrics.Cells().ReadNumbering()), limit(input.metrics.Cells().NumGlobal()) {}
        };

        /// A member owns only local geometry and peer-local ordinals.
        /// Transport adds the slot and translates peer ranks on control.
        struct Rays : Setup::MeshMember
        {
            const WallRayInput &input;
            std::optional<Geometry> read;
            std::vector<Column> columns;
            std::vector<RayFront> received, outgoing;
            std::vector<std::vector<index>> outbox, inbox;
            std::array<index, 6> totals{}; // rays, handoffs, physical exits, reach, empty, stations
            WallTables tables;
            Route::KnownRows route;

            explicit Rays(const WallRayInput &input)
                : MeshMember(input.mesh.getMPI()), input(input), outbox(mpi.size)
            {
                input.metrics.Validate();
                DNDS_check_throw_info(!input.metrics.IsCartesian() &&
                                          input.metrics.Cells().SameOrder(input.mesh.Entities(Geom::EntityKind::Cell)),
                                      "wall-ray metrics must describe the supplied mesh");
                if (input.archive.empty())
                    Seed();
                else
                    tables = ReadWallArchive(input, route);
            }

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                if (!input.archive.empty())
                    return tables.sparse ? "archive/sparse" : "archive/dense";
                std::ostringstream text;
                text << "search/" << std::hexfloat << input.length << '/' << nlohmann::ordered_json(input.search).dump();
                return text.str();
            }

            DNDS_LOCAL_OPERATOR void Seed()
            {
                const auto &search = input.search;
                const auto length = input.length;
                const auto &boundary = input.boundary;
                read.emplace(input);
                const auto view = read->mesh.HostView();
                const auto geometry = read->metrics.HostView();
                const auto &faceIds = read->faceIds;
                search.Validate();
                RequireFittedSampling(search);
                DNDS_check_throw_info(input.mesh.getDim() == 3 && length > 0 && std::isfinite(length), "wall ray requires 3-D geometry and positive referenceLength");
                for (int zone : search.zones)
                {
                    const auto &bc = boundary.At(zone);
                    DNDS_check_throw_info(bc.kind == BoundaryKind::NoSlipWall && bc.isothermal && bc.velocity == Vector3{},
                                          "selected wall-ray zone must be a stationary isothermal no-slip wall");
                }
                for (index f = 0; f < view.NumFaceProc(); ++f)
                {
                    const auto cells = view.FaceCells(f);
                    if (cells[1] != UnInitIndex || cells[0] < 0 || cells[0] >= view.NumCell())
                        continue;
                    const int zone = view.GetFaceZone(f);
                    if (!search.zones.empty() && std::find(search.zones.begin(), search.zones.end(), zone) == search.zones.end())
                        continue;
                    const auto &bc = boundary.At(zone);
                    if (bc.kind != BoundaryKind::NoSlipWall || !bc.isothermal || bc.velocity != Vector3{})
                        continue;
                    const auto vertices = Corners(view, f);
                    const tPoint origin = view.FaceNodes(f).size() == 3 ? tPoint((vertices[0] + vertices[1] + vertices[2]) / 3)
                                                                        : tPoint(.25 * ((vertices[0] + vertices[2]) + (vertices[1] + vertices[3])));
                    const tPoint direction = -geometry.GetFaceMeanNorm(f).normalized();
                    DNDS_check_throw_info(direction.dot(geometry.GetCellCent(cells[0]) - origin) > 0, "wall-ray normal does not point into parent cell");
                    RayFront ray{{origin[0], origin[1], origin[2]}, {direction[0], direction[1], direction[2]}, 0, search.minHeight * length, search.maxHeight * length, faceIds.LocalToGlobal(f), 0, mpi.rank, Slot(columns.size()), Slot(cells[0])};
                    for (const auto &region : search.regions)
                    {
                        if (region.zone != -1 && region.zone != zone)
                            continue;
                        bool inside = true;
                        for (int d = 0; d < 3; ++d)
                            inside = inside && origin[d] >= region.lower[d] * length && origin[d] <= region.upper[d] * length;
                        if (!inside)
                            continue;
                        ray.low = region.minHeight * length;
                        ray.high = region.maxHeight * length;
                        break;
                    }
                    columns.push_back({{ray.cell, zone, 0, 0, Slot(f)}, {ray.direction, bc.temperature}, {}});
                    received.push_back(ray);
                }
                totals[0] = columns.size();
            }

            DNDS_LOCAL_OPERATOR void March()
            {
                if (received.empty())
                    return;
                const auto &search = input.search;
                const auto length = input.length;
                const auto view = read->mesh.HostView();
                const auto geometry = read->metrics.HostView();
                const auto &faceIds = read->faceIds, &cellIds = read->cellIds;
                const auto lexicographicCenter = [&](index a, index b)
                {
                    const auto x = geometry.GetFaceCent(a), y = geometry.GetFaceCent(b);
                    return std::lexicographical_compare(x.data(), x.data() + 3, y.data(), y.data() + 3);
                };
                for (auto ray : received)
                {
                    const Eigen::Map<const tPoint> origin(ray.origin.data()), dir(ray.direction.data());
                    for (;;)
                    {
                        const index cell = ray.cell;
                        const tPoint center = geometry.GetCellCent(cell);
                        index exitFace = -1;
                        real exit = std::numeric_limits<real>::infinity();
                        const real tolerance = 64 * std::numeric_limits<real>::epsilon() * std::max({origin.cwiseAbs().maxCoeff(), center.cwiseAbs().maxCoeff(), ray.entry});
                        for (index face : view.CellFaces(cell))
                        {
                            if (faceIds.LocalToGlobal(face) == ray.entryFace)
                                continue;
                            const auto hit = Geom::ElementsGeometry::RayFaceExit(origin, dir, center, Corners(view, face),
                                                                                 int(view.FaceNodes(face).size()), ray.entry - tolerance);
                            // A ray through an edge can make simultaneous crossings.
                            // Break ties in physical coordinates, independent of face numbering.
                            if (hit && (*hit < exit || (*hit == exit &&
                                                        lexicographicCenter(face, exitFace))))
                            {
                                exit = *hit;
                                exitFace = face;
                            }
                        }
                        DNDS_check_throw_info(exitFace >= 0, "wall ray lost its topological exit: wall rank/row " + std::to_string(ray.home) +
                                                                 "/" + std::to_string(ray.ray) + ", global cell " + std::to_string(cellIds.LocalToGlobal(cell)) +
                                                                 ", layer " + std::to_string(ray.depth));
                        const tPoint delta = center - origin;
                        const real height = dir.dot(delta);
                        if (ray.depth >= search.skipLayers && height > 0 && height >= ray.low && height <= ray.high &&
                            height >= ray.entry - tolerance && height <= exit + tolerance && exit > ray.entry &&
                            (delta - height * dir).norm() <= length * search.maxCenterOffset)
                        {
                            const Station s{mpi.rank, ray.cell, Slot(ray.depth), height};
                            if (ray.home == mpi.rank)
                                columns.at(ray.ray).stations.push_back(s);
                            else
                            {
                                auto &hits = outbox.at(ray.home);
                                hits.insert(hits.end(), {ray.ray, s.cell, s.depth, Bits(height)});
                            }
                        }
                        if (exit >= ray.high)
                        {
                            ++totals[3];
                            break;
                        }
                        const auto sides = view.FaceCells(exitFace);
                        const index next = sides[0] == cell ? sides[1] : sides[0];
                        if (next == UnInitIndex || Geom::FaceIDIsPeriodic(view.GetFaceZone(exitFace)))
                        {
                            ++totals[2];
                            break;
                        }
                        DNDS_check_throw_info(next >= 0 && next < view.NumCellProc() && ++ray.depth < read->limit,
                                              "invalid wall-ray neighbor or cyclic march");
                        ray.entry = std::max(ray.entry, exit);
                        ray.entryFace = faceIds.LocalToGlobal(exitFace);
                        if (next < view.NumCell())
                        {
                            ray.cell = Slot(next);
                            continue;
                        }
                        const auto global = cellIds.LocalToGlobal(next);
                        const auto [peer, row] = cellIds.OwnerRow(global);
                        ray.peer = peer;
                        ray.cell = Slot(row);
                        outgoing.push_back(ray);
                        ++totals[1];
                        break;
                    }
                }
                received.clear();
            }

            DNDS_LOCAL_OPERATOR void ReturnHits()
            {
                // The station replies accumulated independently in outbox.
                // No face or metric lookups remain after all fronts settle.
                read.reset();
            }

            DNDS_LOCAL_OPERATOR void RequestDonors()
            {
                outbox.resize(mpi.size);
                if (!input.archive.empty())
                    return;
                const auto &search = input.search;
                std::vector<RayRow> local, exchanged;
                std::vector<WallReference> localRefs, exchangedRefs;
                std::vector<PointRow> points;
                route.receive.resize(mpi.size);
                int receiveCount = 0;
                for (int donor = 0; donor < mpi.size; ++donor)
                {
                    const auto &hits = inbox[donor];
                    DNDS_check_throw_info(hits.size() % 4 == 0, "invalid wall station reply");
                    for (size_t j = 0; j < hits.size(); j += 4)
                        columns.at(Slot(hits[j])).stations.push_back({donor, Slot(hits[j + 1]), Slot(hits[j + 2]), Scalar(hits[j + 3])});
                }
                StationSelectionScratch scratch;
                for (auto &column : columns)
                {
                    auto &s = column.stations;
                    std::sort(s.begin(), s.end(), [](auto a, auto b)
                              { return a.depth < b.depth; });
                    SelectStations(s, search.stations, scratch);
                    const int keep = Slot(s.size());
                    totals[4] += s.empty();
                    totals[5] += keep;
                    auto ray = column.row;
                    const auto &w = column.wall;
                    if (std::all_of(s.begin(), s.end(), [&](auto station)
                                    { return station.donor == mpi.rank; }))
                    {
                        ray.begin = Slot(points.size());
                        for (int i = 0; i < keep; ++i)
                            points.push_back({s[i].cell, i > 0 && s[i].depth == s[i - 1].depth + 1, s[i].height});
                        ray.end = Slot(points.size());
                        local.push_back(ray);
                        localRefs.push_back(w);
                    }
                    else
                    {
                        ray.begin = receiveCount;
                        for (int i = 0; i < keep; ++i)
                        {
                            const auto &station = s[i];
                            if (!i || station.donor != s[i - 1].donor)
                            {
                                route.receive[station.donor].push_back(receiveCount);
                                receiveCount = Slot(index(receiveCount) + 1);
                            }
                            auto &requests = outbox[station.donor];
                            requests.insert(requests.end(), {receiveCount - 1, station.cell,
                                                             i > 0 && station.depth == s[i - 1].depth + 1, Bits(station.height),
                                                             Bits(w.normal[0]), Bits(w.normal[1]), Bits(w.normal[2]), Bits(w.temperature)});
                        }
                        ray.end = receiveCount;
                        exchanged.push_back(ray);
                        exchangedRefs.push_back(w);
                    }
                }
                route.destinationRows = receiveCount;
                tables.sparse = search.stations > 0;
                tables.local = Place(local, input.placement);
                tables.localReference = Place(localRefs, input.placement);
                tables.exchanged = Place(exchanged, input.placement);
                tables.exchangedReference = Place(exchangedRefs, input.placement);
                tables.points = Place(points, input.placement);
            }

            DNDS_LOCAL_OPERATOR void AssembleDonors()
            {
                if (!input.archive.empty())
                    return;
                std::vector<PointRow> donorCells;
                std::vector<DonorRow> tasks;
                route.send.resize(mpi.size);
                // Mesh rank order, even for reversed groups. Each home
                // sends stations in the original column and depth order.
                for (int home = 0; home < mpi.size; ++home)
                {
                    const auto &orders = inbox[home];
                    DNDS_check_throw_info(orders.size() % 8 == 0, "invalid wall donor request");
                    int previous = -1;
                    for (size_t j = 0; j < orders.size(); j += 8)
                    {
                        const int row = Slot(orders[j]);
                        if (previous != row)
                        {
                            previous = row;
                            route.send[home].push_back(Slot(tasks.size()));
                            tasks.push_back({Slot(donorCells.size()), 0, {{Scalar(orders[j + 4]), Scalar(orders[j + 5]), Scalar(orders[j + 6])}, Scalar(orders[j + 7])}});
                        }
                        donorCells.push_back({Slot(orders[j + 1]), bool(orders[j + 2]), Scalar(orders[j + 3])});
                        tasks.back().end = Slot(donorCells.size());
                    }
                }
                route.sourceRows = tasks.size();
                tables.cells = Place(donorCells, input.placement);
                tables.tasks = Place(tasks, input.placement);
            }
        };
    }

    std::vector<std::optional<WallTables>> BuildWallRayBatch(
        const MPIInfo &control, const std::vector<std::optional<WallRayInput>> &slots)
    {
        using March = Setup::MeshPhase<&Rays::March, Setup::MeshRecords<Rays, RayFront>>;
        using Replies = Setup::MeshRecords<Rays, Setup::PeerMessage>;
        using Hits = Setup::MeshPhase<&Rays::ReturnHits, Replies>;
        using Orders = Setup::MeshPhase<&Rays::RequestDonors, Replies, &Rays::AssembleDonors>;
        std::vector<std::optional<WallTables>> result;
        std::vector<Route::KnownGroup> groups;
        constexpr size_t width = std::tuple_size_v<decltype(Rays::totals)>;
        std::vector<index> sums;
        {
            Setup::MeshGroup<Rays> batch(control, nullptr, slots);
            // Each hop packs all active fronts in one control exchange.
            // Both return legs also run on control, including idle ranks.
            for (;;)
            {
                const auto active = batch.Maxima([](const Rays &member)
                                                 { return int(!member.received.empty()); });
                if (std::none_of(active.begin(), active.end(), [](int flag)
                                 { return flag; }))
                    break;
                Setup::RunMeshPhases<March>(batch);
            }
            Setup::RunMeshPhases<Hits, Orders>(batch);

            MPI::LocalStage(control, [&]
                            {
                sums.resize(CheckedSize::Multiply(slots.size(),width));
                groups.resize(slots.size());
                result.resize(slots.size());
                for (Rays &lane : batch.members)
                {
                    std::copy(lane.totals.begin(),lane.totals.end(),sums.begin()+lane.slot*width);
                    auto &group = groups[lane.slot];
                    group.context = lane.input.metrics.Communication();
                    group.rows.push_back(std::move(lane.route));
                    result[lane.slot].emplace(std::move(lane.tables));
                } });
            if (!sums.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{sums.data(), sums.size()}, control.comm);
            MPI::LocalStage(control, [&]
                            {
                for (const Rays &lane : batch.members)
                    if (lane.input.archive.empty())
                    {
                        const auto totals = SpanView<const index>{sums.data()+lane.slot*width, width};
                        DNDS_check_throw_info(totals[0] > 0, "wall-ray search did not select any stationary isothermal wall faces");
                    } });
        }
        auto plans = Route::KnownGroups(control, std::move(groups));
        for (size_t i = 0; i < slots.size(); ++i)
            if (result[i])
            {
                result[i]->route.emplace(std::move(plans[i].front()));
                if (slots[i]->archive.empty() && !slots[i]->mesh.getMPI().rank)
                {
                    const auto totals = SpanView<const index>{sums.data() + i * width, width};
                    std::cout << "Wall-ray startup: " << totals[0] << " faces, " << totals[5] << " stations, " << totals[4]
                              << " empty columns, " << totals[1] << " partition crossings, " << totals[2] << " boundary stops, "
                              << totals[3] << " reached configured height" << std::endl;
                }
            }
        return result;
    }

    WallTables BuildWallRayTables(Geom::UnstructuredMesh &mesh, const CFV::FiniteVolumePlan &metrics,
                                  const BoundarySystem &boundary, const WallRaySearchSettings &search,
                                  real length, Runtime::ExecutionContext placement)
    {
        auto result = BuildWallRayBatch(mesh.getMPI(), {WallRayInput{mesh, metrics, boundary, search, length, placement}});
        return std::move(*result.front());
    }
}
