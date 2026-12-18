#include "Cauchy/Boundary/WallRaySearch.hpp"
#include <set>
#include "Cauchy/Boundary/BoundarySystem.hpp"
#include "Geom/Elements/Geometry/RayIntersection.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Cauchy
{
    void WallRaySearchSettings::Validate() const
    {
        const auto interval = [](real lo, real hi)
        {
            DNDS_check_throw_info(std::isfinite(lo) && std::isfinite(hi) && lo >= 0 && hi > lo, "invalid wall-ray height interval");
        };
        interval(minHeight, maxHeight);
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
    struct RayFront
    {
        Direction origin, direction;
        real entry, low, high;
        index entryFace, depth;
        int home, ray, cell;
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Cauchy::WallModel::RayFront>
    {
        static ElementSchema Get()
        {
            using T = Cauchy::WallModel::RayFront;
            using S = ElementScalar;
            return ElementSchema::Record("Cauchy.WallRayFront.v1", sizeof(T),
                                         {{"origin", offsetof(T, origin), S::F64, 3}, {"direction", offsetof(T, direction), S::F64, 3}, {"entry", offsetof(T, entry), S::F64}, {"low", offsetof(T, low), S::F64}, {"high", offsetof(T, high), S::F64}, {"entryFace", offsetof(T, entryFace), S::I64}, {"depth", offsetof(T, depth), S::I64}, {"home", offsetof(T, home), S::I32}, {"ray", offsetof(T, ray), S::I32}, {"cell", offsetof(T, cell), S::I32}}, {}, alignof(T));
        }
    };
}

namespace DNDS::Cauchy::WallModel
{
    namespace
    {
        using Geom::tPoint;
        using Context = std::shared_ptr<Runtime::CommunicationContext>;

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
        // Match the historical sparse mixed closure: keep the near-wall
        // stations, then prefer real adjacent pairs in uncovered log-height
        // intervals. A singleton remains usable by the equilibrium closure.
        void SelectStations(std::vector<Station> &stations, int budget)
        {
            const int n = Slot(stations.size());
            if (budget == 0 || n <= budget)
                return;
            std::vector<real> logHeight(n);
            for (int i = 0; i < n; ++i)
                logHeight[i] = std::log(stations[i].height);
            std::set<int> chosen;
            for (int i = 0; i < std::min(3, budget); ++i)
                chosen.insert(i);
            const auto distance = [&](real h)
            {
                real gap = std::numeric_limits<real>::infinity();
                for (int i : chosen)
                    gap = std::min(gap, std::abs(h - logHeight[i]));
                return gap;
            };
            const auto pair = [&](int i)
            { return i + 1 < n && stations[i + 1].depth - stations[i].depth == 1; };
            while (int(chosen.size()) < budget)
            {
                int best = -1;
                real gap = -1;
                for (int i = 0; i + 1 < n; ++i)
                {
                    const int needed = 2 - int(chosen.count(i) + chosen.count(i + 1));
                    if (!pair(i) || !needed || int(chosen.size()) + needed > budget)
                        continue;
                    const real d = distance(.5 * (logHeight[i] + logHeight[i + 1]));
                    if (d > gap)
                    {
                        gap = d;
                        best = i;
                    }
                }
                if (best >= 0)
                {
                    chosen.insert(best);
                    chosen.insert(best + 1);
                    continue;
                }
                for (int i = 0; i < n; ++i)
                    if (!chosen.count(i) && distance(logHeight[i]) > gap)
                    {
                        gap = distance(logHeight[i]);
                        best = i;
                    }
                chosen.insert(best);
            }
            if (budget >= 2 && std::none_of(chosen.begin(), chosen.end(), [&](int i)
                                            { return pair(i) && chosen.count(i + 1); }))
                for (int i = 0; i + 1 < n; ++i)
                    if (pair(i))
                    {
                        chosen.erase(i);
                        chosen.erase(i + 1);
                        while (int(chosen.size()) > budget - 2)
                            chosen.erase(std::prev(chosen.end()));
                        chosen.insert(i);
                        chosen.insert(i + 1);
                        break;
                    }
            int write = 0;
            for (int i : chosen)
                stations[write++] = stations[i];
            stations.resize(write);
        }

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

        // Helpers for smaller setup messages. All integral fields in these
        // arithmetic records are checked local int32 slots, exactly representable.
        template <size_t width>
        struct Messages
        {
            std::vector<std::array<real, width>> rows;
            std::vector<std::vector<index>> destinations;
            explicit Messages(int ranks) : destinations(ranks) {}
            void Add(int peer, std::array<real, width> value)
            {
                destinations[peer].push_back(rows.size());
                rows.push_back(value);
            }
            auto Receive(const Context &comm) const { return Geom::Setup::ExchangeRecords(comm, rows, destinations); }
        };
    }

    WallTables BuildWallRayTables(Geom::UnstructuredMesh &mesh, const CFV::FiniteVolumePlan &metrics,
                                  const BoundarySystem &boundary, const WallRaySearchSettings &search,
                                  real length, Runtime::ExecutionContext placement)
    {
        const auto comm = metrics.Communication();
        const auto mpi = mesh.getMPI();
        const auto lease = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
        const auto view = lease.HostView();
        const auto metricRead = metrics.AcquireRead();
        const auto geometry = metricRead.HostView();
        const auto cellSpace = mesh.Entities(Geom::EntityKind::Cell);
        const auto faceSpace = mesh.Entities(Geom::EntityKind::Face);
        const auto faceIds = faceSpace.ReadNumbering();
        const auto cellIds = cellSpace.ReadNumbering();
        std::vector<Column> columns;
        std::vector<RayFront> fronts;
        const auto limit = cellSpace.NumGlobal();
        comm->LocalStage([&]
                         {
            search.Validate();
            DNDS_check_throw_info(mesh.getDim() == 3 && length > 0 && std::isfinite(length), "wall ray requires 3-D geometry and positive referenceLength");
            for (int zone : search.zones)
            {
                const auto &bc = boundary.At(zone);
                DNDS_check_throw_info(bc.kind == BoundaryKind::NoSlipWall && bc.isothermal && bc.velocity == Vector3{},
                                      "selected wall-ray zone must be a stationary isothermal no-slip wall");
            }
            for (index f = 0; f < view.NumFaceProc(); ++f)
            {
                const auto cells = view.FaceCells(f);
                if (cells[1] != UnInitIndex || cells[0] < 0 || cells[0] >= view.NumCell()) continue;
                const int zone = view.GetFaceZone(f);
                if (!search.zones.empty() && std::find(search.zones.begin(), search.zones.end(), zone) == search.zones.end()) continue;
                const auto &bc = boundary.At(zone);
                if (bc.kind != BoundaryKind::NoSlipWall || !bc.isothermal || bc.velocity != Vector3{}) continue;
                const auto vertices = Corners(view, f);
                const tPoint origin = view.FaceNodes(f).size() == 3 ? tPoint((vertices[0] + vertices[1] + vertices[2]) / 3)
                    : tPoint(.25 * ((vertices[0] + vertices[2]) + (vertices[1] + vertices[3])));
                const tPoint direction = -geometry.GetFaceMeanNorm(f).normalized();
                DNDS_check_throw_info(direction.dot(geometry.GetCellCent(cells[0]) - origin) > 0, "wall-ray normal does not point into parent cell");
                RayFront ray{{origin[0], origin[1], origin[2]}, {direction[0], direction[1], direction[2]},
                             0, search.minHeight * length, search.maxHeight * length, faceIds.LocalToGlobal(f), 0,
                             mpi.rank, Slot(columns.size()), Slot(cells[0])};
                for (const auto &region : search.regions)
                {
                    if (region.zone != -1 && region.zone != zone) continue;
                    bool inside = true;
                    for (int d = 0; d < 3; ++d)
                        inside = inside && origin[d] >= region.lower[d] * length && origin[d] <= region.upper[d] * length;
                    if (!inside) continue;
                    ray.low = region.minHeight * length;
                    ray.high = region.maxHeight * length;
                    break;
                }
                columns.push_back({{ray.cell,zone,0,0,Slot(f)}, {ray.direction,bc.temperature}, {}});
                fronts.push_back(ray);
            } });
        Messages<4> hits(mpi.size);
        std::array<index, 6> totals{}; // rays, handoffs, physical exits, reach, empty, stations
        totals[0] = columns.size();
        for (;;)
        {
            std::vector<RayFront> outbound;
            std::vector<std::vector<index>> peers(mpi.size);
            const auto lexicographicCenter = [&](index a, index b)
            {
                const auto x = geometry.GetFaceCent(a), y = geometry.GetFaceCent(b);
                return std::lexicographical_compare(x.data(), x.data() + 3, y.data(), y.data() + 3);
            };
            comm->LocalStage([&]
                             {
                for (auto ray : fronts)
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
                            if (faceIds.LocalToGlobal(face) == ray.entryFace) continue;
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
                            if (ray.home == mpi.rank) columns[ray.ray].stations.push_back(s);
                            else hits.Add(ray.home, {real(ray.ray), real(s.cell), real(s.depth), height});
                        }
                        if (exit >= ray.high) { ++totals[3]; break; }
                        const auto sides = view.FaceCells(exitFace);
                        const index next = sides[0] == cell ? sides[1] : sides[0];
                        if (next == UnInitIndex || Geom::FaceIDIsPeriodic(view.GetFaceZone(exitFace))) { ++totals[2]; break; }
                        DNDS_check_throw_info(next >= 0 && next < view.NumCellProc() && ++ray.depth < limit,
                                              "invalid wall-ray neighbor or cyclic march");
                        ray.entry = std::max(ray.entry, exit);
                        ray.entryFace = faceIds.LocalToGlobal(exitFace);
                        if (next < view.NumCell()) { ray.cell = Slot(next); continue; }
                        const auto global = cellIds.LocalToGlobal(next);
                        const int peer = cellSpace.Owner(global);
                        ray.cell = Slot(cellSpace.OwnerLocalRow(global));
                        peers[peer].push_back(outbound.size());
                        outbound.push_back(ray);
                        ++totals[1];
                        break;
                    }
                } });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(!outbound.empty()), mpi.comm))
                break;
            const auto route = Runtime::SparseBatchExchange::Build(comm, outbound.size(), std::move(peers));
            const auto incoming = route.Exchange(Place(outbound));
            const auto read = incoming.Read();
            fronts.resize(incoming.RowCount());
            if (!fronts.empty())
                std::copy_n(read.View().data, fronts.size(), fronts.begin());
        }
        const auto returned = hits.Receive(comm);
        const auto hitRead = returned.rows.Read();
        const auto h = hitRead.View();
        std::vector<RayRow> local, exchanged;
        std::vector<WallReference> localRefs, exchangedRefs;
        std::vector<PointRow> points, donorCells;
        std::vector<DonorRow> tasks;
        std::vector<std::vector<index>> receive(mpi.size), send(mpi.size);
        int receiveCount = 0;
        Messages<8> requests(mpi.size);
        comm->LocalStage([&]
                         {
            for (int donor = 0; donor < mpi.size; ++donor)
                for (index j = returned.sourceOffsets[donor]; j < returned.sourceOffsets[donor+1]; ++j)
                    columns[int(h(j,0))].stations.push_back({donor, int(h(j,1)), int(h(j,2)), h(j,3)});
            for (auto &column : columns)
            {
                auto &s = column.stations;
                std::sort(s.begin(), s.end(), [](auto a, auto b){return a.depth < b.depth;});
                SelectStations(s, search.stations);
                const int keep = Slot(s.size());
                totals[4] += s.empty();
                totals[5] += keep;
                auto ray = column.row;
                const auto &w = column.wall;
                if (std::all_of(s.begin(), s.end(), [&](auto station){return station.donor == mpi.rank;}))
                {
                    ray.begin = Slot(points.size());
                    for (int i = 0; i < keep; ++i)
                        points.push_back({s[i].cell, i > 0 && s[i].depth == s[i-1].depth + 1, s[i].height});
                    ray.end = Slot(points.size());
                    local.push_back(ray); localRefs.push_back(w);
                }
                else
                {
                    ray.begin = receiveCount;
                    for (int i = 0; i < keep; ++i)
                    {
                        const auto &station = s[i];
                        if (!i || station.donor != s[i-1].donor)
                        {
                            receive[station.donor].push_back(receiveCount);
                            receiveCount = Slot(index(receiveCount) + 1);
                        }
                        requests.Add(station.donor, {real(receiveCount - 1), real(station.cell),
                            real(i > 0 && station.depth == s[i-1].depth + 1), station.height,
                            w.normal[0], w.normal[1], w.normal[2], w.temperature});
                    }
                    ray.end = receiveCount;
                    exchanged.push_back(ray); exchangedRefs.push_back(w);
                }
            } });
        const auto orders = requests.Receive(comm);
        const auto orderRead = orders.rows.Read();
        const auto r = orderRead.View();
        WallTables tables;
        comm->LocalStage([&]
                         {
            for (int home = 0; home < mpi.size; ++home)
            {
                int previous = -1;
                for (index j = orders.sourceOffsets[home]; j < orders.sourceOffsets[home+1]; ++j)
                {
                    if (previous != int(r(j,0)))
                    {
                        previous = int(r(j,0));
                        send[home].push_back(Slot(tasks.size()));
                        tasks.push_back({Slot(donorCells.size()),0,{{r(j,4),r(j,5),r(j,6)},r(j,7)}});
                    }
                    donorCells.push_back({int(r(j,1)), bool(r(j,2)), r(j,3)});
                    tasks.back().end = Slot(donorCells.size());
                }
            }
            tables.sparse = search.stations > 0;
            tables.local = Place(local, placement);
            tables.localReference = Place(localRefs, placement);
            tables.exchanged = Place(exchanged, placement);
            tables.exchangedReference = Place(exchangedRefs, placement);
            tables.points = Place(points, placement);
            tables.cells = Place(donorCells, placement);
            tables.tasks = Place(tasks, placement); });
        tables.route = Runtime::RowTransferPlan::Known(comm, tasks.size(), receiveCount, std::move(send), std::move(receive));
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(totals, mpi.comm);
        DNDS_check_throw_info(totals[0] > 0, "wall-ray search did not select any stationary isothermal wall faces");
        if (!mpi.rank)
            std::cout << "Wall-ray startup: " << totals[0] << " faces, " << totals[5] << " stations, " << totals[4]
                      << " empty columns, " << totals[1] << " partition crossings, " << totals[2] << " boundary stops, "
                      << totals[3] << " reached configured height" << std::endl;
        return tables;
    }
}
