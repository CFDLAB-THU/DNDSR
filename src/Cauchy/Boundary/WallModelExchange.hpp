#pragma once

#include "Cauchy/Boundary/MixedWallColumn.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <filesystem>
#include <functional>
#include <fstream>
#include <unordered_map>

namespace DNDS::Cauchy::WallModel
{
    struct RayRow
    {
        std::int32_t parent, zone, begin, end;
        std::int32_t face = -1; ///< Native face slot; legacy archives identify a unique parent/zone pair.
    };

    struct PointRow
    {
        std::int32_t slot;
        bool adjacent;
        double height;
    };

    struct DonorRow
    {
        std::int32_t begin, end;
        WallReference wall;
    };

    template <class T>
    using Records = Runtime::ArrayView<const T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    struct WallRows
    {
        Records<RayRow> local, exchanged;
        Records<PointRow> points;
        Records<WallReference> localReference, exchangedReference;
    };

    DNDS_DEVICE_CALLABLE inline GasProperties ColumnGas(const PerfectGas &gas)
    {
        return {gas.gasConstant, gas.gamma * gas.gasConstant / (gas.gamma - 1), gas.prandtl, gas.viscosity,
                gas.viscosityReferenceTemperature, gas.sutherlandConstant,
                gas.viscosityModel == Physics::Transport::ViscosityModel::Sutherland};
    }

    DNDS_DEVICE_CALLABLE inline real CellPressure(const PerfectGas &gas, const CellState &state)
    {
        for (real value : state)
            if (!std::isfinite(value))
                return 0;
        return state[0] > 0 ? gas.Pressure(state) : 0;
    }

    template <class View>
    DNDS_DEVICE_CALLABLE CellState ReadState(View means, index row)
    {
        return {means(row, 0), means(row, 1), means(row, 2), means(row, 3), means(row, 4)};
    }

    struct WallTables
    {
        Runtime::Array<RayRow> local, exchanged;
        Runtime::Array<PointRow> points;
        Runtime::Array<WallReference> localReference, exchangedReference;
        Runtime::Array<DonorRow> tasks;
        Runtime::Array<PointRow> cells;
        bool sparse = false;
        std::optional<Runtime::RowTransferPlan> route;

        /// Decode one member's archive into local tables and peer rows.
        /// File ordinals encode per-peer order. Persistent IDs must resolve
        /// to owned cells. No transport starts until every member is ready.
        template <class IdAt, class ValidateRay>
        static WallTables ReadLocal(const std::filesystem::path &directory, int rankId, int rankCount,
                                    index owned, IdAt idAt, ValidateRay validateRay,
                                    Runtime::RowTransferPlan::KnownRows &route, Runtime::ExecutionContext placement = {})
        {
            WallTables data;
            route = {};
            route.send.resize(rankCount);
            route.receive.resize(rankCount);
            std::ifstream stream(directory / ("rank-" + std::to_string(rankId) + ".wm1"), std::ios::binary);
            const auto read = [&](auto &record)
            {
                stream.read(reinterpret_cast<char *>(&record), sizeof(record));
                DNDS_check_throw_info(stream, "incomplete wall-ray rank archive");
            };
            std::array<char, 8> tag{};
            std::array<std::int64_t, 13> sizes{};
            read(tag);
            read(sizes);
            const auto narrow = [](index i)
            {
                DNDS_check_throw_info(i >= INT32_MIN && i <= INT32_MAX, "wall-ray rank archive exceeds 32-bit local range");
                return static_cast<std::int32_t>(i);
            };
            const auto [ranks, rank, mode, window, nOwned, nLocalRay, nRemoteRay, nPoint, nRange, nGuard, nTask, nCell, nReceive] = sizes;
            DNDS_check_throw_info(std::string(tag.data(), tag.size()) == "DNDSWMP1" && ranks == rankCount && rank == rankId &&
                                      nOwned == owned && (mode == 5 || mode == 6) && window == 2 && nRange == nReceive && nGuard == 0,
                                  "wall-ray archive must be a pressure-screen-free dense or sparse layout for the active partition");
            for (auto i : sizes)
                DNDS_check_throw_info(i >= 0 && i <= INT32_MAX, "invalid wall-ray archive extent");
            data.sparse = mode == 6;
            route.destinationRows = nReceive;
            route.sourceRows = nTask;
            std::unordered_map<index, std::int32_t> slots;
            const auto request = [&](index id)
            {
                DNDS_check_throw_info(id >= 0, "negative wall-ray persistent cell ID");
                slots.try_emplace(id, -1);
            };
            struct StoredRay
            {
                index id, zone, begin, end;
                WallReference wall;
            };
            struct StoredPoint
            {
                index id, adjacency;
                double height;
            };
            static_assert(sizeof(StoredRay) == 64 && sizeof(StoredPoint) == 24 && sizeof(WallReference) == 32);
            std::vector<StoredRay> local(nLocalRay), remote(nRemoteRay);
            for (auto rays : {std::ref(local), std::ref(remote)})
                for (auto &row : rays.get())
                {
                    read(row);
                    request(row.id);
                }
            std::vector<StoredPoint> points(nPoint), cells(nCell);
            for (auto rows : {std::ref(points), std::ref(cells)})
                for (auto &row : rows.get())
                {
                    read(row);
                    request(row.id);
                }
            // WMP1 records the station count of each mixed donor
            // interval. Runtime only needs its scheduled receive slot.
            for (index i = 0; i < nRange; ++i)
            {
                std::array<index, 2> interval;
                read(interval);
                DNDS_check_throw_info(interval[0] > 0 && interval[1] == 0, "invalid wall-ray donor interval");
            }
            std::vector<DonorRow> tasks(nTask);
            for (auto &row : tasks)
            {
                std::array<index, 2> bounds;
                read(bounds);
                read(row.wall);
                row.begin = narrow(bounds[0]);
                row.end = narrow(bounds[1]);
                DNDS_check_throw_info(row.begin >= 0 && row.end > row.begin && row.end <= nCell,
                                      "invalid wall-ray source task range");
            }
            const auto peerRows = [&](auto &lists, index limit)
            {
                std::vector<bool> seen(limit);
                index used = 0;
                for (auto &rows : lists)
                {
                    index count;
                    read(count);
                    DNDS_check_throw_info(count >= 0 && count <= limit - used, "invalid wall-ray peer extent");
                    rows.resize(count);
                    for (auto &row : rows)
                    {
                        read(row);
                        DNDS_check_throw_info(row >= 0 && row < limit && !seen[row], "invalid or duplicate wall-ray peer row");
                        seen[row] = true;
                    }
                    used += count;
                }
                DNDS_check_throw_info(used == limit, "incomplete wall-ray peer schedule");
            };
            peerRows(route.send, nTask);
            peerRows(route.receive, nReceive);
            DNDS_check_throw_info(stream.peek() == std::char_traits<char>::eof(), "unexpected wall-ray rank archive data");
            for (index i = 0; i < owned; ++i)
                if (auto found = slots.find(idAt(i)); found != slots.end())
                    found->second = narrow(i);
            const auto slot = [&](index id)
            {
                const auto found = slots.find(id);
                DNDS_check_throw_info(found != slots.end() && found->second >= 0, "wall-ray archive cell is absent from this rank's owned mesh");
                return found->second;
            };
            const auto place = [&](const auto &rows)
            {
                using T = typename std::decay_t<decltype(rows)>::value_type;
                Runtime::Array<T> result(Runtime::RowLayout::Dense(rows.size(), 1));
                {
                    auto write = result.Write();
                    if (!rows.empty())
                        std::copy(rows.begin(), rows.end(), write.View().data);
                }
                return placement.device == Runtime::Device::Host() ? result : result.To(placement.device, placement);
            };
            const auto validateReference = [](WallReference wall)
            {
                DNDS_check_throw_info(std::isfinite(wall.temperature) && wall.temperature > 0 &&
                                          std::abs(Dot(wall.normal, wall.normal) - 1) < 1e-10,
                                      "invalid wall-ray wall reference");
            };
            const auto makeRays = [&](auto &rows, index extent, auto &reference, bool allowEmpty = false)
            {
                std::vector<RayRow> result;
                std::vector<WallReference> walls;
                index previous = 0;
                for (auto row : rows)
                {
                    DNDS_check_throw_info(row.begin == previous && (allowEmpty ? row.end >= row.begin : row.end > row.begin) && row.end <= extent,
                                          "noncontiguous wall-ray ray row");
                    const auto ray = RayRow{slot(row.id), narrow(row.zone), narrow(row.begin), narrow(row.end)};
                    validateReference(row.wall);
                    validateRay(ray, row.wall);
                    result.push_back(ray);
                    walls.push_back(row.wall);
                    previous = row.end;
                }
                DNDS_check_throw_info(previous == extent, "incomplete wall-ray ray extent");
                reference = place(walls);
                return place(result);
            };
            data.local = makeRays(local, nPoint, data.localReference, true);
            data.exchanged = makeRays(remote, nReceive, data.exchangedReference);
            const auto placePoints = [&](const auto &rows)
            {
                std::vector<PointRow> result;
                result.reserve(rows.size());
                for (auto row : rows)
                {
                    DNDS_check_throw_info(std::isfinite(row.height) && row.height > 0 &&
                                              (row.adjacency == -1 || row.adjacency == -2),
                                          "invalid wall-ray sample height or adjacency flag");
                    result.push_back({slot(row.id), row.adjacency == -1, row.height});
                }
                return place(result);
            };
            for (auto row : tasks)
                validateReference(row.wall);
            data.points = placePoints(points);
            data.cells = placePoints(cells);
            data.tasks = place(tasks);
            return data;
        }

        /// Standalone adapter. A solver batch combines these same local
        /// rows with all other station routes before binding the payloads.
        template <class IdAt, class ValidateRay>
        static WallTables Read(const std::filesystem::path &directory, const MPIInfo &mpi,
                               const std::shared_ptr<Runtime::CommunicationContext> &communication,
                               index owned, IdAt idAt, ValidateRay validateRay,
                               Runtime::ExecutionContext placement = {})
        {
            WallTables data;
            Runtime::RowTransferPlan::KnownRows rows;
            communication->LocalStage([&]
                                      { data = ReadLocal(directory, mpi.rank, mpi.size, owned,
                                                         std::ref(idAt), std::ref(validateRay), rows, placement); });
            const auto mode = int(data.sparse);
            std::array<int, 2> agreement{mode, -mode};
            MPI_Allreduce(MPI_IN_PLACE, agreement.data(), int(agreement.size()), MPI_INT, MPI_MIN, mpi.comm);
            DNDS_check_throw_info(agreement[0] == -agreement[1], "wall-ray rank archives disagree on dense or sparse layout");
            data.route = Runtime::RowTransferPlan::Known(communication, rows.sourceRows, rows.destinationRows,
                                                         std::move(rows.send), std::move(rows.receive));
            return data;
        }
    };
}
