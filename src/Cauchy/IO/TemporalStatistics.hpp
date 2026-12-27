#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/IO/OutputQueue.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/IO/PreparedVisualization.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Host-only accumulator. A single bounded producer slot may be reused
    /// only after its consumer has finished. The controller owns all MPI,
    /// field accesses and device work, including completion of the copy.
    class TemporalStatistics
    {
        struct Face
        {
            index parent;
            int zone;
            std::array<real, 3> center;
        };
        StatisticsSettings _settings;
        bool _acm, _favre;
        index _components;
        std::vector<int> _level;
        std::vector<uint8_t> _active;
        std::vector<Face> _faces;
        std::vector<std::string> _fluxNames;
        void SnapshotVolume(StatisticsFrame &) const;
        index CellArchiveWidth(index row, index momentWidth) const;
        std::vector<size_t> ArchiveRowLengths(index momentWidth, index faceWidth) const;
        Runtime::Array<real> _cells, _boundary;
        struct Clock
        {
            index samples = 0;
            real duration = 0, weight = 0, last = 0;
        } _volumeClock, _faceClock;
        uint64_t _lastStep = 0;
        BoundaryFluxOrigin _lastFlux{};
        OutputStaging _staging;
        // Last member so shutdown joins before destroying any worker inputs.
        std::unique_ptr<OutputQueue> _queue;

        struct EmptyLayout
        {
        };
        void Allocate(bool asynchronous);
        void Update(real time, real duration, uint64_t step, const Runtime::Array<real> &fields,
                    const std::optional<Runtime::Array<real>> &flux, std::optional<BoundaryFluxOrigin> origin);
        Json Policy() const;
        Json Metadata() const;

    public:
        TemporalStatistics(const FiniteVolume &, index components,
                           const std::shared_ptr<const BoundaryOutputGeometry> &);
        /// Clone only the destination's fixed cell and face keys for a
        /// detached restart transaction. Requires a drained recorder on the
        /// current mesh. Migration binds a new layout for the new support.
        std::shared_ptr<TemporalStatistics> Fresh() const;
        TemporalStatistics(const TemporalStatistics &, EmptyLayout);
        using Capture = std::function<void(OutputStaging &, Runtime::Array<real> &, std::optional<Runtime::Array<real>> &)>;
        void Record(real start, real end, uint64_t step, std::optional<BoundaryFluxOrigin> origin, const Capture &);
        StatisticsFrame Snapshot() const;
        std::pair<Json, Runtime::Array<real>> Archive() const;
        /// Validate metadata and import a controller-routed archive in
        /// current owned cell order. Only detached accumulators may import.
        void RestoreLocal(const Json &, const Runtime::Array<real> &);
        void Drain() const;
    };
}
