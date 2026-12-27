#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/DomainInitialization.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        // Mean pressure, weighted temperature, density mass, velocity,
        // six centered products. Reynolds also tracks mass-weighted velocity
        // and covariance to recover rho*u_i'*u_j' about ordinary means.
        constexpr index Pressure = 0, Temperature = 1, Mass = 2, Velocity = 3, Tensor = 6, Extra = 12;
        constexpr index FaceWidth = 7;    // parent pressure, traction xyz, magnitude, energy into wall, centered energy moment
        constexpr index FaceKeyWidth = 4; // zone and center within a persistent parent
        constexpr const char *pairs[] = {"xx", "xy", "xz", "yy", "yz", "zz"};

        R::Array<real> Table(index rows, index width, const std::string &name)
        {
            R::Array<real> result(R::RowLayout::Dense(rows, width));
            result.SetName("Cauchy/statistics/" + name, DNDS_ALLOCATION_SITE());
            return result;
        }

        template <class Rows>
        void AccumulateVelocity(const Rows &out, index row, index start, const real *u,
                                real decay, real sample, real total)
        {
            real delta[3];
            for (int i = 0; i < 3; ++i)
            {
                auto &mean = out(row, start + i);
                delta[i] = u[i] - mean;
                mean += (sample / total) * delta[i];
            }
            index k = start + 3;
            for (int i = 0; i < 3; ++i)
                for (int j = i; j < 3; ++j)
                {
                    auto &moment = out(row, k++);
                    moment = decay * moment + sample * delta[i] * (u[j] - out(row, start + j));
                }
        }
    }

    void StatisticsSettings::Validate(bool steady) const
    {
        if (!enabled)
            return;
        DNDS_check_throw_info(!steady, "temporal statistics require transient time stepping");
        DNDS_check_throw_info(volume || boundary, "enable output.statistics.volume or output.statistics.boundary when recording");
        DNDS_check_throw_info(method == "exponential" || method == "cumulative", "invalid statistics.method");
        DNDS_check_throw_info(weighting == "favre" || weighting == "reynolds", "invalid statistics.weighting");
        DNDS_check_throw_info((method != "exponential" || timeScale) && (!timeScale || (std::isfinite(*timeScale) && *timeScale > 0)),
                              "exponential statistics require finite positive output.statistics.timeScale");
        DNDS_check_throw_info(std::isfinite(startTime) && startTime >= 0 &&
                                  (!endTime || (std::isfinite(*endTime) && *endTime > startTime)),
                              "invalid output.statistics time window");
    }

    TemporalStatistics::TemporalStatistics(const FiniteVolume &fv, index components,
                                           const std::shared_ptr<const BoundaryOutputGeometry> &boundary)
        : _settings(fv.Settings().statistics), _acm(fv.Equation().IsACM()),
          _favre(!_acm && _settings.weighting == "favre"), _components(components),
          _level(fv.Metrics().NumCell(), -1), _active(_level.size(), 1)
    {
        const auto &geometry = fv.PreparedGeometry();
        geometry.VisitSource([&](const auto &source)
                             {
            const auto *mask = geometry.Activity().get();
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
            {
                const auto &tree = source.space.Mesh().Topology();
                DNDS_check_throw_info(source.numbering && source.numbering->Cells().NumOwned() == index(_level.size()),
                                      "statistics require Cartesian numerical numbering");
                for (index i = 0; i < index(_level.size()); ++i)
                    _level[i] = tree.OwnedNode(source.numbering->CellToLeaf(i)).level;
                if (!mask)
                    mask = &source.solid.Faces();
            }
            if (mask)
            {
                const auto read = mask->AcquireRead();
                const auto view = read.HostView();
                for (index i = 0; i < index(_active.size()); ++i)
                {
                    index leaf = i;
                    if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                        leaf = source.numbering->CellToLeaf(i);
                    _active[i] = view.IsActive(leaf);
                }
            } });
        if (boundary)
        {
            for (const auto &block : fv.Equation().Schema().blocks)
                for (const auto &component : block.components)
                    _fluxNames.push_back(component.name);
            std::unordered_map<index, Vector3> centers;
            for (const auto &face : fv.BoundaryFaces())
                centers.emplace(face.face, face.point);
            const auto read = boundary->rows.Read();
            const auto rows = read.View<R::FixedRows<1>>();
            for (index i = 0; i < rows.RowCount(); ++i)
            {
                const auto &row = rows(i, 0);
                DNDS_check_throw_info(row.cell >= 0 && size_t(row.cell) < _active.size() && _active[row.cell],
                                      "statistics require active owned boundary parents");
                const auto &x = centers.at(row.face);
                _faces.push_back({row.cell, row.zone, {x[0], x[1], x[2]}});
            }
        }
        Allocate(fv.Device() != R::Device::Host() || fv.Settings().execution.hostThreads > 0 || OMP::DistributedThreads() > 1);
    }

    TemporalStatistics::TemporalStatistics(const TemporalStatistics &layout, EmptyLayout)
        : _settings(layout._settings), _acm(layout._acm), _favre(layout._favre), _components(layout._components),
          _level(layout._level), _active(layout._active), _faces(layout._faces), _fluxNames(layout._fluxNames)
    {
        Allocate(bool(layout._queue));
    }

    std::shared_ptr<TemporalStatistics> TemporalStatistics::Fresh() const
    {
        return std::make_shared<TemporalStatistics>(*this, EmptyLayout{});
    }

    void TemporalStatistics::Allocate(bool asynchronous)
    {
        if (_settings.volume)
            _cells = Table(index(_active.size()), Extra + (!_acm && !_favre ? 9 : 0), "cellMoments");
        _boundary = Table(index(_faces.size()), FaceWidth + _components, "faceMoments");
        for (auto *field : {&_cells, &_boundary})
        {
            auto write = field->Write();
            auto rows = write.View<R::TableRows>();
            for (index i = 0; i < rows.RowCount(); ++i)
                for (index j = 0; j < rows.Width(); ++j)
                    rows(i, j) = 0;
        }
        if (asynchronous)
            _queue = std::make_unique<OutputQueue>([](std::exception_ptr) {}, 1);
    }

    void TemporalStatistics::Drain() const
    {
        if (_queue)
            _queue->Drain();
    }

    void TemporalStatistics::Record(real start, real end, uint64_t step, std::optional<BoundaryFluxOrigin> origin, const Capture &capture)
    {
        end = std::min(end, _settings.endTime.value_or(end));
        const real duration = end - std::max(start, _settings.startTime);
        if (duration <= 0 || (!_settings.volume && !origin))
            return;
        const auto prepare = [&]() -> OutputQueue::Action
        {
            // Enqueue holds the only slot. The previous worker has released
            // the staging buffers and published its completed clock.
            DNDS_check_throw_info(step > _lastStep && end > std::max(_volumeClock.last, _faceClock.last), "duplicate or reversed statistics sample");
            _staging.Rewind();
            R::Array<real> fields;
            std::optional<R::Array<real>> flux;
            capture(_staging, fields, flux);
            DNDS_check_throw_info(bool(flux) == bool(origin) && fields.RowCount() == _cells.RowCount() &&
                                      (!flux || flux->RowCount() == index(_faces.size())),
                                  "inconsistent statistics capture");
            return [this, end, duration, step, fields = std::move(fields), flux = std::move(flux), origin]
            { Update(end, duration, step, fields, flux, origin); };
        };
        if (_queue)
            _queue->Enqueue(prepare);
        else
            prepare()();
    }

    void TemporalStatistics::Update(real time, real duration, uint64_t step, const R::Array<real> &fields,
                                    const std::optional<R::Array<real>> &flux, std::optional<BoundaryFluxOrigin> origin)
    {
        _lastStep = step;
        const bool exp = _settings.method == "exponential";
        const real scale = exp ? duration / *_settings.timeScale : 0;
        const real sample = exp ? -std::expm1(-scale) : duration;
        const auto advance = [&](Clock &clock)
        {
            // Missing boundary samples contribute no weight. Decay old
            // observations across the entire gap when sampling resumes.
            const real decay = exp && clock.samples ? std::exp(-(time - clock.last) / *_settings.timeScale) : 1;
            ++clock.samples;
            clock.weight = decay * clock.weight + sample;
            clock.duration += duration;
            clock.last = time;
            return decay;
        };
        auto read = fields.Read();
        const auto input = read.View<R::TableRows>();
        const index pressure = _acm ? 3 : _components;
        if (_settings.volume)
        {
            const real decay = advance(_volumeClock);
            const real weight = _volumeClock.weight;
            auto write = _cells.Write();
            const auto cells = write.View<R::TableRows>();
            const index velocity = _acm ? 0 : _components + 2;
            for (index i = 0; i < cells.RowCount(); ++i)
            {
                if (!_active[i])
                    continue;
                const real mass = _acm ? sample : sample * input(i, 0);
                cells(i, Mass) = decay * cells(i, Mass) + mass;
                cells(i, Pressure) += (sample / weight) * (input(i, pressure) - cells(i, Pressure));
                const real b = _favre ? mass : sample;
                const real total = _favre ? cells(i, Mass) : weight;
                if (!_acm)
                    cells(i, Temperature) += (b / total) * (input(i, pressure + 1) - cells(i, Temperature));
                const real u[3]{input(i, velocity), input(i, velocity + 1), input(i, velocity + 2)};
                AccumulateVelocity(cells, i, Velocity, u, decay, b, total);
                if (!_acm && !_favre)
                    AccumulateVelocity(cells, i, Extra, u, decay, mass, cells(i, Mass));
            }
        }
        if (!flux)
            return;
        _lastFlux = *origin;
        const real faceDecay = advance(_faceClock);
        auto faceRead = flux->Read();
        const auto values = faceRead.View<R::TableRows>();
        auto faceWrite = _boundary.Write();
        const auto rows = faceWrite.View<R::TableRows>();
        for (index i = 0; i < rows.RowCount(); ++i)
        {
            const real x = values(i, _components), y = values(i, _components + 1), z = values(i, _components + 2);
            const real v[]{_settings.volume ? input(_faces[i].parent, pressure) : 0, x, y, z, std::sqrt(x * x + y * y + z * z), _acm ? 0 : -values(i, 4)};
            for (index j = 0; j < _components; ++j)
                rows(i, FaceWidth + j) += (sample / _faceClock.weight) * (values(i, j) - rows(i, FaceWidth + j));
            const real delta = v[5] - rows(i, 5);
            for (int j = 0; j < 6; ++j)
                rows(i, j) += (sample / _faceClock.weight) * (v[j] - rows(i, j));
            rows(i, 6) = faceDecay * rows(i, 6) + sample * delta * (v[5] - rows(i, 5));
        }
    }

    Json TemporalStatistics::Policy() const
    {
        Json policy = _settings;
        policy.erase("resetOnRestart");
        policy.erase("includeInVisualization");
        policy["weighting"] = _settings.volume && _favre ? "favre" : "reynolds";
        return policy;
    }

    Json TemporalStatistics::Metadata() const
    {
        const auto clock = [](const Clock &c)
        {
            return Json{{"samples", c.samples}, {"duration", c.duration}, {"weight", c.weight}, {"lastTime", c.last}};
        };
        return {{"version", 1}, {"policy", Policy()}, {"volume", clock(_volumeClock)}, {"boundary", clock(_faceClock)}, {"boundarySampling", "acceptedEndpoint"}, {"lastStep", _lastStep}, {"lastFluxTime", _lastFlux.evaluationTime}, {"acm", _acm}, {"fluxTrial", _lastFlux.epoch.trial}, {"fluxStage", _lastFlux.epoch.stage}, {"fluxCoupledStage", _lastFlux.epoch.coupledStage}, {"fluxCouplingIteration", _lastFlux.epoch.couplingIteration}, {"fluxIteration", _lastFlux.iteration}};
    }

    void TemporalStatistics::SnapshotVolume(StatisticsFrame &result) const
    {
        auto &names = result.cellNames;
        const std::string prefix = _favre ? "favre_" : "mean_";
        names = {"mean_p", prefix + "u", prefix + "v", prefix + "w"};
        if (!_acm)
        {
            names.emplace_back("mean_rho");
            names.push_back(prefix + "T");
        }
        for (const auto *pair : pairs)
            names.push_back((_favre ? "favre_cov_" : "reynolds_cov_") + std::string(pair));
        if (!_acm)
            for (const auto *pair : pairs)
                names.push_back((_favre ? "rho_favre_cov_" : "rho_reynolds_cov_") + std::string(pair));

        result.cells = Table(_cells.RowCount(), index(names.size()), "cellSnapshot");
        auto read = _cells.Read();
        auto write = result.cells.Write();
        const auto in = read.View<R::TableRows>();
        const auto out = write.View<R::TableRows>();
        for (index i = 0; i < in.RowCount(); ++i)
        {
            if (!_active[i])
            {
                for (index j = 0; j < out.Width(); ++j)
                    out(i, j) = std::numeric_limits<real>::quiet_NaN();
                continue;
            }
            const real rho = in(i, Mass) / _volumeClock.weight;
            out(i, 0) = in(i, Pressure);
            for (int j = 0; j < 3; ++j)
                out(i, j + 1) = in(i, Velocity + j);
            if (!_acm)
            {
                out(i, 4) = rho;
                out(i, 5) = in(i, Temperature);
            }
            index k = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = a; b < 3; ++b, ++k)
                {
                    const real cov = in(i, Tensor + k) / (_favre ? in(i, Mass) : _volumeClock.weight);
                    out(i, (_acm ? 4 : 6) + k) = cov;
                    if (!_acm)
                        out(i, 12 + k) = _favre ? rho * cov : in(i, Extra + 3 + k) / _volumeClock.weight + rho * (in(i, Extra + a) - in(i, Velocity + a)) * (in(i, Extra + b) - in(i, Velocity + b));
                }
        }
    }

    StatisticsFrame TemporalStatistics::Snapshot() const
    {
        Drain();
        StatisticsFrame result;
        result.metadata = Metadata();
        if (_volumeClock.samples)
            SnapshotVolume(result);
        if (!_faceClock.samples)
            return result;
        if (_settings.volume)
            result.faceNames.emplace_back("mean_parent_p");
        for (const auto *name : {"mean_shear_x", "mean_shear_y", "mean_shear_z", "mean_shear_magnitude"})
            result.faceNames.emplace_back(name);
        if (!_acm)
        {
            result.faceNames.emplace_back("mean_energy_into_wall");
            result.faceNames.emplace_back("var_energy_into_wall");
        }
        for (const auto &name : _fluxNames)
            result.faceNames.push_back("mean_flux_" + name + "_facial");
        result.faces = Table(_boundary.RowCount(), index(result.faceNames.size()), "faceSnapshot");
        auto faceRead = _boundary.Read();
        auto faceWrite = result.faces.Write();
        const auto raw = faceRead.View<R::TableRows>();
        const auto faces = faceWrite.View<R::TableRows>();
        for (index i = 0; i < faces.RowCount(); ++i)
        {
            index column = 0;
            for (int j = _settings.volume ? 0 : 1; j < (_acm ? 5 : 7); ++j)
                faces(i, column++) = j == 6 ? raw(i, j) / _faceClock.weight : raw(i, j);
            for (index j = 0; j < _components; ++j)
                faces(i, column++) = raw(i, FaceWidth + j);
        }
        return result;
    }

    index TemporalStatistics::CellArchiveWidth(index row, index momentWidth) const
    {
        // A flux-only archive has no payload for ordinary interior cells.
        // Tree levels and hole markers still participate in restart checks.
        return !momentWidth && _level[row] == -1 && _active[row] ? 0 : momentWidth + 2;
    }

    std::vector<size_t> TemporalStatistics::ArchiveRowLengths(index momentWidth, index faceWidth) const
    {
        std::vector<size_t> lengths(_active.size());
        for (index i = 0; i < index(lengths.size()); ++i)
            lengths[i] = CellArchiveWidth(i, momentWidth);
        for (const auto &face : _faces)
            lengths[face.parent] += FaceKeyWidth + faceWidth;
        return lengths;
    }

    // One variable row per persistent cell, including its face children.
    // The within-parent order may change across reconstruction of the mesh.
    std::pair<Json, R::Array<real>> TemporalStatistics::Archive() const
    {
        Drain();
        const index width = _cells.Layout().Width(), faceWidth = _boundary.Layout().Width();
        auto lengths = ArchiveRowLengths(width, faceWidth);
        R::Array<real> values(R::RowLayout::Ragged(lengths));
        values.SetName("Cauchy/statistics/archive", DNDS_ALLOCATION_SITE());
        auto cells = _cells.Read(), faces = _boundary.Read();
        const auto cellRows = cells.View<R::TableRows>(), faceRows = faces.View<R::TableRows>();
        auto write = values.Write();
        const auto out = write.View();
        for (index i = 0; i < out.RowCount(); ++i)
        {
            lengths[i] = CellArchiveWidth(i, width);
            if (!lengths[i])
                continue;
            out(i, 0) = _level[i];
            out(i, 1) = _active[i];
            for (index j = 0; j < width; ++j)
                out(i, j + 2) = cellRows(i, j);
        }
        for (index i = 0; i < index(_faces.size()); ++i)
        {
            const auto &face = _faces[i];
            auto &offset = lengths[face.parent];
            out(face.parent, offset++) = face.zone;
            for (real v : face.center)
                out(face.parent, offset++) = v;
            for (index j = 0; j < faceWidth; ++j)
                out(face.parent, offset++) = faceRows(i, j);
        }
        return {Metadata(), std::move(values)};
    }

    void TemporalStatistics::RestoreLocal(const Json &metadata, const R::Array<real> &values)
    {
        // Archives written before the volume selector always recorded cells.
        auto saved = metadata.at("policy");
        if (!saved.contains("volume"))
            saved["volume"] = true;
        DNDS_check_throw_info(metadata.at("boundary").at("samples") == 0 ||
                                  metadata.value("boundarySampling", std::string{}) == "acceptedEndpoint",
                              "old boundary statistics may contain stage fluxes; use output.statistics.resetOnRestart to reset both windows");
        DNDS_check_throw_info(metadata.at("version") == 1 && metadata.at("acm") == _acm &&
                                  nlohmann::json(saved) == nlohmann::json(Policy()),
                              "incompatible statistics checkpoint policy, use resetOnRestart to discard it");
        const auto load = [](const Json &entry)
        {
            Clock c{entry.at("samples").get<index>(), entry.at("duration").get<real>(), entry.at("weight").get<real>(), entry.at("lastTime").get<real>()};
            DNDS_check_throw_info(c.samples >= 0 && std::isfinite(c.duration) && std::isfinite(c.last) && std::isfinite(c.weight) &&
                                      (c.samples == 0 ? c.weight == 0 && c.duration == 0 && c.last == 0 : c.weight > 0 && c.duration > 0 && c.last > 0),
                                  "invalid statistics clock");
            return c;
        };
        _volumeClock = load(metadata.at("volume"));
        _faceClock = load(metadata.at("boundary"));
        _lastStep = metadata.at("lastStep").get<uint64_t>();
        DNDS_check_throw_info(uint64_t(_volumeClock.samples) <= _lastStep && uint64_t(_faceClock.samples) <= _lastStep &&
                                  (_settings.boundary || !_faceClock.samples) &&
                                  (_settings.volume ? (_faceClock.samples <= _volumeClock.samples && _faceClock.last <= _volumeClock.last)
                                                    : !_volumeClock.samples),
                              "inconsistent statistics clocks");
        _lastFlux.evaluationTime = metadata.at("lastFluxTime").get<real>();
        _lastFlux.epoch.trial = metadata.at("fluxTrial").get<uint64_t>();
        _lastFlux.epoch.stage = metadata.at("fluxStage").get<uint64_t>();
        _lastFlux.epoch.coupledStage = metadata.at("fluxCoupledStage").get<uint64_t>();
        _lastFlux.epoch.couplingIteration = metadata.at("fluxCouplingIteration").get<uint64_t>();
        _lastFlux.iteration = metadata.at("fluxIteration").get<index>();
        auto read = values.Read();
        const auto in = read.View();
        auto cells = _cells.Write(), faces = _boundary.Write();
        const auto cellRows = cells.View<R::TableRows>(), faceRows = faces.View<R::TableRows>();
        const index width = _cells.Layout().Width(), faceWidth = _boundary.Layout().Width();
        DNDS_check_throw_info(in.RowCount() == index(_active.size()), "statistics cell count changed");
        const auto lengths = ArchiveRowLengths(width, faceWidth);
        for (index i = 0; i < in.RowCount(); ++i)
        {
            DNDS_check_throw_info(values.RowSize(i) == lengths[i] &&
                                      (!CellArchiveWidth(i, width) || (in(i, 0) == _level[i] && in(i, 1) == _active[i])),
                                  "statistics require fixed tree levels, face counts and hole masks");
            for (index j = 0; j < width; ++j)
                cellRows(i, j) = in(i, j + 2);
        }
        std::unordered_set<index> matched;
        for (index i = 0; i < index(_faces.size()); ++i)
        {
            const auto &face = _faces[i];
            const auto row = face.parent;
            index match = -1;
            for (index k = CellArchiveWidth(row, width); k < index(lengths[row]); k += FaceKeyWidth + faceWidth)
            {
                bool same = in(row, k) == face.zone;
                for (int d = 0; d < 3; ++d)
                    same = same && std::abs(in(row, k + 1 + d) - face.center[d]) <=
                                       128 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(face.center[d]));
                if (same)
                {
                    DNDS_check_throw_info(match < 0, "ambiguous statistics face identity");
                    match = k;
                }
            }
            DNDS_check_throw_info(match >= 0 && matched.insert(values.Layout().Offset(row) + match).second,
                                  "statistics boundary changed or duplicated");
            for (index j = 0; j < faceWidth; ++j)
                faceRows(i, j) = in(row, match + FaceKeyWidth + j);
        }
    }

    bool DomainInitialization::BindStatistics(const MPIInfo &control, const std::vector<Input> &local)
    {
        // Even a rank without a local recorder must join a subsequent
        // migration batch. All face samples use owned-parent FV order.
        const bool needed = std::any_of(local.begin(), local.end(), [](const Input &input)
                                        { return input.domain.Discretization().Settings().statistics.enabled; });
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(needed), control.comm))
            return false;
        MPI::LocalStage(control, [&]
                        {
            for (const auto &input : local)
            {
                auto &domain = input.domain;
                const auto &fv = domain.Discretization();
                const auto &settings = fv.Settings().statistics;
                if (!settings.enabled)
                    continue;
                const auto start = MPI_Wtime();
                settings.Validate(domain._timeSettings.steady);
                const auto rows = settings.boundary ? fv.PrepareBoundarySamples() : nullptr;
                domain._statistics = std::make_shared<TemporalStatistics>(fv, domain._state.accepted.ComponentNumber(), rows);
                if (input.seconds)
                    *input.seconds += MPI_Wtime() - start;
            } }, "statistics setup failed on another rank");
        return true;
    }

    void DomainInitialization::ResetStatistics(Domain &domain)
    {
        BindStatistics(MPIInfo(domain.Communicator()), {{0, domain, {}, nullptr}});
    }

    void Domain::RecordStatistics(real previousTime)
    {
        DNDS_check_throw_info(_statistics, "statistics sample requested without an active recorder");
        const auto &fv = _problem.finiteVolume;
        DNDS_check_throw_info(fv.PreparedGeometry().IsCurrent(), "statistics require fixed mesh topology and hole mask");
        const auto origin = fv.Settings().statistics.boundary ? VisualizationFluxOrigin(false) : std::nullopt;
        _statistics->Record(previousTime, _state.time, _state.epoch.acceptedStep, origin,
                            [&](OutputStaging &staging, auto &fields, auto &flux)
                            { fv.CaptureHostFields(_state.accepted, *_execution.workspace, bool(origin), _execution.ChemicalWorkers(),
                                                   _execution.Engine(), _execution.ComputeStream(), staging,
                                                   fv.Settings().statistics.volume ? OptionalRef<Runtime::Array<real>>(fields) : nullptr, flux); });
    }

    std::optional<StatisticsFrame> Domain::ReadStatistics() const
    {
        if (!_statistics)
            return {};
        _problem.finiteVolume.PreparedGeometry().Validate();
        return _statistics->Snapshot();
    }

    void Domain::ResetStatistics()
    {
        DNDS_check_throw_info(!_stepClaim, "reset statistics between steps");
        auto claim = _trialSlot.Acquire();
        if (_statistics)
        {
            _statistics->Drain();
            DomainInitialization::ResetStatistics(*this);
        }
    }
}
