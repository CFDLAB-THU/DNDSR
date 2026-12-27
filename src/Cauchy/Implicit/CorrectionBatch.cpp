#include "Cauchy/Implicit/CorrectionBatch.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    CorrectionBatch::CorrectionBatch(const SimulationConfig &config, const DomainPlacement &placement, std::shared_ptr<RankExecution> rank)
        : _rank(std::move(rank)), _placement(placement), _local(placement.LocalDomains()),
          _control(placement.ControlContext()->WithPreflight(config.CheckLocalBatches()))
    {
        _refreshAuxiliary = !config.Time().steady && config.Time().method == "ditr";
        _transfers = placement.ControlContext()->WithPreflight(config.CheckTransferBatches());
        for (const auto &domain : config.Domains())
        {
            const auto &s = domain.settings;
            const auto &mg = s.implicit.multigrid;
            _refreshAuxiliary |= mg.levels > 0;
            if (size_t(mg.levels) >= _forecast.size())
                _forecast.resize(mg.levels + 1);
            _freeGauge |= !s.connectedPressure && s.equation.system == "incompressibleACM";
            if (s.numerics.positivity && s.equation.system != "incompressibleACM")
            {
                _increment = true;
                if (s.implicit.positivity.rhsFPPMode != "none")
                    _forecast[0] = true;
                // Coarse smoothers can override the inherited mode in
                // either direction. Match PolynomialMultigrid::CoarseSettings.
                if (mg.coarseRHSFPP)
                    for (int level = 1; level <= mg.levels; ++level)
                        if (s.implicit.ResolveCoarseLevel(level).positivity.rhsFPPMode != "none")
                            _forecast[level] = true;
            }
        }
    }

    void CorrectionBatch::Bind(const NumericalParticipants &participants)
    {
        _statistics.clear();
        // A disconnected ACM domain may have a free pressure datum, even
        // in a rank-coupled problem. Connected gauges are handled separately.
        if (!participants.Participates())
            return;
        const auto device = _rank->Device();
        const auto n = _placement.DomainNumber();
        if (_freeGauge)
        {
            std::vector<PackedSums::Slot> slots;
            for (index i = 0; i < n; ++i)
                slots.push_back({2, index(_placement.Group(i).ranks.size())});
            _pressure = std::make_unique<PackedSums>(participants, device, std::move(slots));
        }
        if (_increment)
        {
            const auto shape = R::RowLayout::Dense(1, n);
            R::Array<index> zeros(shape);
            R::Array<real> ones(shape);
            std::fill_n(zeros.Write().BorrowData(0), n, index(0));
            std::fill_n(ones.Write().BorrowData(0), n, real(1));
            _zero = zeros.To(device);
            _one = ones.To(device);
            _counts = R::Array<index>(shape, device);
            _limited = R::Array<index>(shape, device);
            _minima = R::Array<real>(shape, device);
            _alpha = R::Array<real>(shape, device);
            if (auto provider = participants.Provider())
            {
                auto nccl = std::dynamic_pointer_cast<R::NCCLTransferProvider>(provider);
                DNDS_check_throw_info(nccl, "unknown correction reduction provider");
                _statistics.push_back(nccl->BindAllreduce(_counts, _limited, R::Reduction::Sum));
                _statistics.push_back(nccl->BindAllreduce(_minima, _alpha, R::Reduction::Min));
            }
            else if (device.space == R::MemorySpace::CUDA)
                _statistics.push_back(NumericalReductions::BindDeviceStatistics(participants.Context(), _counts, _limited, _minima, _alpha));
            else
            {
                NumericalReductions reductions(participants.Context());
                _statistics.push_back(reductions.Bind(_counts, _limited, R::Reduction::Sum));
                _statistics.push_back(reductions.Bind(_minima, _alpha, R::Reduction::Min));
            }
        }
    }

    void CorrectionBatch::CheckControls(const std::vector<DomainLinearRows> &rows) const
    {
        if (!_control->ChecksCollectivePreflight())
            return;
        // Two extrema per control, plus participation. Nonmembers can never
        // turn a partial correction into a valid held or complete slot.
        constexpr size_t width = 10;
        std::vector<real> ranges(width * _placement.DomainNumber(), std::numeric_limits<real>::max());
        for (size_t k = 0; k < rows.size(); ++k)
        {
            auto *slot = ranges.data() + width * _local[k];
            const auto &c = rows[k].correction;
            slot[0] = c ? 1 : 0;
            slot[1] = -slot[0];
            if (c)
                for (size_t j = 0; j < c->controls.size(); ++j)
                {
                    slot[2 + 2 * j] = c->controls[j];
                    slot[3 + 2 * j] = -c->controls[j];
                }
        }
        NumericalReductions(_control).Reduce<R::Reduction::Min>(SpanView<real>{ranges.data(), index(ranges.size())});
        for (size_t i = 0; i < ranges.size(); i += width)
        {
            const size_t count = ranges[i] == 0 ? 2 : width;
            for (size_t j = i; j < i + count; j += 2)
                DNDS_check_throw_info(ranges[j] == -ranges[j + 1], "inconsistent rank correction controls or participation");
        }
    }

    void CorrectionBatch::Combine(const std::vector<DomainLinearRows> &rows, bool forecast, std::vector<AlphaStatistics> &values)
    {
        if (_statistics.empty())
            return;
        auto &engine = _rank->Engine();
        const auto &compute = _rank->Compute(), &communication = _rank->Communication();
        auto counts = _counts.Storage(), minima = _minima.Storage();
        const bool host = _rank->Device() == R::Device::Host();
        if (host)
        {
            auto count = _counts.Write();
            auto minimum = _minima.Write();
            std::fill_n(count.BorrowData(0), _placement.DomainNumber(), index(0));
            std::fill_n(minimum.BorrowData(0), _placement.DomainNumber(), real(1));
            for (size_t k = 0; k < values.size(); ++k)
            {
                const auto &c = rows[k].correction;
                if (!c || !(forecast ? c->forecastLimited : c->incrementLimited))
                    continue;
                count.View()(0, _local[k]) = values[k].limited;
                minimum.View()(0, _local[k]) = values[k].minimum;
            }
        }
        else
        {
            R::CopyAsync(engine, compute, _zero.Storage(), counts);
            R::CopyAsync(engine, compute, _one.Storage(), minima);
            for (size_t k = 0; k < values.size(); ++k)
            {
                const auto &c = rows[k].correction;
                if (!c || !(forecast ? c->forecastLimited : c->incrementLimited))
                    continue;
                auto [count, minimum] = c->operators.DeviceAlpha();
                auto countSlot = counts.Subspan(_local[k] * sizeof(index), sizeof(index));
                auto minimumSlot = minima.Subspan(_local[k] * sizeof(real), sizeof(real));
                R::CopyAsync(engine, compute, count, countSlot);
                R::CopyAsync(engine, compute, minimum, minimumSlot);
            }
            communication.WaitFor(compute.Record());
        }
        // Native reductions share a lane. Portable device MPI has one
        // prepared pair and posts every fold before publishing either table.
        R::StreamEvent completed;
        for (const auto &binding : _statistics)
            completed = binding->Submit(engine, communication);
        completed.WaitHost();
        const auto limited = host ? _limited : _limited.To(R::Device::Host());
        const auto alpha = host ? _alpha : _alpha.To(R::Device::Host());
        const auto count = limited.Read();
        const auto minimum = alpha.Read();
        for (size_t k = 0; k < values.size(); ++k)
        {
            values[k] = {count.View()(0, _local[k]), minimum.View()(0, _local[k])};
            const auto &a = values[k];
            DNDS_check_throw_info(a.limited >= 0 && std::isfinite(a.minimum) && a.minimum >= 0 &&
                                      (a.limited ? a.minimum < 1 : a.minimum == 1),
                                  "invalid correction statistics");
        }
    }

    void CorrectionBatch::Forecast(const std::vector<DomainLinearRows> &rows, index level)
    {
        CheckControls(rows);
        if (_refreshAuxiliary)
        {
            // A rank with no receiver faces may see the old packet as
            // current. Every member must still serve a peer that needs it.
            std::vector<int> refresh(_placement.DomainNumber());
            std::vector<CorrectionInput> requests;
            for (size_t k = 0; k < rows.size(); ++k)
                if (const auto &c = rows[k].correction; c && c->auxiliary)
                    refresh[_local[k]] = c->auxiliary->stale;
            NumericalReductions(_control).Reduce<R::Reduction::Max>(SpanView<int>{refresh.data(), index(refresh.size())});
            for (size_t k = 0; k < rows.size(); ++k)
                if (const auto &c = rows[k].correction; c && c->auxiliary)
                {
                    auto &request = requests.emplace_back(*c->auxiliary);
                    request.stale = refresh[_local[k]];
                }
            SpatialBatch::PrepareCorrections(*_transfers, _rank->Engine(), _rank->Compute(), _rank->Communication(), requests);
        }
        std::vector<AlphaStatistics> values(rows.size());
        _control->LocalStage([&]
                             {
            for(size_t k=0;k<rows.size();++k)
                if(const auto &c=rows[k].correction) values[k]=c->forecast(); });
        if (_forecast.at(level))
            Combine(rows, true, values);
        _control->LocalStage([&]
                             {
            for(size_t k=0;k<rows.size();++k)
                if(const auto &c=rows[k].correction) c->acceptForecast(values[k]); });
    }

    void CorrectionBatch::Apply(const std::vector<DomainLinearRows> &rows, const std::vector<const EquationDofs *> &increments)
    {
        std::vector<AlphaStatistics> values(rows.size());
        std::vector<PackedSums::Contribution> gauge;
        const auto accepted = _placement.ControlContext();
        const auto trial = [&]
        {
            for(size_t k=0;k<rows.size();++k)
                if(const auto &c=rows[k].correction)
                {
                    DNDS_check_throw_info(increments.at(k),"missing rank increment");
                    values[k]=c->trial(*increments[k]);
                    if(c->pressure)
                        gauge.push_back({size_t(_local[k]),c->pressure->Local()});
                } };
        // The branch uses configuration shared by all ranks. Trial failure
        // needs a separate admission only before a dependent reduction.
        const bool combine = _increment || _freeGauge;
        if (combine)
        {
            accepted->LocalStage(trial, "equation correction trial failed on another rank");
            Combine(rows, false, values);
            if (_pressure)
                _pressure->Combine(*_rank, gauge);
        }
        accepted->LocalStage([&]
                             {
            if(!combine) trial();
            for(size_t k=0;k<rows.size();++k)
                if(const auto &c=rows[k].correction)
                {
                    if(c->pressure)
                        c->pressure->Publish(_pressure->Read(_local[k]));
                    c->validate();
                } }, "equation correction candidate rejected on another rank");
        for (size_t k = 0; k < rows.size(); ++k)
            if (const auto &c = rows[k].correction)
                c->commit(values[k]);
    }
}
