#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    bool SpatialBatch::LateStations(const DomainSettings &settings)
    {
        const auto &m = settings.numerics.wallModel;
        return settings.immersedWall.Reconstructed() && m.search.enabled &&
               (m.search.sampling == "fixedReconstruction" || m.eta != 0);
    }

    int SpatialBatch::LimiterLayers(const NumericsSettings &numerics)
    {
        if (numerics.limiter != "LVR")
            return -1;
        const auto &s = numerics.limitedVR;
        return s.neighborLayers + std::max({1, s.contactLayers, s.weakAlphaMax > 0 ? s.weakHaloLayers : 0});
    }

    SpatialBatch::SpatialBatch(std::shared_ptr<R::CommunicationContext> control, RankExecution &rank,
                               const DomainPlacement &placement, const SimulationConfig &config,
                               std::vector<index> components)
        : _control(std::move(control)), _transfers(_control->WithPreflight(config.CheckTransferBatches())), _rank(rank), _domains(placement.LocalDomains()), _slotCount(config.Domains().size()),
          _ditr(!config.Time().steady && config.Time().method == "ditr")
    {
        const bool implicit = config.Time().steady || config.Time().method != "ssprk3";
        DNDS_check_throw_info(components.size() == config.Domains().size(), "missing domain shapes");
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<index>{components.data(), components.size()},
                                                   _control->Communicator());
        std::vector<PackedSums::Slot> residuals, sweeps, rates;
        bool checkRates = false;
        bool measure = false;
        for (size_t id = 0; id < components.size(); ++id)
        {
            const auto &settings = config.Domains()[id].settings;
            _lateStations |= LateStations(settings);
            const auto &n = settings.numerics;
            const index members = index(placement.Group(id).ranks.size());
            DNDS_check_throw_info(components[id] > 0, "absent numerical domain");
            const index width = components[id] + 1;
            const bool acm = settings.equation.system == "incompressibleACM";
            checkRates |= acm;
            rates.push_back({width, members});
            residuals.push_back({width + int(acm && !_ditr), members});
            if (_ditr)
                for (int i = 1; i < 4; ++i)
                    residuals.push_back({width, members});
            sweeps.push_back({2, members});
            if (n.reconstruction != "variational")
                continue;
            _limiterLayers = std::max(_limiterLayers, LimiterLayers(n));
            _sweeps = std::max(_sweeps, int(n.reconstructionIterations));
            if (n.limiter == "WBAP")
                _orders = std::max(_orders, int(n.cfv.maxOrder));
            _measureSweeps.resize(_sweeps);
            if (n.reconstructionTolerance > 0 && config.TreeOverset())
                measure = true;
            if (n.reconstructionTolerance > 0)
                for (int k = 1; k <= n.reconstructionIterations; ++k)
                    if (k == n.reconstructionIterations || k % n.reconstructionResidualCheckInterval == 0)
                        measure = _measureSweeps[k - 1] = true;
        }
        _hasAlgebraicRates = checkRates;
        if (!implicit && !measure)
            return;
        const bool nccl = config.Domains().front().settings.execution.nonlinearReduction == "nccl";
        NumericalParticipants participants(_transfers, _domains.empty() ? std::nullopt : std::optional(rank.Device()), nccl);
        if (!participants.Participates())
            return;
        if (measure)
            _sweepSums = std::make_unique<PackedSums>(participants, rank.Device(), std::move(sweeps));
        if (implicit && checkRates && !_ditr)
            _rateSums = std::make_unique<PackedSums>(participants, rank.Device(), std::move(rates));
        if (implicit)
            _residualSums = std::make_unique<PackedSums>(participants, rank.Device(), std::move(residuals));
    }

    SpatialBatch::SpatialBatch(RankExecution &rank, const FiniteVolume &plan)
        : _control(plan.Metrics().Communication()), _transfers(_control->WithPreflight(plan.Settings().CheckTransferBatch())), _rank(rank), _domains{0}, _ditr(false)
    {
        const auto &n = plan.Settings().numerics;
        _lateStations = LateStations(plan.Settings());
        if (n.reconstruction == "variational" && n.limiter == "WBAP")
            _orders = n.cfv.maxOrder;
    }

    SpatialBatch::SpatialBatch(RankExecution &rank, const FiniteVolume &plan, index components, const TimeSettings &time)
        : SpatialBatch(rank, plan)
    {
        _ditr = !time.steady && time.method == "ditr";
        _hasAlgebraicRates = plan.Settings().equation.system == "incompressibleACM";
        const auto &n = plan.Settings().numerics;
        _limiterLayers = LimiterLayers(n);
        _sweeps = n.reconstruction == "variational" ? n.reconstructionIterations : 0;
        _orders = _sweeps && n.limiter == "WBAP" ? n.cfv.maxOrder : 0;
        _measureSweeps.resize(_sweeps);
        const index members = MPIInfo(_control->Communicator()).size;
        const bool implicit = time.steady || time.method != "ssprk3";
        if (!implicit && !(n.reconstructionTolerance > 0 && _sweeps))
            return;
        NumericalParticipants participants(_transfers, rank.Device(), plan.Settings().execution.nonlinearReduction == "nccl");
        if (implicit)
        {
            const bool acm = plan.Settings().equation.system == "incompressibleACM";
            if (acm && !_ditr)
                _rateSums = std::make_unique<PackedSums>(participants, rank.Device(), std::vector<PackedSums::Slot>{{components + 1, members}});
            _residualSums = std::make_unique<PackedSums>(participants, rank.Device(),
                                                         std::vector<PackedSums::Slot>(_ditr ? 4 : 1, {components + 1 + int(acm && !_ditr), members}));
        }
        if (n.reconstructionTolerance > 0 && _sweeps)
        {
            _sweepSums = std::make_unique<PackedSums>(participants, rank.Device(),
                                                      std::vector<PackedSums::Slot>{{2, members}});
            for (int k = 1; k <= _sweeps; ++k)
                _measureSweeps[k - 1] = k == _sweeps || k % n.reconstructionResidualCheckInterval == 0;
        }
    }

    void SpatialBatch::CombineResiduals(const std::vector<LocalNormSlots> &norms, std::exception_ptr failure)
    {
        Combine(_residualSums.get(), norms, _ditr ? 4 : 1, true, failure);
    }

    void SpatialBatch::CombineRateChecks(const std::vector<LocalNormSlots> &norms)
    {
        auto *table = _ditr ? _residualSums.get() : _rateSums.get();
        if (_hasAlgebraicRates)
            Combine(table, norms, _ditr ? 4 : 1, false);
        else
            for (const auto &slots : norms)
                for (const auto &slot : slots)
                    DNDS_check_throw_info(!slot, "unregistered algebraic rate check");
    }

    void SpatialBatch::Combine(PackedSums *table, const std::vector<LocalNormSlots> &norms, size_t width, bool required,
                               std::exception_ptr failure)
    {
        std::vector<PackedSums::Contribution> parts;
        if (!failure)
            try
            {
                DNDS_check_throw_info(norms.size() == _domains.size(), "incomplete norm batch");
                DNDS_check_throw_info(table || norms.empty(), "missing reduction participant");
                for (size_t i = 0; i < norms.size(); ++i)
                {
                    DNDS_check_throw_info(!required || norms[i][0], "missing stopping residual");
                    for (size_t stage = 0; stage < width; ++stage)
                        if (const auto &norm = norms[i][stage])
                            parts.push_back({size_t(_domains[i]) * width + stage, norm->Local()});
                }
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("norm contribution preparation failed");
                failure = std::current_exception();
            }
        PackedSums::CombineBatch(*_control, table, _rank, parts, failure);
        for (size_t i = 0; i < norms.size(); ++i)
            for (size_t stage = 0; stage < width; ++stage)
                if (const auto &norm = norms[i][stage])
                    norm->Publish(table->Read(size_t(_domains[i]) * width + stage));
    }
}
