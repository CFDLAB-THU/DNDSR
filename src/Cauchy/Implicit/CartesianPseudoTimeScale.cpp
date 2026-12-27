#include "Cauchy/Implicit/CartesianPseudoTimeScale.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Implicit/CartesianPseudoTimeScaleKernels.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <exception>
#include <memory>

namespace DNDS::Cauchy
{
    namespace
    {
        namespace R = Runtime;
        using Operation = Detail::PseudoTimeScaleOperation;

        R::Array<real> AllocateFactors(const CFV::FiniteVolumePlan &geometry)
        {
            const auto rows = geometry.CellSmoothScaleIterations() ? geometry.NumCell() : 0;
            R::Array<real> factors(R::RowLayout::Dense(rows, 1), geometry.Device());
            factors.SetName("nonlinear/Cartesian/pseudoTimeScale", DNDS_ALLOCATION_SITE());
            return factors;
        }

        void ApplyScale(const CFV::FiniteVolumeRead &retained, R::ExecutionContext context,
                        Operation operation, R::PairReadView<real> input, R::ArrayView<real> output)
        {
            retained.VisitTyped([&](const auto &metric)
                                {
                using View = std::decay_t<decltype(metric)>;
                if constexpr (!std::is_same_v<View, CFV::FiniteVolumeHostView>)
                {
                    constexpr int dim = std::is_same_v<View, CFV::CartesianFiniteVolumeView<2>> ? 2 : 3;
                    Detail::CartesianPseudoTimeScaleView<dim> request{metric, input, output, operation};
                    if (context.device == R::Device::Host())
                        OMP::ForSetupRows(0, output.RowCount(), [&](index cell) { request.Run(cell); });
                    else
                    {
#ifdef DNDS_USE_CUDA
                        Detail::LaunchCartesianPseudoTimeScale(context, request);
#else
                        DNDS_check_throw_info(false, "CUDA pseudo-time smoothing is unavailable in this build");
#endif
                    }
                } });
        }

        // One reusable ping-pong pair and a pinned metric view per member.
        // Every queued launch retains both the view and its array operands.
        struct ScaleWork
        {
            const int passes;
            std::shared_ptr<CFV::FiniteVolumeRead> geometry;
            std::array<CFV::FVField, 2> fields;

            ScaleWork(const CFV::FiniteVolumePlan &metrics, R::ExecutionContext context)
                : passes(metrics.CellSmoothScaleIterations()),
                  geometry(std::make_shared<CFV::FiniteVolumeRead>(metrics.AcquireRead(context))),
                  fields{metrics.BuildField(1), metrics.BuildField(1)} {}

            void Produce(OperatorSchedule &schedule, int completed)
            {
                auto &out = fields[completed % 2].Owned();
                if (!completed)
                    schedule.SubmitArrays([read = geometry](auto context, auto output)
                                          { ApplyScale(*read, context, Operation::Initialize, {}, output); },
                                          R::Write(out));
                else
                {
                    const auto &in = fields[(completed - 1) % 2];
                    schedule.SubmitArrays([read = geometry](auto context, auto owned, auto ghost, auto output)
                                          { ApplyScale(*read, context, Operation::Filter, {owned, ghost}, output); },
                                          R::Read(in.Owned()), R::Read(in.Ghost()), R::Write(out));
                }
            }
            void Normalize(OperatorSchedule &schedule, R::Array<real> &factors)
            {
                schedule.SubmitArrays([read = geometry](auto context, auto owned, auto output)
                                      { ApplyScale(*read, context, Operation::Normalize, {owned, {}}, output); },
                                      R::Read(fields[passes % 2].Owned()), R::Write(factors));
            }
        };
    }

    std::optional<Runtime::Array<real>> PreparePseudoTimeScale(const FiniteVolume &fv, Runtime::ExecutionContext context)
    {
        const auto &metrics = fv.Metrics();
        if (!metrics.IsCartesian() || !metrics.CellSmoothScaleIterations())
            return {};
        return BuildCartesianPseudoTimeScale(metrics, context, [&](CFV::FVField &field)
                                             { return fv.BindHalo(field); });
    }

    std::vector<std::optional<Runtime::Array<real>>> PreparePseudoTimeScales(
        const Runtime::CommunicationContext &control, RankExecution &rank,
        const std::vector<std::optional<PseudoTimeInput>> &slots)
    {
        const MPIInfo mpi(control.Communicator());
        const int count = slots.size() <= size_t(INT_MAX / 2) ? int(slots.size()) : -1;
        std::array<int, 2> extent{count, -count};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, mpi.comm);
        DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1], "pseudo-time scale slot counts differ");
        if (!count)
            return {};

        std::vector<std::optional<R::Array<real>>> result;
        std::vector<int> limits;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(slots.size());
            limits.assign(2 * slots.size(), INT_MAX);
            for (size_t k = 0; k < slots.size(); ++k)
                if (slots[k])
                {
                    const auto &metrics = slots[k]->plan.Metrics();
                    metrics.Validate();
                    const int passes = metrics.IsCartesian() ? metrics.CellSmoothScaleIterations() : 0;
                    DNDS_check_throw_info(passes >= 0 && (!passes || metrics.Device() == rank.Device()),
                                          "invalid Cartesian smoothing passes or placement");
                    limits[2 * k] = passes;
                    limits[2 * k + 1] = -passes;
                } }, "invalid pseudo-time scale input on another rank");
        MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<int>{limits.data(), limits.size()}, mpi.comm);
        int rounds = 0;
        for (size_t k = 0; k < slots.size(); ++k)
            if (limits[2 * k + 1] != INT_MAX)
            {
                DNDS_check_throw_info(limits[2 * k] == -limits[2 * k + 1], "pseudo-time smoothing passes disagree");
                rounds = std::max(rounds, limits[2 * k]);
            }
        if (!rounds)
            return result;

        std::vector<std::optional<ScaleWork>> work;
        std::vector<std::vector<SpatialPreparation::Halo>> halos;
        std::vector<const R::TransferBinding *> ready;
        MPI::LocalStage(mpi, [&]
                        {
            work.resize(slots.size());
            halos.resize(slots.size());
            ready.reserve(slots.size());
            for (size_t k = 0; k < slots.size(); ++k)
                if (slots[k] && limits[2 * k] > 0)
                {
                    const auto &plan = slots[k]->plan;
                    result[k].emplace(AllocateFactors(plan.Metrics()));
                    auto &member = work[k].emplace(plan.Metrics(), rank.Compute().Context());
                    halos[k].push_back({plan, member.fields[0], "pseudo-time-scale-even"});
                    if (member.passes > 1)
                        halos[k].push_back({plan, member.fields[1], "pseudo-time-scale-odd"});
                } }, "pseudo-time scale allocation failed on another rank");
        // BindHalos agrees exact group membership and transport for every
        // participating slot, including members with no local cells.
        const auto bindings = SpatialPreparation::BindHalos(mpi, halos);
        OperatorSchedule schedule(rank.Engine(), rank.Compute(), rank.Communication(), false);
        // The initial values feed round zero. Each later prefix consumes
        // the preceding halo and normalizes members at their own last pass.
        const auto produce = [&](int completed)
        {
            ready.clear();
            for (size_t k = 0; k < work.size(); ++k)
                if (work[k] && completed <= work[k]->passes)
                {
                    work[k]->Produce(schedule, completed);
                    if (completed == work[k]->passes)
                        work[k]->Normalize(schedule, *result[k]);
                    else
                        ready.push_back(&bindings[k][completed % 2]);
                }
        };
        // Previously submitted CPU waits can still require controller MPI
        // progress. Drain them before entering a failure or final agreement.
        const auto drain = [&](std::exception_ptr &failure)
        {
            try
            {
                schedule.Join();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("pseudo-time scale execution failed");
                if (!failure)
                    failure = std::current_exception();
            }
        };
        for (int pass = 0; pass < rounds; ++pass)
        {
            R::StreamEvent producer;
            std::exception_ptr failure;
            try
            {
                produce(pass);
                producer = rank.Compute().Record();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("pseudo-time scale producer failed");
                failure = std::current_exception();
                drain(failure);
            }
            auto posted = R::TransferBatch::SubmitAfter(control, rank.Engine(), rank.Communication(),
                                                        std::move(producer), ready, failure);
            try
            {
                schedule.Await(posted);
            }
            catch (...)
            {
                MPI::AbortCaught(mpi.comm, "pseudo-time halo transfer failed after posting");
            }
        }
        std::exception_ptr failure;
        try
        {
            produce(rounds);
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("pseudo-time scale normalization failed");
            failure = std::current_exception();
        }
        drain(failure);
        MPI::LocalStage(mpi, [&]
                        {
            if (failure)
                std::rethrow_exception(failure); }, "pseudo-time factor completion failed on another rank");
        return result;
    }

    Runtime::Array<real> BuildCartesianPseudoTimeScale(
        const CFV::FiniteVolumePlan &geometry, Runtime::ExecutionContext context,
        const std::function<Runtime::TransferBinding(CFV::FVField &)> &bindHalo)
    {
        geometry.Validate();
        DNDS_check_throw_info(geometry.IsCartesian() && geometry.Device() == context.device,
                              "Cartesian pseudo-time scale requires matching geometry and placement");
        const int passes = geometry.CellSmoothScaleIterations();
        DNDS_check_throw_info(passes >= 0, "negative pseudo-time smoothing passes");
        Geom::Setup::AgreeControl(geometry.Communication(), std::array<uint64_t, 1>{uint64_t(passes)});
        auto factors = AllocateFactors(geometry);
        if (!passes)
            return factors;
        auto first = geometry.BuildField(1), second = geometry.BuildField(1);
        const auto bind = [&](CFV::FVField &field)
        { return bindHalo ? bindHalo(field) : geometry.BindHalo(field); };
        const auto firstHalo = bind(first), secondHalo = bind(second);
        const auto retained = geometry.AcquireRead(context);
        const auto run = [&](Operation operation, const CFV::FVField *input, R::Array<real> &output)
        {
            std::optional<R::Array<real>::ReadLease> owned, ghost;
            if (input)
            {
                owned.emplace(input->Owned().Read(context));
                ghost.emplace(input->Ghost().Read(context));
            }
            auto write = output.Write(context);
            R::PairReadView<real> values{};
            if (input)
                values = {owned->View(), ghost->View()};
            ApplyScale(retained, context, operation, values, write.View());
            const auto complete = R::Completion::Record(context);
            if (owned)
                owned->Complete(complete);
            if (ghost)
                ghost->Complete(complete);
            write.Complete(complete);
            complete.Wait();
        };
        run(Operation::Initialize, nullptr, first.Owned());
        for (int pass = 0; pass < passes; ++pass)
        {
            auto &input = pass % 2 ? second : first;
            auto &output = pass % 2 ? first : second;
            (pass % 2 ? secondHalo : firstHalo).Begin(context).Wait();
            run(Operation::Filter, &input, output.Owned());
        }
        run(Operation::Normalize, passes % 2 ? &second : &first, factors);
        return factors;
    }
}
