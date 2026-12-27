#include "ImmersedColumnKernels.hpp"
#ifdef DNDS_USE_CUDA
#    include "CUDA/ImmersedColumns.hpp"
#endif
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    ImmersedFluxProjection ImmersedFluxProjection::Placed(R::ExecutionContext context) const
    {
        return {rows.To(context.device, context), weights.To(context.device, context),
                observers.CopyTo(context.device, context), route, ghosts, repairedSites, repairedRows, maxSourceDefect, maxRowDefect};
    }

    ImmersedColumnPlan ImmersedColumnPlan::Placed(R::ExecutionContext context) const
    {
        auto placed = sampling;
        if (sampling.polynomial)
            placed.queries = sampling.queries.CopyTo(context.device, context);
        else if (sampling.fixed)
            placed.brackets = sampling.brackets.CopyTo(context.device, context);
        return {columns.To(context.device, context), stations.To(context.device, context),
                projection.Placed(context), route, samples, remote, controls, std::move(placed)};
    }

    ImmersedColumnWorkspace::ImmersedColumnWorkspace(const ImmersedColumnPlan &plan, const PerfectGas &gas,
                                                     const R::Array<real> &state, const R::Array<real> &traces,
                                                     OptionalRef<const R::Array<real>> gradient, bool observe)
        : _hasResults(bool(plan.projection.route)),
          local{plan.columns, plan.stations, plan.projection.rows, plan.projection.weights,
                plan.projection.observers, plan.sampling, plan.controls, gas, plan.remote}
    {
        const auto device = state.GetDevice();
        if (Polynomial())
        {
            local.packed = R::Array<real>(R::RowLayout::Dense(plan.route.SourceRows(), 5), device);
            local.packed.SetName("Cauchy/WallModel/IBM/polynomialSamples", DNDS_ALLOCATION_SITE());
            local.polynomialSamples = R::Array<real>(R::RowLayout::Dense(plan.route.DestinationRows(), 5), device);
            local.polynomialSamples.SetName("Cauchy/WallModel/IBM/receivedPolynomials", DNDS_ALLOCATION_SITE());
        }
        DNDS_check_throw_info(state.Layout().Width() == 5, "immersed wall stations require five flow components");
        local.traces = traces.Clone();
        local.values = R::Array<real>(R::RowLayout::Dense(plan.samples, 6), device);
        local.ghostValues = R::Array<real>(R::RowLayout::Dense(plan.projection.ghosts, 6), device);
        local.traces.SetName("Cauchy/WallModel/IBM/faceTraces", DNDS_ALLOCATION_SITE());
        local.values.SetName("Cauchy/WallModel/IBM/wallFluxSamples", DNDS_ALLOCATION_SITE());
        local.ghostValues.SetName("Cauchy/WallModel/IBM/ghostFluxSamples", DNDS_ALLOCATION_SITE());
        if (observe && !Polynomial())
        {
            // Only six scalars per owned or imported physical site. The
            // observer never projects to faces or evaluates a second RHS.
            auto &fields = observation.emplace(Observation{
                                                   {plan.columns, plan.stations, {}, {}, plan.projection.observers, plan.sampling, plan.controls, gas, plan.remote}})
                               .fields;
            fields.values = R::Array<real>(local.values.Layout(), device);
            fields.ghostValues = R::Array<real>(local.ghostValues.Layout(), device);
            fields.values.SetName("Cauchy/WallModel/IBM/observedSites", DNDS_ALLOCATION_SITE());
            fields.ghostValues.SetName("Cauchy/WallModel/IBM/observedGhostSites", DNDS_ALLOCATION_SITE());
        }
        if (plan.controls.NeedsShortColumn())
        {
            DNDS_check_throw_info(gradient && (gradient->Layout().Width() == 10 || gradient->Layout().Width() == 15),
                                  "mixed immersed columns require five conservative P1 gradients");
            local.gradients = R::Array<real>(R::RowLayout::Dense(plan.route.DestinationRows(), gradient->Layout().Width()), device);
            local.gradients.SetName("Cauchy/WallModel/IBM/donorGradients", DNDS_ALLOCATION_SITE());
        }
    }

    void ImmersedColumnWorkspace::Install(std::vector<R::TransferBinding> &slot, size_t first)
    {
        size_t next = first;
        if (Polynomial())
            _polynomialBinding.emplace(std::move(slot.at(next++)));
        if (local.controls.NeedsShortColumn())
            _gradientBinding.emplace(std::move(slot.at(next++)));
        if (_hasResults)
            _fluxBinding.emplace(std::move(slot.at(next++)));
        if (observation)
        {
            observation->accepted.emplace(std::move(slot.at(next++)));
            if (_hasResults)
                observation->results.emplace(std::move(slot.at(next++)));
        }
        DNDS_check_throw_info(next == slot.size(), "unexpected immersed station binding count");
        slot.erase(slot.begin() + first, slot.end());
    }

    void ImmersedColumnFields::PackPolynomial(const R::LocalCompute &compute, const R::Array<real> &state,
                                              const R::Array<real> &finalized)
    {
        const auto queries = sampling.queries.View(compute.Context().device);
        DNDS_check_throw_info(sampling.polynomial && finalized.RowCount() == state.RowCount() &&
                                  (finalized.Layout().Width() == 25 || finalized.Layout().Width() == 45),
                              "immersed P2 sampling requires current finalized flow coefficients");
        compute.SubmitArrays([queries](R::ExecutionContext context, auto means, auto modes, auto out)
                             {
#ifdef DNDS_USE_CUDA
            if (context.device.space == R::MemorySpace::CUDA)
                return CUDA::PackImmersedSamples(context, queries, means, modes, out);
#endif
            DNDS_check_throw_info(context.device == R::Device::Host(), "immersed sampling backend unavailable");
            OMP::ForRows(0, queries.size(), [&](index i)
                         { SampleImmersedPolynomial(i, queries[i], means, modes, out); }); }, R::ReadAs<R::UniformTableRows>(state), R::ReadAs<R::UniformTableRows>(finalized), R::WriteAs<R::UniformTableRows>(packed));
    }

    void ImmersedColumnFields::MatchReady(const R::LocalCompute &compute, const R::Array<real> &samples, bool mixed)
    {
        DNDS_check_throw_info(!mixed || controls.NeedsShortColumn(), "mixed station gradients unavailable");
        auto model = controls;
        if (!mixed)
            model.etaOverride = 0;
        ImmersedStationSampling targets{{}, sampling.fixed};
        if (sampling.fixed && !sampling.polynomial)
            targets.brackets = sampling.brackets.View(compute.Context().device);
        compute.SubmitArrays([gas = gas, controls = model, sampling = targets](R::ExecutionContext context, auto columns, auto points, auto means, auto gradients, auto matches)
                             {
#ifdef DNDS_USE_CUDA
                if (context.device.space==R::MemorySpace::CUDA)
                    return CUDA::EvaluateImmersedColumns(context,gas,columns,points,means,matches,controls,gradients,sampling);
#endif
                DNDS_check_throw_info(context.device==R::Device::Host(),"immersed column backend unavailable");
                OMP::ForRows(0,matches.RowCount(),[&](index i){
                    for (int j=0;j<6;++j) matches(i,j)=0;
                });
                OMP::ForRows(0,columns.RowCount(),[&](index i){
                    if (controls.NeedsShortColumn())
                        SelectImmersedStation<true>(gas,columns(i,0),points,means,matches,controls,gradients,sampling);
                    else
                        SelectImmersedStation<false>(gas,columns(i,0),points,means,matches,controls,gradients,sampling);
                }); }, R::ReadAs<R::FixedRows<1, 1>>(columns), R::ReadAs<R::FixedRows<1, 1>>(stations), R::ReadAs<R::UniformTableRows>(samples), R::ReadAs<R::UniformTableRows>(mixed ? gradients : samples), R::WriteAs<R::UniformTableRows>(values));
    }

    void ImmersedColumnFields::ProjectReady(const R::LocalCompute &compute)
    {
        compute.SubmitArrays([](R::ExecutionContext context, auto rows, auto weights, auto local, auto ghosts, auto traces)
                             {
#ifdef DNDS_USE_CUDA
                if (context.device.space==R::MemorySpace::CUDA)
                    return CUDA::ProjectImmersedFlux(context, rows, weights, local, ghosts, traces);
#endif
                DNDS_check_throw_info(context.device==R::Device::Host(),"immersed projection backend unavailable");
                OMP::ForRows(0,rows.RowCount(),[&](index i){
                    SumImmersedFlux(rows(i,0),weights,local.RowCount(),local,ghosts,traces);
                }); }, R::ReadAs<R::FixedRows<1, 1>>(rows), R::ReadAs<R::FixedRows<1, 1>>(weights), R::ReadAs<R::UniformTableRows>(values), R::ReadAs<R::UniformTableRows>(ghostValues), R::ReadWriteAs<R::UniformTableRows>(traces));
    }
}
