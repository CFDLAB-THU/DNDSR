#include "CFV/Plans/LimitedVRPlan.hpp"
#include "CFV/Detail/LimitedVRKernels.hpp"
#include "CFV/Detail/LimitedVRTopologyRead.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    void LimitedVRPlan::BuildExtremumSeeds(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                           const FVField &meanScalars, const FVField &baseGates, const R::Array<real> &previous,
                                           FVField &output, const LimitedVRSettings &settings, ReconstructionRegion region) const
    {
        ValidateSeeds(meanScalars, baseGates, previous, output, region);
        const auto parameters = LimitedVRKernelParameters::FromSettings(settings);
        DNDS_check_throw_info(output.Width() == settings.GateWidth(), "LVR seed output width does not match settings.GateWidth()");
        DNDS_check_throw_info(stream.Context().device == Device(), "LVR stream placement differs");
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(Device() == R::Device::Host(), "CUDA LVR kernels are not built");
#endif
        auto topology = std::make_shared<Detail::LimitedVRTopologyRead>(_metrics, _neighbors, _boundary, stream.Context());
        const auto &selected = _regionRows.Get(region);
        const auto outputOperand = _metrics.IsCartesian() ? R::ReadWriteAs<R::UniformTableRows>(output.Owned())
                                                          : R::WriteAs<R::UniformTableRows>(output.Owned());
        topology->Visit([&](const auto &stencil)
                        { R::SubmitArrays(engine, stream, [topology, stencil, shape = selected.shape, parameters](R::ExecutionContext context, auto rows, auto scalar, auto scalarGhost, auto gate, auto gateGhost, auto prior, auto result)
                                          {
                            const LocalRowSelection selection{shape, rows};
                            const Detail::LVRField scalars{scalar, scalarGhost}, gates{gate, gateGhost};
                            if (context.device == R::Device::Host())
                                Detail::BuildLimitedVRSeeds(stencil, selection, scalars, gates, prior, result, parameters);
#ifdef DNDS_USE_CUDA
                            else
                                Detail::LaunchLimitedVRSeeds(context, stencil, selection, scalars, gates, prior, result, parameters);
#endif
                            topology->Complete(R::Completion::Record(context)); }, R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::UniformTableRows>(meanScalars.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? _empty : meanScalars.Ghost()), R::ReadAs<R::UniformTableRows>(baseGates.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? _empty : baseGates.Ghost()), R::ReadAs<R::UniformTableRows>(previous), outputOperand); });
    }
    template <class Kernel, class... Writes>
    void LimitedVRPlan::QueueMaximum(R::EagerEngine &engine, const R::ExecutionStream &stream, const FVField &input,
                                     ReconstructionRegion region, const R::Array<real> *base, unsigned mergeMask,
                                     Kernel kernel, Writes &&...writes) const
    {
        DNDS_check_throw_info((mergeMask & ~3u) == 0 && (!mergeMask || base), "invalid LVR base merge");
        if (base)
            DNDS_check_throw_info(base->GetDevice() == Device() && !base->Layout().IsVariable() &&
                                      base->RowCount() == _metrics.NumCell() && base->Layout().Width() >= 2,
                                  "LVR merge base shape or placement differs");
        DNDS_check_throw_info(stream.Context().device == Device(), "LVR stream placement differs");
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(Device() == R::Device::Host(), "CUDA LVR kernels are not built");
#endif
        auto topology = std::make_shared<Detail::LimitedVRTopologyRead>(_metrics, _neighbors, _boundary, stream.Context());
        const auto &selected = _regionRows.Get(region);
        topology->Visit([&](const auto &stencil)
                        { R::SubmitArrays(engine, stream, [topology, stencil, shape = selected.shape, kernel](R::ExecutionContext context, auto indices, auto owned, auto ghost, auto base, auto... outputs)
                                          {
                            kernel(context, stencil, LocalRowSelection{shape, indices}, Detail::LVRField{owned, ghost}, base, outputs...);
                            topology->Complete(R::Completion::Record(context)); }, R::ReadAs<R::FixedRows<1>>(selected.indices), R::ReadAs<R::UniformTableRows>(input.Owned()), R::ReadAs<R::UniformTableRows>(region == ReconstructionRegion::Core ? _empty : input.Ghost()), R::ReadAs<R::UniformTableRows>(base ? *base : _empty), std::forward<Writes>(writes)...); });
    }
    void LimitedVRPlan::NeighborMaximum(R::EagerEngine &engine, const R::ExecutionStream &stream, const FVField &input, FVField &output,
                                        std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                        std::array<real, 4> caps, ReconstructionRegion region, const R::Array<real> *base, unsigned mergeMask) const
    {
        ValidateMaximumInput(input, caps, region);
        ValidateMaximumOutput(input, output);
        if (base)
            DNDS_check_throw_info(!Algebra::Detail::Overlaps(base->Storage(), output.Owned().Storage()), "LVR maximum output aliases merge base");
        QueueMaximum(engine, stream, input, region, base, mergeMask, [=](R::ExecutionContext context, auto stencil, auto rows, auto source, auto baseView, auto result)
                     {
                         if (context.device == R::Device::Host())
                             Detail::LimitedVRMaximum(stencil, rows, source, result, active, excludeBoundary, saturatedOnly, caps, baseView, mergeMask);
#ifdef DNDS_USE_CUDA
                         else
                             Detail::LaunchLimitedVRMaximum(context, stencil, rows, source, result, active, excludeBoundary, saturatedOnly, caps, baseView, mergeMask);
#endif
                     },
                     _metrics.IsCartesian() ? R::ReadWriteAs<R::UniformTableRows>(output.Owned()) : R::WriteAs<R::UniformTableRows>(output.Owned()));
    }
    void LimitedVRPlan::PublishNeighborMaximum(R::EagerEngine &engine, const R::ExecutionStream &stream, const FVField &input,
                                               std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                               std::array<real, 4> caps, ReconstructionRegion region, const R::Array<real> *base,
                                               unsigned mergeMask, R::Array<real> &history, R::Array<real> &penalty, LimitedVRTemporalUpdate update) const
    {
        ValidateMaximumInput(input, caps, region);
        DNDS_check_throw_info(history.GetDevice() == Device() && !history.Layout().IsVariable() &&
                                  history.RowCount() == _metrics.NumCell() && history.Layout().Width() + 1 == input.Width() &&
                                  penalty.GetDevice() == Device() && !penalty.Layout().IsVariable() &&
                                  penalty.RowCount() == _metrics.NumCell() && penalty.Layout().Width() == 1,
                              "LVR terminal publication shape or placement differs");
        DNDS_check_throw_info(!Algebra::Detail::Overlaps(history.Storage(), penalty.Storage()), "LVR terminal history aliases penalty");
        for (const auto *source : {&input.Owned(), &input.Ghost(), base})
            if (source)
                DNDS_check_throw_info(!Algebra::Detail::Overlaps(source->Storage(), history.Storage()) &&
                                          !Algebra::Detail::Overlaps(source->Storage(), penalty.Storage()),
                                      "LVR terminal output aliases its input");
        QueueMaximum(engine, stream, input, region, base, mergeMask, [=](R::ExecutionContext context, auto stencil, auto rows, auto source, auto baseView, auto prior, auto alpha)
                     {
                         if (context.device == R::Device::Host())
                             Detail::PublishLimitedVRMaximum(stencil, rows, source, active, excludeBoundary, saturatedOnly, caps, baseView, mergeMask, prior, alpha, update);
#ifdef DNDS_USE_CUDA
                         else
                             Detail::LaunchPublishLimitedVRMaximum(context, stencil, rows, source, active, excludeBoundary, saturatedOnly, caps, baseView, mergeMask, prior, alpha, update);
#endif
                     },
                     R::ReadWriteAs<R::UniformTableRows>(history), _metrics.IsCartesian() ? R::ReadWriteAs<R::FixedRows<1>>(penalty) : R::WriteAs<R::FixedRows<1>>(penalty));
    }
}
