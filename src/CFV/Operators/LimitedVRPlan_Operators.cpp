#include "CFV/Plans/LimitedVRPlan.hpp"
#include "CFV/Detail/LimitedVRKernels.hpp"
#include "CFV/Detail/LimitedVRTopologyRead.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    void LimitedVRPlan::ValidateRegion(ReconstructionRegion region) const
    {
        _metrics.Validate();
        _partition.Validate();
        DNDS_check_throw_info(region == ReconstructionRegion::All || region == ReconstructionRegion::Core || region == ReconstructionRegion::HaloDependent,
                              "invalid LVR work region");
    }
    void LimitedVRPlan::ValidateSeeds(const FVField &meanScalars, const FVField &baseGates, const R::Array<real> &previous,
                                      const FVField &output, ReconstructionRegion region) const
    {
        ValidateRegion(region);
        _metrics.ValidateField(meanScalars, 2);
        DNDS_check_throw_info(output.Width() == 3 || output.Width() == 4, "LVR seed gate width must be 3 or 4");
        _metrics.ValidateField(baseGates, output.Width());
        _metrics.ValidateField(output, output.Width());
        DNDS_check_throw_info(previous.GetDevice() == Device() && !previous.Layout().IsVariable() && previous.RowCount() == _metrics.NumCell() && previous.Layout().Width() + 1 == output.Width(),
                              "LVR previous-gate shape or placement differs");
        for (const R::Array<real> &source : {std::cref(meanScalars.Owned()), std::cref(meanScalars.Ghost()), std::cref(baseGates.Owned()), std::cref(baseGates.Ghost()), std::cref(previous)})
            DNDS_check_throw_info(!Algebra::Detail::Overlaps(source.Storage(), output.Owned().Storage()), "LVR seed output aliases input");
    }
    void LimitedVRPlan::BuildExtremumSeeds(const FVField &meanScalars, const FVField &baseGates, const R::Array<real> &previous,
                                           FVField &output, const LimitedVRSettings &settings, ReconstructionRegion region) const
    {
        const auto parameters = LimitedVRKernelParameters::FromSettings(settings);
        DNDS_check_throw_info(output.Width() == settings.GateWidth(), "LVR seed output width does not match settings.GateWidth()");
        ValidateSeeds(meanScalars, baseGates, previous, output, region);
        DNDS_check_throw_info(Device() == R::Device::Host(), "synchronous LVR convenience API requires host placement; use its queued overload for CUDA");
        const Detail::LimitedVRTopologyRead topology(_metrics, _neighbors, _boundary, R::ExecutionContext::Host());
        auto scalarRead = meanScalars.Owned().Read(), gateRead = baseGates.Owned().Read(), history = previous.Read();
        std::optional<R::Array<real>::ReadLease> scalarGhost, gateGhost;
        if (region != ReconstructionRegion::Core)
            scalarGhost.emplace(meanScalars.Ghost().Read()), gateGhost.emplace(baseGates.Ghost().Read());
        R::PairReadView<real, R::AccessBoundsChecks, R::UniformTableRows> scalar{scalarRead.View<R::UniformTableRows>(), scalarGhost ? scalarGhost->View<R::UniformTableRows>() : R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>{}};
        R::PairReadView<real, R::AccessBoundsChecks, R::UniformTableRows> gate{gateRead.View<R::UniformTableRows>(), gateGhost ? gateGhost->View<R::UniformTableRows>() : R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>{}};
        const auto prior = history.View<R::UniformTableRows>();
        auto write = output.Owned().Write();
        const auto result = write.View<R::UniformTableRows>();
        const auto &selected = _regionRows.Get(region);
        const auto rows = selected.indices.Read();
        const LocalRowSelection selection{selected.shape, rows.View<Runtime::FixedRows<1>>()};
        topology.Visit([&](const auto &stencil)
                       { Detail::BuildLimitedVRSeeds(stencil, selection, scalar, gate, prior, result, parameters); });
    }
    void LimitedVRPlan::ValidateMaximumInput(const FVField &input, std::array<real, 4> caps, ReconstructionRegion region) const
    {
        ValidateRegion(region);
        DNDS_check_throw_info(input.Width() == 3 || input.Width() == 4, "LVR maximum gate width differs");
        _metrics.ValidateField(input, input.Width());
        for (auto cap : caps)
            DNDS_check_throw_info(std::isfinite(cap) && cap >= 0 && cap <= 1, "invalid LVR saturation cap");
    }
    void LimitedVRPlan::ValidateMaximumOutput(const FVField &input, const FVField &output) const
    {
        _metrics.ValidateField(output, input.Width());
        for (const R::Array<real> &source : {std::cref(input.Owned()), std::cref(input.Ghost())})
            DNDS_check_throw_info(!Algebra::Detail::Overlaps(source.Storage(), output.Owned().Storage()), "LVR maximum output aliases input");
    }
    void LimitedVRPlan::NeighborMaximum(const FVField &input, FVField &output, std::array<bool, 4> active,
                                        bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, ReconstructionRegion region) const
    {
        ValidateMaximumInput(input, caps, region);
        ValidateMaximumOutput(input, output);
        DNDS_check_throw_info(Device() == R::Device::Host(), "synchronous LVR convenience API requires host placement; use its queued overload for CUDA");
        const Detail::LimitedVRTopologyRead topology(_metrics, _neighbors, _boundary, R::ExecutionContext::Host());
        auto owned = input.Owned().Read();
        std::optional<R::Array<real>::ReadLease> ghost;
        if (region != ReconstructionRegion::Core)
            ghost.emplace(input.Ghost().Read());
        R::PairReadView<real, R::AccessBoundsChecks, R::UniformTableRows> source{owned.View<R::UniformTableRows>(), ghost ? ghost->View<R::UniformTableRows>() : R::ArrayView<const real, R::AccessBoundsChecks, R::UniformTableRows>{}};
        auto write = output.Owned().Write();
        const auto result = write.View<R::UniformTableRows>();
        const auto &selected = _regionRows.Get(region);
        const auto rows = selected.indices.Read();
        const LocalRowSelection selection{selected.shape, rows.View<Runtime::FixedRows<1>>()};
        topology.Visit([&](const auto &stencil)
                       { Detail::LimitedVRMaximum(stencil, selection, source, result, active, excludeBoundary, saturatedOnly, caps, {}, 0); });
    }
}
