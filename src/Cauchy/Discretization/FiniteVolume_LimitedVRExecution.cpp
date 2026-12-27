#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/LimitedVRInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeLimitedVRKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeLimitedVRKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeGradientKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeGradientKernels.hpp"
#include "DNDS/Algebra/DofAlgebra.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "Cauchy/Physics/ReconstructionPositivity.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    namespace
    {
        /// CUDA specialization admits only combined AoS. Uniform CPU views
        /// retain general field layouts; conversion here is wrapper-local.
        template <class T>
        auto AoS(R::ArrayView<T, R::AccessBoundsChecks, R::UniformTableRows> view)
        {
            return R::ArrayView<T, R::AccessBoundsChecks, R::TableRows>{view.data, view.offsets, view.rows, view.width, view.stride, view.sizes, view.kind, view.device};
        }
    }

    void FiniteVolume::LimitedVRWorkspace::Prepare(Pass &p)
    {
        const auto &data = p.data;
        const auto &state = p.state;
        auto &previous = p.previous;
        const bool newStage = p.newStage;
        const auto &settings = data.settings.numerics.limitedVR;
        const auto flow = state.LocateBlock("flow");
        const auto &mean = state.PhysicalField(flow.physicalField);
        const bool refreshWeak = settings.weakAlphaMax > 0 && (!settings.weakFreezeWithinImplicitStage || newStage);
        auto seedSettings = settings;
        if (!refreshWeak)
            seedSettings.weakHaloLayers = 0;
        auto parameters = CFV::LimitedVRKernelParameters::FromSettings(seedSettings);
        if (!refreshWeak)
            parameters.weakAlphaMax = 0;
        const auto gateWidth = settings.GateWidth();
        const auto placement = p.data.metrics.Device();
        const bool cuda = placement != R::Device::Host();
        // The immutable shared publication pins topology, metric fields and
        // compact periodic maps through all CPU worker/device submissions.
        p.stencil = std::make_shared<FiniteVolumeStencilStorage::ReadAccess>(data.stencil.Read({placement, nullptr}));
        const auto &metrics = p.metrics = std::make_shared<CFV::FiniteVolumeRead>(data.metrics.AcquireRead(p.compute.Context()));

        // Admit the entire history set before any new halo can be posted.
        DNDS_check_throw_info(p.compute.Context().device == placement &&
                                  mean.Device() == placement && previous.GetDevice() == placement,
                              "LVR stream or field placement differs");
        if (cuda)
            DNDS_check_throw_info(mean.Owned().Layout().Kind() == R::RowLayoutKind::Table &&
                                      mean.Ghost().Layout().Kind() == R::RowLayoutKind::Table,
                                  "CUDA LVR requires combined AoS");
        auto probe = previous.Write({placement, nullptr});
        probe.CancelUnmodified();
        // CFV holds inactive destinations. These private buffers belong to one
        // immutable workspace publication, so initialize their inactive rows
        // once; no repeated zero pass is needed on subsequent Build calls.
        const bool initializeInactive = !inactiveInitialized && metrics->VisitTyped([&](const auto &view)
                                                                                    {
            if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CFV::FiniteVolumeHostView>)
                return view.active != nullptr;
            else
                return view.activeFaces.owned.RowCount() < data.metrics.NumCell(); });
        if (initializeInactive)
        {
            const auto clear = [&](R::Array<real> &array)
            {
                p.compute.SubmitArrays([metrics](R::ExecutionContext context, auto output)
                                       { metrics->VisitCells([&](const auto &cells)
                                                             {
                                                                 if (context.device == R::Device::Host())
                                                                     CPU::ZeroInactiveGradientRows(cells, 0, output);
#ifdef DNDS_USE_CUDA
                                                                 else
                                                                     CUDA::ZeroInactiveGradientRows(context, cells, 0, AoS(output));
#endif
                                                             }); }, R::ReadWriteAs<R::UniformTableRows>(array));
            };
            for (auto &target : targetCoefficients)
                clear(target.Owned());
            clear(seeds.Owned());
            clear(temporary.Owned());
            // alpha is already initialized to zero by the workspace constructor.
        }
        if (cuda)
        {
#ifdef DNDS_USE_CUDA
            if (!device)
            {
                const index cells = data.metrics.NumCell(), ghosts = data.metrics.NumCellProc() - cells, faces = data.stencil.stencilFaces.RowCount();
                device.emplace(DeviceStorage{
                    R::Array<real>(R::RowLayout::Dense(faces, gateWidth), placement),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(cells, 1), placement),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(ghosts, 1), placement),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(faces, 1), placement),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(std::max({cells, ghosts, faces}) + 1), 1), placement),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), placement)});
                device->sensors.SetName("Cauchy/LVR/faceSensors", DNDS_ALLOCATION_SITE());
                device->ownedStatus.SetName("Cauchy/LVR/ownedStatus", DNDS_ALLOCATION_SITE());
                device->ghostStatus.SetName("Cauchy/LVR/ghostStatus", DNDS_ALLOCATION_SITE());
                device->faceStatus.SetName("Cauchy/LVR/faceStatus", DNDS_ALLOCATION_SITE());
                device->partialStatus.SetName("Cauchy/LVR/statusPartials", DNDS_ALLOCATION_SITE());
                device->resultStatus.SetName("Cauchy/LVR/status", DNDS_ALLOCATION_SITE());
            }
            p.compute.SubmitArrays([](R::ExecutionContext context, auto status)
                                   { CUDA::ClearNumericalStatus(context, status); }, R::WriteAs<R::FixedRows<1>>(device->resultStatus));
#else
            DNDS_check_throw_info(false, "CUDA LVR is not built");
#endif
        }
        const bool correctPressure = parameters.pressureCorrection && settings.alphaMax > 0;
        const bool correctContact = parameters.contactCorrection && settings.contactAlphaMax > 0;
        p.refreshWeak = refreshWeak;
        p.seedSettings = seedSettings;
        p.pressureLayers = correctPressure ? 1 : 0;
        p.contactLayers = correctContact ? settings.contactLayers : 0;
        p.weakLayers = refreshWeak ? settings.weakHaloLayers - int(parameters.weakFirstMaximum) : 0;
    }

    void FiniteVolume::LimitedVRWorkspace::Accumulate(const Pass &p, const R::Array<NumericalStatus> &rows)
    {
#ifdef DNDS_USE_CUDA
        if (p.data.metrics.Device() != R::Device::Host())
            p.compute.SubmitArrays([](R::ExecutionContext context, auto rows, auto partial, auto result)
                                   { CUDA::ReduceNumericalStatus(context, rows, result.ConstView(), partial, result); }, R::ReadAs<R::FixedRows<1>>(rows), R::WriteAs<R::FixedRows<1>>(device->partialStatus), R::ReadWriteAs<R::FixedRows<1>>(device->resultStatus));
#endif
    }

    void FiniteVolume::LimitedVRWorkspace::PrepareScalars(const Pass &p)
    {
        const auto &data = p.data;
        const auto &state = p.state;
        const auto placement = p.data.metrics.Device();
        const bool cuda = placement != R::Device::Host();
        const auto &metrics = p.metrics;
        const auto &gradients = p.gradients;
        const auto gateWidth = p.seedSettings.GateWidth();
        const auto flow = state.LocateBlock("flow");
        const auto &mean = state.PhysicalField(flow.physicalField);
        const auto &gas = data.equation.Gas();
        auto &ownedStatus = cuda ? device->ownedStatus : emptyStatus;
        auto &ghostStatus = cuda ? device->ghostStatus : emptyStatus;
        const auto fill = [&](bool ghost)
        {
            const auto &values = ghost ? mean.Ghost() : mean.Owned();
            auto &out = ghost ? scalars.Ghost() : scalars.Owned();
            auto &status = ghost ? ghostStatus : ownedStatus;
            p.compute.SubmitArrays([metrics, gas, first = flow.firstComponent, offset = ghost ? data.metrics.NumCell() : index(0)](R::ExecutionContext context, auto means, auto output, auto status)
                                   { metrics->VisitCells([&](const auto &cells)
                                                         {
                                                             if (context.device == R::Device::Host())
                                                                 CPU::PrepareLVRScalars(cells, means, output, gas, first, offset);
#ifdef DNDS_USE_CUDA
                                                             else
                                                                 CUDA::PrepareLVRScalars(context, cells, AoS(means), AoS(output), gas, first, offset, status);
#endif
                                                         }); }, R::ReadAs<R::UniformTableRows>(values), R::WriteAs<R::UniformTableRows>(out), R::WriteAs<R::FixedRows<1>>(status));
            Accumulate(p, status);
        };
        fill(false);
        fill(true);
        for (index field = 0; field < state.PhysicalFieldNumber(); ++field)
            data.gradient.ConvertToCoefficients(p.compute, gradients[field], *data.reconstruction, targetCoefficients[field]);

        const index faceCount = data.stencil.stencilFaces.RowCount();
        if (!cuda && !cpuSensors)
        {
            cpuSensors.emplace(R::RowLayout::Dense(faceCount, gateWidth));
            cpuSensors->SetName("Cauchy/LVR/faceSensors", DNDS_ALLOCATION_SITE());
        }
    }

    void FiniteVolume::LimitedVRWorkspace::Sample(const Pass &p, CFV::ReconstructionRegion region)
    {
        const auto &data = p.data;
        const auto &state = p.state;
        const auto placement = p.data.metrics.Device();
        const bool cuda = placement != R::Device::Host();
        const auto &stencil = p.stencil;
        const auto &gradients = p.gradients;
        const auto &rawFlowGradient = p.rawFlowGradient;
        const bool refreshWeak = p.refreshWeak;
        auto parameters = CFV::LimitedVRKernelParameters::FromSettings(p.seedSettings);
        if (!refreshWeak)
            parameters.weakAlphaMax = 0;
        const auto flow = state.LocateBlock("flow");
        const auto &mean = state.PhysicalField(flow.physicalField);
        const auto &gradient = gradients[flow.physicalField];
        const auto &gas = data.equation.Gas();
        const auto bounds = data.FixedFlowThermalBounds();
        const int dimension = data.metrics.Dimension();
        const index faceCount = data.stencil.stencilFaces.RowCount();
        auto &sensors = cuda ? device->sensors : *cpuSensors;
        auto &faceStatus = cuda ? device->faceStatus : emptyStatus;
        const R::Array<real> empty(R::RowLayout::Dense(0, 1), placement);
        const bool core = region == CFV::ReconstructionRegion::Core;
        const bool all = region == CFV::ReconstructionRegion::All;
        const auto selection = all ? R::RowSelectionShape::AllRows(faceCount)
                                   : data.stencil.auxiliaryRegions[size_t(core ? AuxiliaryRegion::Core : AuxiliaryRegion::Dependent)].faces;
        p.compute.SubmitArrays([stencil, dimension, first = flow.firstComponent, gas, bounds, parameters, selection, all, core](R::ExecutionContext context, auto own, auto ghost, auto gradOwn, auto gradGhost, auto rawOwn, auto rawGhost, auto output, auto status)
                               {
                                   const auto rows = stencil->VisitTyped([&](const auto &view)
                                                                         { return LocalRowSelection{selection, all ? decltype(view.auxiliaryCoreFaces){} : (core ? view.auxiliaryCoreFaces : view.auxiliaryDependentFaces)}; });
                                   if (context.device == R::Device::Host())
                                       stencil->VisitTyped([&](const auto &view)
                                                           {
                                    const auto result = CPU::BuildLVRFaceSensors(view, {own, ghost}, {gradOwn, gradGhost}, {rawOwn, rawGhost},
                                                                                dimension, first, gas, bounds, parameters, output, rows);
                                    // Stop the local lane before invalid sensors can reach
                                    // Gather. The controller observes the worker exception.
                                    DNDS_check_throw_info(result, "BuildLVRFaceSensors failed at row " + std::to_string(result.row) +
                                        " point " + std::to_string(result.point) + " code " + std::to_string(int(result.code)) +
                                        " detail " + std::to_string(result.detail)); });
#ifdef DNDS_USE_CUDA
                                   else
                                       stencil->VisitKernelDescriptor([&](const auto &descriptor)
                                                                      { CUDA::BuildLVRFaceSensors(context, descriptor, {AoS(own), AoS(ghost)},
                                                                                                  {AoS(gradOwn), AoS(gradGhost)}, {AoS(rawOwn), AoS(rawGhost)}, dimension, first, gas, bounds, parameters, AoS(output), status, rows); });
#endif
                               },
                               R::ReadAs<R::UniformTableRows>(mean.Owned()), R::ReadAs<R::UniformTableRows>(core ? empty : mean.Ghost()), R::ReadAs<R::UniformTableRows>(gradient.Owned()), R::ReadAs<R::UniformTableRows>(core ? empty : gradient.Ghost()), R::ReadAs<R::UniformTableRows>(refreshWeak ? rawFlowGradient.Owned() : empty), R::ReadAs<R::UniformTableRows>(refreshWeak && !core ? rawFlowGradient.Ghost() : empty), R::ReadWriteAs<R::UniformTableRows>(sensors), R::ReadWriteAs<R::FixedRows<1>>(faceStatus));
    }

    void FiniteVolume::LimitedVRWorkspace::Gather(const Pass &p)
    {
        const auto placement = p.data.metrics.Device();
        const bool cuda = placement != R::Device::Host();
        const auto &stencil = p.stencil;
        auto &ownedStatus = cuda ? device->ownedStatus : emptyStatus;
        auto &sensors = cuda ? device->sensors : *cpuSensors;
        auto &faceStatus = cuda ? device->faceStatus : emptyStatus;
        Accumulate(p, faceStatus);
        p.compute.SubmitArrays([stencil](R::ExecutionContext context, auto sensors, auto faceStatus, auto branches, auto base, auto status)
                               {
                                   if (context.device == R::Device::Host())
                                       stencil->VisitTyped([&](const auto &view)
                                                           { CPU::GatherLVRBranches(view, sensors, branches, base); });
#ifdef DNDS_USE_CUDA
                                   else
                                       stencil->VisitKernelDescriptor([&](const auto &descriptor)
                                                                      { CUDA::GatherLVRBranches(context, descriptor, AoS(sensors), faceStatus,
                                                                                                AoS(branches), base, status); });
#endif
                               },
                               R::ReadAs<R::UniformTableRows>(sensors), R::ReadAs<R::FixedRows<1>>(faceStatus), R::WriteAs<R::UniformTableRows>(branches.Owned()), R::WriteAs<R::FixedRows<2>>(base), R::WriteAs<R::FixedRows<1>>(ownedStatus));
        Accumulate(p, ownedStatus);
    }

    void FiniteVolume::LimitedVRWorkspace::Seed(const Pass &p, CFV::ReconstructionRegion region)
    {
        p.data.limitedVRGeometry->gates.BuildExtremumSeeds(p.compute, scalars, branches, p.previous, seeds, p.seedSettings, region);
    }

    void FiniteVolume::LimitedVRWorkspace::Merge(const Pass &p)
    {
        const auto &metrics = p.metrics;
        const auto temporal = p.Temporal();
        auto &previous = p.previous;
        const auto merge = [&](int column)
        {
            p.compute.SubmitArrays([column, metrics](R::ExecutionContext context, auto base, auto gates)
                                   { metrics->VisitCells([&](const auto &cells)
                                                         {
                                                             if (context.device == R::Device::Host())
                                                                 CPU::MergeLVRBase(cells, base, gates, column);
#ifdef DNDS_USE_CUDA
                                                             else
                                                                 CUDA::MergeLVRBase(context, cells, base, AoS(gates), column);
#endif
                                                         }); }, R::ReadAs<R::FixedRows<2>>(base), R::ReadWriteAs<R::UniformTableRows>(seeds.Owned()));
        };
        if (!p.pressureLayers)
            merge(0);
        if (!p.contactLayers)
            merge(1);
        if (!p.Layers())
            p.compute.SubmitArrays([temporal, metrics](R::ExecutionContext context, auto gates, auto history, auto penalty)
                                   { metrics->VisitCells([&](const auto &cells)
                                                         {
                                                             if (context.device == R::Device::Host())
                                                                 CPU::PublishLVRPenalty(cells, gates, history, penalty, temporal);
#ifdef DNDS_USE_CUDA
                                                             else
                                                                 CUDA::PublishLVRPenalty(context, cells, AoS(gates), AoS(history), penalty, temporal);
#endif
                                                         }); }, R::ReadAs<R::UniformTableRows>(seeds.Owned()), R::ReadWriteAs<R::UniformTableRows>(previous), R::WriteAs<R::FixedRows<1>>(alpha));
    }

    void FiniteVolume::LimitedVRWorkspace::Propagate(const Pass &p, int layer, CFV::ReconstructionRegion region)
    {
        const auto &geometry = *p.data.limitedVRGeometry;
        const auto &settings = p.seedSettings;
        auto &previous = p.previous;
        const auto &gates = layer % 2 ? temporary : seeds;
        auto &scratch = layer % 2 ? seeds : temporary;
        const bool correction = layer < p.CorrectionLayers();
        const bool excludeBoundary = correction;
        const bool saturated = !correction && settings.saturatedOnly;
        const std::array<bool, 4> active{!correction || layer < p.pressureLayers, layer < p.contactLayers, false, layer < p.weakLayers};
        const unsigned mergeMask = unsigned(layer + 1 == p.pressureLayers) | (unsigned(layer + 1 == p.contactLayers) << 1);
        OptionalRef<const R::Array<real>> mergeBase;
        if (mergeMask)
            mergeBase.Emplace(base);
        const bool publish = layer + 1 == p.Layers();
        const auto temporal = p.Temporal();
        const std::array<real, 4> caps{settings.alphaMax, settings.contactAlphaMax, 1, settings.weakAlphaMax};
        if (publish)
            geometry.gates.PublishNeighborMaximum(p.compute, gates, active,
                                                  excludeBoundary, saturated, caps, region, mergeBase, mergeMask,
                                                  previous, alpha, temporal);
        else
            geometry.gates.NeighborMaximum(p.compute, gates, scratch, active,
                                           excludeBoundary, saturated, caps, region, mergeBase, mergeMask);
    }

    NumericalStatus FiniteVolume::LimitedVRWorkspace::Status(const Pass &p) const
    {
        if (p.data.metrics.Device() != R::Device::Host())
        {
            const auto status = device->resultStatus.To(R::Device::Host());
            return status.Read().View()(0, 0);
        }
        return {};
    }

}
