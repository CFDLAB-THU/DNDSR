#pragma once
#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"
#include "Cauchy/Discretization/CPU/ModalPositivityKernels.hpp"
#include "Cauchy/Discretization/CUDA/ModalPositivityKernels.hpp"
#include "CFV/Math/TaylorBasis.hpp"
#include "DNDS/Core/OMP.hpp"
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct FiniteVolume::PositivityWorkspace::State
    {
        std::shared_ptr<const Data> owner;
        EquationDofs prototype;
        ThermalPolicy thermal;
        ModalPositivityPolicy policy;
        FiniteVolumeStencilStorage::ReadAccess stencil;
        std::optional<CFV::ReconstructionBasisRead> basisRead;
        std::optional<CFV::CellPolynomialSamplingRead> volumeRead;
        std::variant<ModalPositivityGeometryT<FiniteVolumeStencilView>,
                     ModalPositivityGeometryT<CartesianFiniteVolumeStencilView<2>>,
                     ModalPositivityGeometryT<CartesianFiniteVolumeStencilView<3>>>
            geometry;
        using DescriptorStorage = std::variant<R::MetadataBuffer<ModalPositivityGeometryT<FiniteVolumeStencilView>>,
                                               R::MetadataBuffer<ModalPositivityGeometryT<CartesianFiniteVolumeStencilView<2>>>,
                                               R::MetadataBuffer<ModalPositivityGeometryT<CartesianFiniteVolumeStencilView<3>>>>;
        std::optional<DescriptorStorage> deviceGeometry;
        template <class F>
        decltype(auto) VisitDeviceGeometry(F &&fn) const
        {
            DNDS_check_throw_info(deviceGeometry, "modal PP device descriptor is missing");
            return std::visit([&](const auto &buffer) -> decltype(auto)
                              {
                const auto values = buffer.View(buffer.GetDevice());
                using Geometry = std::remove_cv_t<std::remove_reference_t<decltype(values[0])>>;
                const auto &host = std::get<Geometry>(geometry);
                const Geom::GeometryRows<Geometry, 1> view{
                    values.data(), nullptr, index(values.size()), 1, 1, nullptr, R::RowLayoutKind::Table, buffer.GetDevice()};
                return fn(ModalPositivityGeometryReference<Geometry>{view, host.ModeCount(), host.VolumeParentCount(), host.maximumCellPoints}); }, *deviceGeometry);
        }
        // The CPU summary is published by a queued host callback. Its small
        // reservation protects LocalStatistics without per-cell decision arrays.
        R::Array<index> hostCompletion;
        std::vector<CPU::ModalPositivityWorkerScratch> cpuWorkers;
        CUDA::ModalPositivityLaunch launch;
        struct DeviceStorage
        {
            R::Array<NumericalStatus> partialStatus, status;
            R::Array<index> partialCount, count;
            R::Array<real> partialMinimum, minimum;
            R::Array<index> total;
            R::Array<real> lowest;
            std::shared_ptr<const R::GlobalReductionBinding> countSum, minimumValue;
            std::optional<R::ExecutionStream> producer;
        };
        std::optional<DeviceStorage> device;
        bool pending = false;
        index limited = 0;
        real minimum = 1;

        static index EnvironmentInteger(const char *name, index fallback)
        {
            const char *text = std::getenv(name);
            if (!text)
                return fallback;
            index value = 0;
            const char *last = text + std::strlen(text);
            const auto parsed = std::from_chars(text, last, value);
            DNDS_check_throw_info(parsed.ec == std::errc{} && parsed.ptr == last && value >= 0,
                                  std::string("invalid modal PP launch control: ") + name);
            return value;
        }
        State(std::shared_ptr<const Data> data, const EquationDofs &input,
              std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, bool bindGlobalStatistics)
            : owner(std::move(data)), prototype(input.NumericAlias()),
              thermal(owner->equation, owner->settings.numerics.densityFloor, owner->settings.numerics.temperatureFloor,
                      owner->settings.numerics.sensibleEnergyFloor, owner->settings.numerics.pressureFloor,
                      workers ? workers->Acquire() : Physics::Chemistry::ChemicalWorkerPool::Lease{}),
              stencil(owner->stencil.Read({owner->metrics.Device(), nullptr}))
        {
            DNDS_check_throw_info(owner->quadrature.positivity && owner->reconstruction,
                                  "modal PP requires prepared cell-local geometry and a variational plan");
            DNDS_check_throw_info(owner->quadrature.volumeSampling, "modal PP volume sampling is missing");
            basisRead.emplace(owner->reconstruction->AcquireBasisRead({owner->metrics.Device(), nullptr}));
            volumeRead.emplace(owner->quadrature.volumeSampling->AcquireRead({owner->metrics.Device(), nullptr}));
            const auto &numerics = owner->settings.numerics;
            policy.bounds = thermal.View();
            policy.components = int(input.ComponentNumber());
            policy.modes = owner->reconstruction->NRecDOF();
            policy.maxOrder = numerics.cfv.maxOrder;
            policy.betaPower = numerics.positivityBetaPower;
            policy.betaCutoff = numerics.positivityBetaCutoff;
            policy.meanBase = numerics.positivityCompressToMean;
            policy.clippedPolicy = numerics.positivityClippedReferencePolicy == "backtracking"
                                       ? ReconstructionClippedReferencePolicy::Backtracking
                                       : ReconstructionClippedReferencePolicy::FallbackToBase;
            for (int order = 1; order <= policy.maxOrder; ++order)
                policy.modeEnd[order] = CFV::Math::PolynomialSize(owner->metrics.Dimension(), order) - 1;
            if (numerics.positivityReconstruction == "Segment")
            {
                DNDS_check_throw_info(!owner->equation.HasMixture() && !owner->equation.HasRANS() && input.ComponentNumber() == 5,
                                      "Segment reconstruction PP is a flow5 compatibility policy");
                policy.segment = true;
                policy.segmentBounds = owner->FixedFlowThermalBounds();
            }
            if (owner->equation.HasRANS())
            {
                policy.rans = ResolveRANSReconstructionPolicy(owner->equation);
                index first = 0;
                for (const auto &block : owner->equation.Schema().blocks)
                {
                    if (block.name == "rans")
                        policy.ransFirst = first;
                    first += index(block.components.size());
                }
                DNDS_assert(policy.ransFirst >= 0);
            }
            stencil.VisitKernelDescriptor([&](const auto &descriptor)
                                          {
                using Stencil = std::remove_cv_t<std::remove_reference_t<decltype(descriptor(0, 0))>>;
                ModalPositivityGeometryT<Stencil> prepared;
                prepared.stencil = descriptor;
                prepared.basis = ReadStencilPointBasis<Stencil>(*basisRead);
                bool matched = false;
                volumeRead->VisitTyped([&](const auto &volume)
                {
                    if constexpr (std::is_same_v<std::decay_t<decltype(volume)>, typename StencilBasisTraits<Stencil>::VolumeSampling>)
                    {
                        prepared.volume = volume;
                        matched = true;
                    }
                });
                DNDS_check_throw_info(matched, "modal PP volume sampling does not match its numerical stencil");
                prepared.maximumCellPoints = owner->quadrature.positivity->maximumCellPoints;
                prepared.ValidateDevice(owner->metrics.Device());
                geometry = prepared; });
            const auto deviceLocation = owner->metrics.Device();
            if (deviceLocation == R::Device::Host())
            {
                hostCompletion = R::Array<index>(R::RowLayout::Dense(1, 1), deviceLocation);
                hostCompletion.SetName("Cauchy/modalPP/hostCompletion", DNDS_ALLOCATION_SITE());
                const index threads = std::min<index>(OMP::DistributedThreads(), std::max<index>(1, owner->metrics.NumCell()));
                for (index iWorker = 0; iWorker < threads; ++iWorker)
                    cpuWorkers.emplace_back(policy.components, policy.modes, owner->quadrature.positivity->maximumCellPoints, policy.meanBase);
            }
            else
            {
#ifdef DNDS_USE_CUDA
                DNDS_check_throw_info(input.PhysicalFieldNumber() == 1 && !owner->equation.HasMixture() &&
                                          input.ComponentNumber() >= 5 && input.ComponentNumber() <= 7,
                                      "CUDA modal PP requires combined perfect-gas flow5/SA/2EQ fields");
                if (const char *mapping = std::getenv("DNDS_CAUCHY_CUDA_MODAL_PP_MAPPING"))
                {
                    const std::string value(mapping);
                    DNDS_check_throw_info(value == "warpPerCell" || value == "blockPerCell", "unknown modal PP CUDA mapping");
                    launch.mapping = value == "blockPerCell" ? CUDA::ModalPositivityMapping::BlockPerCell : CUDA::ModalPositivityMapping::WarpPerCell;
                }
                const index threads = EnvironmentInteger("DNDS_CAUCHY_CUDA_MODAL_PP_THREADS", owner->settings.execution.kernels.polynomialPPThreads ? owner->settings.execution.kernels.polynomialPPThreads : 128);
                DNDS_check_throw_info(threads <= INT_MAX, "modal PP block size overflows int");
                launch.threads = int(threads);
                launch.blocks = EnvironmentInteger("DNDS_CAUCHY_CUDA_MODAL_PP_BLOCKS", 0);
                std::visit([&](const auto &view)
                           {
                    using Geometry = std::decay_t<decltype(view)>;
                    auto buffer = R::MetadataBuffer<Geometry>({view}).CopyTo(deviceLocation, {deviceLocation, nullptr});
                    buffer.SetDiagnosticName("Cauchy/modalPP/geometryDescriptor", DNDS_ALLOCATION_SITE());
                    deviceGeometry.emplace(std::move(buffer)); }, geometry);
                VisitDeviceGeometry([&](const auto &view)
                                    { CUDA::PrepareModalPositivityLaunch<std::decay_t<decltype(view)>>(deviceLocation, policy, view.maximumCellPoints, launch); });
                const index partials = CUDA::ModalPositivitySummaryRows(owner->metrics.NumCell(), launch);
                device.emplace(DeviceStorage{
                    R::Array<NumericalStatus>(R::RowLayout::Dense(partials, 1), deviceLocation),
                    R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), deviceLocation),
                    R::Array<index>(R::RowLayout::Dense(partials, 1), deviceLocation),
                    R::Array<index>(R::RowLayout::Dense(1, 1), deviceLocation),
                    R::Array<real>(R::RowLayout::Dense(partials, 1), deviceLocation),
                    R::Array<real>(R::RowLayout::Dense(1, 1), deviceLocation)});
                device->partialStatus.SetName("Cauchy/modalPP/statusPartials", DNDS_ALLOCATION_SITE());
                // A detached endpoint fit only validates its local status.
                // It never publishes new solver statistics.
                if (bindGlobalStatistics)
                {
                    const auto scalar = R::RowLayout::Dense(1, 1);
                    device->total = R::Array<index>(scalar, deviceLocation);
                    device->lowest = R::Array<real>(scalar, deviceLocation);
                    device->countSum = owner->reductions.Bind(device->count, device->total, R::Reduction::Sum);
                    device->minimumValue = owner->reductions.Bind(device->minimum, device->lowest, R::Reduction::Min);
                }
                device->status.SetName("Cauchy/modalPP/statusResult", DNDS_ALLOCATION_SITE());
                device->partialCount.SetName("Cauchy/modalPP/countPartials", DNDS_ALLOCATION_SITE());
                device->count.SetName("Cauchy/modalPP/count", DNDS_ALLOCATION_SITE());
                device->partialMinimum.SetName("Cauchy/modalPP/minimumPartials", DNDS_ALLOCATION_SITE());
                device->minimum.SetName("Cauchy/modalPP/minimum", DNDS_ALLOCATION_SITE());
#else
                DNDS_check_throw_info(false, "CUDA modal PP is unavailable in this build");
#endif
            }
            std::visit([&](const auto &view)
                       { view.ValidateDevice(deviceLocation); }, geometry);
        }
    };
}
