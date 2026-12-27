#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"
#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Discretization/ImmersedColumns.hpp"
#include "Cauchy/Discretization/LimitedVRInternal.hpp"
#include "Cauchy/Discretization/PerfectGasKernelPoint.hpp"
#include "Cauchy/Config/CUDAKernelDefaults.hpp"
#include "Cauchy/Implicit/JacobianGeometry.hpp"
#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"

namespace DNDS::Cauchy
{
    /// The host already admitted the table and matched its peers. A
    /// placement changes only numerical storage. Reuse the prepared route.
    void FiniteVolume::Data::PlaceWallColumns(Runtime::ExecutionContext context)
    {
        if (!wallTables)
            return;
        const auto &from = *wallTables;
        auto placed = std::make_shared<WallModel::WallTables>();
        placed->local = from.local.To(context.device, context);
        placed->exchanged = from.exchanged.To(context.device, context);
        placed->points = from.points.To(context.device, context);
        placed->localReference = from.localReference.To(context.device, context);
        placed->exchangedReference = from.exchangedReference.To(context.device, context);
        placed->tasks = from.tasks.To(context.device, context);
        placed->cells = from.cells.To(context.device, context);
        placed->sparse = from.sparse;
        placed->route = from.route;
        wallTables = std::move(placed);
    }

    FiniteVolume FiniteVolume::Placed(Runtime::Device device, Runtime::ExecutionContext context, std::shared_ptr<RankExecution> rank) const
    {
        namespace R = Runtime;
        DNDS_check_throw_info(_data && context.device == device,
                              "spatial placement needs a live plan and matching context");
        Metrics().Validate();
        if (device == Device())
            return *this;
        DNDS_check_throw_info(Device() == R::Device::Host() && device.space == R::MemorySpace::CUDA,
                              "spatial placement starts from CPU setup and supports CUDA only");
        // Keep the source generation pinned while publishing all its caches.
        // A sequence of individual generation checks would leave gaps between
        // independent placements in which a mesh edit could otherwise enter.
        const auto geometry = Metrics().AcquireRead();
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(false, "CUDA spatial placement is unavailable in this build");
#endif
        DNDS_check_throw_info(!_data->equation.HasRANS() || _data->equation.RANS().KernelParameters().Supported(),
                              "the RANS closure has no CUDA point kernel");
        // Copy the semantic facade, then replace numerical owners. No second
        // backend-specific public plan/workspace class is introduced. This
        // source plan stays usable. Runtime topology/control metadata remain
        // host-owned; replaced numerical payloads do not retain CPU duplicates.
        auto placed = std::make_shared<Data>(*_data);
        ResolveAutomaticCUDAKernels(placed->settings, GetCUDAKernelDeviceProfile(device), !_data->equation.HasRANS());
        placed->PlaceWallColumns(context);
        placed->metrics = _data->metrics.Placed(device, context);
        if (_data->shiftedWallSites)
            placed->shiftedWallSites.emplace(_data->shiftedWallSites->To(device, context));
        if (_data->shiftedWallCenters)
            placed->shiftedWallCenters.emplace(_data->shiftedWallCenters->To(device, context));
        if (_data->immersedColumns)
            placed->immersedColumns = std::make_shared<ImmersedColumnPlan>(_data->immersedColumns->Placed(context));
        if (_data->immersedObservations)
            placed->immersedObservations = std::make_shared<const ImmersedObservations>(_data->immersedObservations->Placed(context));
        placed->preparedRANSWallTargets = _data->preparedRANSWallTargets.To(device, context);
        if (!_data->wallFunctionConstraintMasks.empty())
            placed->wallFunctionConstraintMasks = _data->wallFunctionConstraintMasks.CopyTo(device, context);
        if (auto &pending = placed->preparedProviders)
        {
            DNDS_check_throw_info(pending->device == device, "NCCL placement differs from prepared device");
            placed->haloProvider = std::move(pending->halo);
            if (pending->reductions)
            {
                placed->reductions = std::move(*pending->reductions);
                placed->reductions.AttachRank(device, std::move(rank));
            }
            pending.reset();
        }
        else
        {
            // Only standalone host plans defer their choice of CUDA device.
            if (placed->settings.execution.nonlinearReduction == "nccl")
                placed->reductions = NumericalReductions(placed->metrics.Communication(), device, std::move(rank));
            if (placed->settings.execution.communication == "nccl")
                placed->haloProvider = R::NCCLTransferProvider::Create(placed->metrics.Communication(), device);
        }
        placed->gradient = _data->gradient.Placed(placed->metrics, context);
        if (_data->reconstruction)
        {
            CFV::ReconstructionResidencyOptions options;
            const auto &solver = placed->settings.numerics.reconstructionSolver;
            if (solver.UsesAMG())
            {
                solver.Validate();
                // AMG owns the projected matrix. The ordinary publication
                // omits U sweep tables and shares the bounded Cartesian bank
                // needed by arithmetic defect evaluation and other consumers.
                options.sweeps = false;
            }
            options.retainHostPayloads = false;
            // Centered boundary consumers evaluate independently of the face
            // quadrature cache and therefore retain central moments/scale.
            options.arbitraryPointSampling = _data->hasInterfaces || bool(_data->geometry.Activity()) || bool(_data->shiftedWallSites) ||
                                             _data->settings.numerics.reconstructionBoundaryFromPolynomial;
            options.basis = true;
            options.basisDerivativeOrder = 1;
            placed->reconstructionKernel = placed->settings.execution.ReconstructionKernel();
            if (placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP32 ||
                placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP32Pipelined ||
                placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::TF32Pipelined ||
                placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP32FullAccumulation ||
                placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP32FloatFloatAccumulation ||
                placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::TF32TensorCore)
                options.matrixPrecision = CFV::ReconstructionMatrixPrecision::FP32;
            DNDS_check_throw_info(_data->settings.numerics.limiter != "LVR" ||
                                      (IsV2Sweep(placed->reconstructionKernel) || placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64 ||
                                       placed->reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64Pipelined),
                                  "LVR requires general fp64 or production fp64Pipelined reconstruction");
            placed->reconstruction = _data->reconstruction->Place(device, context, options, &placed->metrics);
            if (solver.UsesAMG())
            {
                Algebra::AmgXSettings settings;
                settings.cycles = solver.amgxCycles;
                placed->reconstructionAMG = CFV::ReconstructionAMGPlan::Prepare(
                    *_data->reconstruction, context,
                    solver.amgxStorage == "native" ? CFV::ReconstructionAMGStorage::NativeStorage
                                                   : CFV::ReconstructionAMGStorage::PublicUpload,
                    settings, &placed->metrics, &*placed->reconstruction);
            }
            DNDS_check_throw_info(solver.UsesAMG() || placed->reconstruction->SupportsKernel(placed->reconstructionKernel),
                                  "requested CFV reconstruction kernel is unsupported on this device/build (legacy selectors require DNDS_CFV_CUDA_ENABLE_V1_KERNELS)");
        }
        placed->stencil = _data->stencil.Placed(placed->metrics, context);
        // Build symbolic incidence from the very same numerical rows that
        // supplied the offsets. An inactive foreground row is empty even
        // when its material cell has faces. Never reconstruct this map by
        // downloading device offsets and joining them to material topology.
        if (!_data->equation.IsACM())
        {
            const auto host = _data->stencil.Read();
            host.VisitTyped([&](const auto &view)
                            { placed->placedJacobian = std::make_shared<JacobianGeometryStorage>(
                                  placed->stencil.Read({device, nullptr}), _data->jacobianColumns, view.topology, view.jacobianOffsets,
                                  !placed->hasRotatedFrames, context); });
        }
        const auto moveField = [&](const auto &source, const char *name)
        {
            auto target = source.To(device, context);
            target.SetName(std::string("Cauchy/") + name, DNDS_ALLOCATION_SITE());
            return target;
        };
        placed->boundaryLayout = std::make_shared<Detail::BoundaryPointLayout>(*_data->boundaryLayout);
        placed->boundaryLayout->deviceFaces.emplace(moveField(_data->boundaryLayout->faces, "boundary/faces"));
        placed->boundaryLayout->PlaceInterfaceRows(context);
        if (_data->equation.IsACM())
        {
            placed->deviceACMBoundaryConditions = R::MetadataBuffer<ACM::BoundaryParameters>::Generate(
                                                      _data->boundaryConditions.size(), [&](index i)
                                                      {
                    const auto &bc = _data->boundaryConditions[i];
                    return ACM::BoundaryParameters{bc.kind, bc.acmState, bc.velocity, bc.wallMovesWithMesh, bc.wallFunction}; })
                                                      .CopyTo(device, context);
            placed->deviceACMBoundaryConditions.SetDiagnosticName("Cauchy/ACM/boundaryConditions", DNDS_ALLOCATION_SITE());
            ACM::SpatialParameters parameters{_data->equation.ACMParameters(), {}};
            parameters.flow.roe = _data->flux.Kind() == Riemann::Solver::Roe;
            if (_data->equation.HasRANS())
                parameters.rans = _data->equation.RANS().KernelParameters();
            placed->deviceACMPhysics = R::MetadataBuffer<ACM::SpatialParameters>({parameters}).CopyTo(device, context);
            placed->deviceACMPhysics.SetDiagnosticName("Cauchy/ACM/pointPhysics", DNDS_ALLOCATION_SITE());
        }
        else
        {
            const auto physics = PerfectGasSpatialParameters::FromEquation(_data->equation, Metrics().Dimension());
            physics.Validate(5 + physics.rans.ComponentNumber());
            std::vector<PerfectGasBoundaryParameters> conditions;
            conditions.reserve(_data->boundaryConditions.size());
            for (const auto &condition : _data->boundaryConditions)
            {
                if (condition.kind == BoundaryKind::Interior || condition.kind == BoundaryKind::Interface)
                {
                    // These entries have no prescribed thermodynamic state. The
                    // face kernel takes its neighboring mean or interface packet.
                    PerfectGasBoundaryParameters parameters;
                    parameters.kind = condition.kind;
                    conditions.push_back(parameters);
                }
                else
                    conditions.push_back(condition.PerfectGasKernelParameters());
            }
            placed->deviceBoundaryConditions = R::MetadataBuffer<PerfectGasBoundaryParameters>(conditions).CopyTo(device, context);
            placed->deviceBoundaryConditions.SetDiagnosticName("Cauchy/boundaryConditions", DNDS_ALLOCATION_SITE());
            placed->devicePhysics = R::MetadataBuffer<PerfectGasSpatialParameters>({physics}).CopyTo(device, context);
            placed->devicePhysics.SetDiagnosticName("Cauchy/pointPhysics", DNDS_ALLOCATION_SITE());
            const auto &numerics = _data->settings.numerics;
            const ThermalPolicy thermal(_data->equation, numerics.densityFloor, numerics.temperatureFloor,
                                        numerics.sensibleEnergyFloor, numerics.pressureFloor);
            CUDA::BoundaryKernelParameters boundaryPolicy;
            boundaryPolicy.gas = _data->equation.Gas();
            boundaryPolicy.rans = physics.rans.kind;
            boundaryPolicy.thermal = thermal.View();
            boundaryPolicy.allowPointFallback = numerics.positivity || numerics.faceFallback;
#ifdef DNDS_USE_CUDA
            boundaryPolicy.Validate(5 + physics.rans.ComponentNumber());
#endif
            placed->deviceBoundaryPolicy = R::MetadataBuffer<CUDA::BoundaryKernelParameters>({boundaryPolicy}).CopyTo(device, context);
            placed->deviceBoundaryPolicy.SetDiagnosticName("Cauchy/boundaryPolicy", DNDS_ALLOCATION_SITE());
        }
        placed->deviceBoundaryKinds = R::MetadataBuffer<BoundaryKind>::Generate(_data->boundaryConditions.size(),
                                                                                [&](index i)
                                                                                { return _data->boundaryConditions[i].kind; })
                                          .CopyTo(device, context);
        placed->deviceBoundaryKinds.SetDiagnosticName("Cauchy/boundaryKinds", DNDS_ALLOCATION_SITE());
        placed->deviceEmpty = R::Array<real>(R::RowLayout::Dense(0, 0), device);
        if (_data->quadrature.volumeSampling)
            placed->quadrature.volumeSampling = _data->quadrature.volumeSampling->Placed(placed->metrics, *placed->reconstruction, context);
        if (_data->limitedVRGeometry)
        {
            auto limited = std::make_shared<LimitedVRGeometry>(*_data->limitedVRGeometry);
            limited->gates = _data->limitedVRGeometry->gates.Placed(placed->metrics, context);
            placed->limitedVRGeometry = std::move(limited);
        }
        placed->settings.execution.device = "cuda";
        placed->settings.execution.deviceOrdinal = device.ordinal;
        return FiniteVolume(std::move(placed));
    }
}
