#include "Cauchy/Implicit/IterationChecks.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/ViscousReconstruction.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Config/CUDARHSKernelSelector.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Algebra/ArrayInputCache.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Discretization/CUDA/WallModelKernels.hpp"
#    include "Cauchy/Discretization/CUDA/InactiveResiduals.hpp"
#endif

namespace DNDS::Cauchy
{
#ifdef DNDS_USE_CUDA
    /// Long-lived immutable descriptors and scratch for one FV workspace.
    /// The mesh-generation scopes deliberately prevent geometry edits while
    /// this workspace is usable. A new geometry requires rebuilding the plan.
    struct FiniteVolume::Workspace::DeviceFluxData
    {
        std::shared_ptr<const Data> owner;
        CFV::FiniteVolumeRead metric;
        FiniteVolumeStencilStorage::ReadAccess stencil;
        std::optional<R::ReadAccess> conditions;
        std::optional<CFV::ReconstructionBasisRead> basis;
        std::optional<WallDistanceRead> walls;
        std::optional<CUDA::RHSGeometryPublication> geometry;
        R::MetadataBuffer<CUDA::RHSKernelParameters> parameters;
        std::optional<R::ReadAccess> parameterRead;
        R::Array<NumericalStatus> faceStatus, cellStatus, partial, result;
        // Allocated only on the first standalone replay, then reused under the workspace session.
        std::array<std::optional<R::Array<NumericalStatus>>, 2> preparedStatusHost;
        R::Array<index> fallbackCounts;
        R::Array<LocalIndex> emptySelection;
        int submittedRegions = 0;
        bool pending = false;
        std::array<std::optional<Algebra::ArrayInputCache>, 6> inputCaches;
        CUDA::RHSKernelControls controls;
        std::array<std::optional<CUDA::RHSFacePackages>, 3> packages;
        std::shared_ptr<const WallModel::WallTables> wallExchange;
        R::Array<real> wallSend, wallReceive;
        WallModel::MixedControls mixedWallControls;

        void PrepareWallModel(const WallModelSettings &settings, R::ExecutionContext context)
        {
            mixedWallControls = {settings.referenceLength, settings.heatFluxFloor, settings.eta.value_or(-1), settings.lambda.value_or(-1)};
            const bool equilibrium = mixedWallControls.PureEquilibrium();
            DNDS_check_throw_info(controls.components == 5 && controls.dimension == 3 &&
                                      (controls.linear || (!controls.direct && (equilibrium || owner->limitedVRGeometry))) &&
                                      !controls.firstOrder &&
                                      controls.viscous && !controls.mechanical && !controls.primitiveGradient &&
                                      controls.fluxPolicy.isothermalWallInviscidMirror && !controls.fluxPolicy.noRsOnWall &&
                                      !owner->settings.execution.overlap && !owner->motion.At(0).moving,
                                  "wallModel requires stationary 3-D CUDA Navier–Stokes with mirrored isothermal walls and overlap disabled; mixed variational reconstruction requires LVR");
            const auto mpi = owner->geometry.UnstructuredOwner()->getMPI();
            wallExchange = owner->wallTables;
            const auto &data = *wallExchange;
            DNDS_check_throw_info(data.route && data.route->Valid(), "CUDA wall columns require a prepared station route");
            const auto width = equilibrium ? WallModel::EquilibriumSegmentWidth : WallModel::MixedSegmentWidth;
            wallSend = R::Array<real>(R::RowLayout::Dense(data.route->SourceRows(), width), context.device);
            wallReceive = R::Array<real>(R::RowLayout::Dense(data.route->DestinationRows(), width), context.device);
            wallSend.SetName("Cauchy/WallModel/donorSend", DNDS_ALLOCATION_SITE());
            wallReceive.SetName("Cauchy/WallModel/donorReceive", DNDS_ALLOCATION_SITE());
            if (mpi.rank == 0)
                std::cout << "Wall model: " << (data.sparse ? "sparse" : "dense") << ", "
                          << (equilibrium ? "Fu equilibrium" : "mixed") << ", eta=" << mixedWallControls.etaOverride
                          << ", lambda=" << mixedWallControls.lambdaOverride << ", wire width=" << width << std::endl;
        }

        DeviceFluxData(std::shared_ptr<const Data> data, ThermalView thermal, bool meanOnly, bool primitiveGradient, bool produceLow)
            : owner(std::move(data)), metric(owner->metrics.AcquireRead({owner->metrics.Device(), nullptr})),
              stencil(owner->stencil.Read({owner->metrics.Device(), nullptr}))
        {
            const auto device = owner->metrics.Device();
            const R::ExecutionContext context{device, nullptr};
            const auto &n = owner->settings.numerics;
            controls.fluxPolicy = owner->fluxPolicy;
            controls.solver = owner->flux.Kind();
            controls.mechanical = owner->equation.IsACM();
            controls.components = int(owner->equation.Schema().LogicalComponents().size());
            controls.dimension = owner->metrics.Dimension();
            const auto precision = [](const std::string &name)
            {
                return name == "fp32" ? DNDS::Math::ComputePrecision::FP32 : name == "f32f32" ? DNDS::Math::ComputePrecision::FloatFloat
                                                                                              : DNDS::Math::ComputePrecision::FP64;
            };
            const auto &kernelSettings = owner->settings.execution.kernels;
            controls.polynomialPrecision = precision(kernelSettings.polynomialArithmetic);
            controls.dissipationPrecision = precision(kernelSettings.dissipationArithmetic);
            controls.fluxPrecision = precision(kernelSettings.fluxArithmetic);
            controls.modes = owner->reconstruction ? owner->reconstruction->NRecDOF() : 0;
            controls.direct = n.reconstruction != "variational";
            controls.linear = n.reconstruction == "gradient";
            controls.firstOrder = meanOnly || n.firstOrderConvection;
            controls.ransMeanFaceValues = n.ransMeanFaceValues;
            controls.viscous = !meanOnly && owner->equation.Viscous();
            controls.primitiveGradient = primitiveGradient;
            controls.positivity = !controls.mechanical && n.positivity;
            controls.faceFallback = !controls.mechanical && n.faceFallback;
            controls.useStencil = !controls.mechanical && n.riemann.useStencil;
            controls.produceLow = produceLow;
            controls.distinctViscous = controls.viscous && !primitiveGradient && !controls.firstOrder &&
                                       (!controls.direct || controls.linear) && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings);
            std::optional<RHSKernelProfile> profile;
            const bool extrapolation = !owner->boundaryZones.empty() &&
                                       std::all_of(owner->boundaryZones.begin(), owner->boundaryZones.end(), [&](int zone)
                                                   { return owner->boundary.At(zone).kind == BoundaryKind::Extrapolate; });
            if (!controls.mechanical && !controls.direct && !controls.firstOrder && controls.viscous && !controls.primitiveGradient &&
                !controls.distinctViscous && !controls.produceLow && (owner->metrics.IsCartesian() || !n.cfv.cacheDiffBase) &&
                !controls.positivity && !controls.faceFallback && !controls.fluxPolicy.settings.rotation.Enabled() &&
                (!controls.useStencil || !controls.fluxPolicy.transverseSignal) &&
                !controls.fluxPolicy.NeedsPressureBounds(controls.useStencil) &&
                controls.fluxPolicy.dissipationCoefficient == 1 && !controls.fluxPolicy.UsesDESDissipation() &&
                controls.solver == Riemann::Solver::Roe_M1 && !owner->hasInterfaces && !owner->hasRotatedFrames &&
                !owner->motion.At(0).moving && !owner->settings.execution.overlap &&
                !owner->equation.HasMixture() && MPIInfo(owner->metrics.Communicator()).size == 1 && owner->rhsUniformFacePoints > 0 &&
                ((owner->rhsPeriodic && owner->boundaryZones.empty()) || extrapolation))
                profile.emplace(RHSKernelProfile{owner->settings.equation.rans.model,
                                                 extrapolation ? "extrapolation" : "periodic", controls.components, controls.modes,
                                                 controls.dimension, n.RHSIntegrationOrder(), owner->rhsUniformFacePoints});
            const auto launch = ResolveRHSKernelLaunch(kernelSettings, controls.direct || controls.firstOrder,
                                                       profile && kernelSettings.rhsMapping == "auto" ? RHSKernelDeviceName(device.ordinal) : std::string{}, profile);
            controls.mapping = launch.mapping == "ctaSegments" ? CUDA::RHSFaceMapping::CTASegments : CUDA::RHSFaceMapping::Thread;
            controls.reduction = launch.reduction == "segmented"     ? CUDA::RHSFaceReduction::Segmented
                                 : launch.reduction == "boundedTree" ? CUDA::RHSFaceReduction::BoundedTree
                                 : launch.reduction == "warpTree"    ? CUDA::RHSFaceReduction::WarpTree
                                                                     : CUDA::RHSFaceReduction::Serial;
            controls.gridBlocks = launch.gridBlocks;
            controls.blockSize = launch.blockSize;
            controls.doubleBuffer = launch.doubleBuffer;
            controls.hoistFaceRows = launch.hoistFaceRows;
            controls.Validate();
            stencil.VisitTyped([&](const auto &incidence)
                               {
            using Stencil = std::decay_t<decltype(incidence)>;
            const auto &metrics = incidence.metric;
            CUDA::RHSGeometryT<Stencil> view;
            view.stencil = incidence;
            if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            {
                view.faceOffsets = metrics.faceOffsets;
                view.cellCent = metrics.cellCent;
                view.cellBary = metrics.cellBary;
                view.quadrature = metrics.quadrature;
            }
            if (controls.mechanical)
            {
                view.acm = R::MetadataArrayView(owner->deviceACMPhysics, device);
                view.acmBC = R::MetadataArrayView(owner->deviceACMBoundaryConditions, device);
            }
            else
            {
                conditions.emplace(owner->deviceBoundaryConditions.Read(context));
                view.conditions = {conditions->View<PerfectGasBoundaryParameters>().data, nullptr,
                                   index(owner->deviceBoundaryConditions.size()), 1, 1, nullptr, R::RowLayoutKind::Table, device};
            }
            if (owner->reconstruction)
            {
                basis.emplace(owner->reconstruction->AcquireBasisRead(context));
                view.basis = ReadStencilPointBasis<Stencil>(*basis);
                view.hasBasis = true;
            }
            if (owner->metrics.WallDistance())
            {
                walls.emplace(owner->metrics.WallDistance()->AcquireRead(context));
                const auto wall = walls->View();
                view.wallMean = {wall.cellMean.data, wall.cellMean.offsets, wall.cellMean.rows, wall.cellMean.width,
                                 wall.cellMean.stride, wall.cellMean.sizes, wall.cellMean.kind, wall.cellMean.device};
                view.wallFaces = wall.faces;
                view.hasWall = true;
            }
            geometry.emplace(view, context); });
            if (!meanOnly && owner->wallTables)
                PrepareWallModel(n.wallModel, context);
            if (!controls.mechanical)
            {
                CUDA::RHSKernelParameters physics;
                physics.physics = PerfectGasSpatialParameters::FromEquation(owner->equation, owner->metrics.Dimension());
                physics.thermal = thermal;
                physics.Validate(int(thermal.components));
                parameters = R::MetadataBuffer<CUDA::RHSKernelParameters>({physics}).CopyTo(device, context);
                parameters.SetDiagnosticName("Cauchy/rhsPolicy", DNDS_ALLOCATION_SITE());
                parameterRead.emplace(parameters.Read(context));
            }
            const index cells = owner->metrics.NumCell(), faces = owner->stencil.stencilFaces.RowCount();
            const auto &kernels = owner->settings.execution.kernels;
            const index ghosts = owner->metrics.NumCellProc() - cells;
            const index components = controls.components;
            const index recWidth = components * (owner->reconstruction ? owner->reconstruction->NRecDOF() : owner->metrics.Dimension());
            const index viscousWidth = owner->settings.numerics.viscousGradient == "primitive" ? 5 * owner->metrics.Dimension() : recWidth;
            const auto &numerics = owner->settings.numerics;
            const bool reconstructed = numerics.reconstruction != "constant" && !numerics.firstOrderConvection;
            const bool separateViscous = owner->equation.Viscous() &&
                                         (numerics.viscousGradient == "primitive" || (reconstructed && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings)));
            for (int i = 0; i < 6; ++i)
                if ((i < 2 || (i < 4 ? reconstructed : separateViscous)) &&
                    (i < 2 ? kernels.stateInputLayout : kernels.reconstructionInputLayout) == "aosoa32")
                    inputCaches[i].emplace(R::RowLayout::Dense(i % 2 ? ghosts : cells, i < 2 ? components : i < 4 ? recWidth
                                                                                                                  : viscousWidth),
                                           device, "Cauchy/RHS/tiledInput/" + std::to_string(i));
            faceStatus = R::Array<NumericalStatus>(R::RowLayout::Dense(faces, 1), device);
            cellStatus = R::Array<NumericalStatus>(R::RowLayout::Dense(cells, 1), device);
            partial = R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(cells + 1), 1), device);
            result = R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), device);
            // ACM has no thermodynamic face fallback. Its former face-sized
            // all-zero array had no consumer; the shared kernel API accepts
            // an empty count output for this profile.
            fallbackCounts = R::Array<index>(R::RowLayout::Dense(controls.mechanical ? 0 : faces, 1), device);
            emptySelection = R::Array<LocalIndex>(R::RowLayout::Dense(0, 1), device);
            faceStatus.SetName("Cauchy/fluxFaceStatus", DNDS_ALLOCATION_SITE());
            cellStatus.SetName("Cauchy/fluxCellStatus", DNDS_ALLOCATION_SITE());
            partial.SetName("Cauchy/fluxStatusPartials", DNDS_ALLOCATION_SITE());
            result.SetName("Cauchy/fluxStatusResult", DNDS_ALLOCATION_SITE());
            fallbackCounts.SetName("Cauchy/fluxFaceFallbackCounts", DNDS_ALLOCATION_SITE());
            if (controls.mapping == CUDA::RHSFaceMapping::WarpSegments || controls.mapping == CUDA::RHSFaceMapping::CTASegments)
            {
                const bool reportSetup = std::getenv("DNDS_CAUCHY_PROFILE_RHS_PACKAGES") != nullptr;
                const auto started = reportSetup ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                // Setup-only rule packaging. Prefixes are authoritative even
                // when a direct midpoint consumer has a different face rule
                // from the parent metric/source integration degree. Download
                // only these compact index arrays, never geometry or states.
                std::vector<index> counts(static_cast<size_t>(faces));
                if (owner->metrics.IsCartesian())
                {
                    geometry->VisitHostDescriptor([&](const auto &view)
                                                  {
                        if constexpr (!std::is_same_v<std::decay_t<decltype(view)>, CUDA::RHSGeometry>)
                            std::fill(counts.begin(), counts.end(), view.stencil.metric.Geometry().faceRule.RowCount()); });
                }
                else
                {
                    const auto hostFaces = owner->stencil.stencilFaces.To(R::Device::Host(), context);
                    const auto hostOffsets = owner->metrics.FaceOffsets().To(R::Device::Host(), context);
                    const auto read = hostFaces.Read();
                    const auto offsetsRead = hostOffsets.Read();
                    const auto ids = read.View<R::FixedRows<1>>();
                    const auto offsets = offsetsRead.View<R::FixedRows<1>>();
                    for (index iFace = 0; iFace < faces; ++iFace)
                        counts[size_t(iFace)] = offsets(ids(iFace, 0) + 1, 0) - offsets(ids(iFace, 0), 0);
                }
                const SpanView<const index> ruleCounts{counts.data(), index(counts.size())};
                packages[0].emplace(CUDA::RHSFacePackages::Prepare(emptySelection, ruleCounts, controls, context, R::RowSelectionShape::AllRows(faces)));
                packages[1].emplace(CUDA::RHSFacePackages::Prepare(owner->stencil.rhsCoreFaces, ruleCounts, controls, context, owner->stencil.rhsRegions.coreFaces));
                packages[2].emplace(CUDA::RHSFacePackages::Prepare(owner->stencil.rhsDependentFaces, ruleCounts, controls, context, owner->stencil.rhsRegions.dependentFaces));
                if (reportSetup && MPIInfo(owner->metrics.Communicator()).rank == 0)
                {
                    const real seconds = std::chrono::duration<real>(std::chrono::steady_clock::now() - started).count();
                    std::fprintf(stdout, "CAUCHY_RHS_PACKAGE_SETUP faces=%lld seconds=%.9f\n",
                                 static_cast<long long>(faces), seconds);
                }
            }
        }
        auto Parameters() const
        {
            if (!parameterRead)
                return R::ArrayView<const CUDA::RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>{};
            return R::ArrayView<const CUDA::RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>{
                parameterRead->View<CUDA::RHSKernelParameters>().data, nullptr, 1, 1, 1, nullptr, R::RowLayoutKind::Table, owner->metrics.Device()};
        }
        const R::Array<real> &Input(int slot, const R::Array<real> &source, R::EagerEngine &engine, const R::ExecutionStream &stream)
        {
            if (!inputCaches[slot] || !source.RowCount())
                return source;
            inputCaches[slot]->Refresh(engine, stream, source);
            return inputCaches[slot]->Values();
        }
    };
#endif

    FiniteVolume::Workspace::WallBuffers FiniteVolume::Workspace::PrepareWallBuffers()
    {
        DNDS_check_throw_info(owner->wallTables && !meanOnly && !wallBinding,
                              "fitted wall column workspace is missing or already bound");
#ifdef DNDS_USE_CUDA
        if (deviceFlux)
        {
            DNDS_check_throw_info(deviceFlux->wallExchange == owner->wallTables, "missing CUDA wall column buffers");
            return {deviceFlux->wallSend, deviceFlux->wallReceive};
        }
#endif
        return PrepareHostWallColumns();
    }

    void FiniteVolume::Workspace::SubmitWallDonors(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                   const EquationDofs &state)
    {
        if (hostWallColumns)
            return SubmitHostWallDonors(engine, stream, state);
#ifdef DNDS_USE_CUDA
        if (deviceFlux && deviceFlux->wallExchange)
        {
            const auto pin = deviceFlux;
            const auto &data = *pin->wallExchange;
            // Preserve the selected tiled inputs. The subsequent face pass
            // reuses the same cache epoch. An LVR target is already physical.
            const auto &meanInput = pin->Input(0, state.CoupledField().Owned(), engine, stream);
            const bool pure = pin->mixedWallControls.PureEquilibrium();
            const auto &gradient = WallGradient(pure, meanInput);
            const auto &wallGradient = !pure && pin->controls.direct
                                           ? pin->Input(FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings) ? 4 : 2,
                                                        gradient, engine, stream)
                                           : gradient;
            if (data.tasks.RowCount())
                R::SubmitArrays(engine, stream, [pin](R::ExecutionContext context, auto tasks, auto positions, auto means, auto gradient, auto output)
                                { CUDA::EvaluateWallDonors(context, pin->mixedWallControls, tasks, positions, pin->Parameters(), means, gradient, output); }, R::ReadAs<R::FixedRows<1>>(data.tasks), R::ReadAs<R::FixedRows<1>>(data.cells), R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(wallGradient), R::WriteAs<R::UniformTableRows>(pin->wallSend));
        }
#endif
    }

    void FiniteVolume::Workspace::BuildDeviceFlux()
    {
        if (owner->metrics.Device() == R::Device::Host())
            return;
#ifdef DNDS_USE_CUDA
        deviceFlux = std::make_shared<DeviceFluxData>(owner, thermal.View(), meanOnly, bool(primitiveGradient), bool(lowOrderResidual));
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
    void FiniteVolume::Workspace::ResetDeviceFluxStatus(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && !deviceFlux->pending, "device flux status is unavailable or pending");
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto cells, auto result)
                        { CUDA::ClearNumericalStatus(context, cells); CUDA::ClearNumericalStatus(context, result); }, R::WriteAs<R::FixedRows<1>>(deviceFlux->cellStatus), R::WriteAs<R::FixedRows<1>>(deviceFlux->result));
        deviceFlux->pending = true;
        deviceFlux->submittedRegions = 0;
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
    void FiniteVolume::Workspace::CaptureDeviceRHSStatus(IterationChecks &checks, bool source)
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && preparationStatus && preparationStatus->pending,
                              "RHS status capture requires an open device evaluation");
        checks.Capture(source ? IterationPhase::Source : IterationPhase::Flux, source ? preparationStatus->result : deviceFlux->result);
#endif
    }
    void FiniteVolume::Workspace::StagePreparedStatus(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
#ifdef DNDS_USE_CUDA
        if (!deviceFlux)
            return;
        DNDS_check_throw_info(preparationStatus && preparationStatus->pending && deviceFlux->pending && deviceFlux->submittedRegions == 3,
                              "prepared residual needs complete flux and source status");
        const std::array<R::Array<NumericalStatus>, 2> deviceResults{deviceFlux->result, preparationStatus->result};
        for (size_t i = 0; i < deviceResults.size(); ++i)
        {
            const auto &source = deviceResults[i];
            auto &host = deviceFlux->preparedStatusHost[i];
            if (!host)
            {
                host = R::Array<NumericalStatus>::FromStorage(source.Layout(), R::Buffer::AllocatePinnedHost(source.Storage().Bytes()));
                host->SetName(i == 0 ? "Cauchy/residual/fluxStatusHost" : "Cauchy/residual/sourceStatusHost", DNDS_ALLOCATION_SITE());
            }
            auto destination = host->Storage();
            R::CopyAsync(engine, stream, source.Storage(), destination);
        }
#endif
    }
    void FiniteVolume::Workspace::RetirePreparedStatus(bool check)
    {
#ifdef DNDS_USE_CUDA
        if (!deviceFlux)
            return;
        deviceFlux->pending = false;
        preparationStatus->pending = false;
        if (check)
        {
            RequireNumericalSuccess(deviceFlux->preparedStatusHost[0]->Read().View()(0, 0), "queued spatial flux");
            RequireNumericalSuccess(deviceFlux->preparedStatusHost[1]->Read().View()(0, 0), "queued volume source");
        }
#endif
    }

    void FiniteVolume::Workspace::CheckDeviceFluxStatus()
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && deviceFlux->submittedRegions == 3 && deviceFlux->result.Storage().IsIdle(),
                              "device flux status requires a completed full evaluation");
        const auto result = deviceFlux->result.To(R::Device::Host());
        deviceFlux->pending = false;
        RequireNumericalSuccess(result.Read().View()(0, 0), "queued spatial flux");
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }

    void FiniteVolume::Workspace::SubmitDeviceRHS(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                  const EquationDofs &state, EquationDofs &output, CFV::ReconstructionRegion region, real time,
                                                  OptionalRef<const AuxiliaryValues> auxiliary, OptionalRef<const R::Array<real>> incoming, OptionalRef<const R::Array<real>> shield)
    {
        const TimelineScope timeline("Cauchy/FV/RHS/Submit");
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(deviceFlux && deviceFlux->pending && engine.Owns(stream) && stream.Context().device == owner->metrics.Device(),
                              "device flux needs an initialized status segment and matching stream");
        state.RequireSchema(owner->equation.Schema());
        state.RequireCompatible(output);
        EquationDofOperations::RequireDistinct(state, output);
        DNDS_check_throw_info(state.Space().Same(owner->metrics.Space()) && state.Device() == owner->metrics.Device(), "device flux row space differs");
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All || region == CFV::ReconstructionRegion::Core || region == CFV::ReconstructionRegion::HaloDependent,
                              "invalid device flux region");
        const int mask = region == CFV::ReconstructionRegion::All ? 3 : region == CFV::ReconstructionRegion::Core ? 1
                                                                                                                  : 2;
        DNDS_check_throw_info(!(deviceFlux->submittedRegions & mask), "device flux region already submitted");
        const bool ghosts = region != CFV::ReconstructionRegion::Core;
        const auto &n = owner->settings.numerics;
        const auto &empty = owner->deviceEmpty;
        const auto &mean = state.CoupledField();
        OptionalRef<const CFV::FVField> rec, viscous;
        auto controls = deviceFlux->controls;
        controls.time = time;
        controls.frame = owner->motion.At(time).KernelParameters();
        controls.captureBoundaryFlux = captureBoundaryFlux;
        const auto &viscosity = (n.ransCellCenterViscosity || controls.fluxPolicy.UsesDESDissipation()) && auxiliary && auxiliary->cellTurbulentViscosity ? *auxiliary->cellTurbulentViscosity : empty;
        if (!controls.firstOrder && (!controls.direct || controls.linear))
        {
            if (controls.direct)
            {
                DNDS_check_throw_info(directGradients.size() == 1, "device direct gradient is missing");
                rec.Emplace(directGradients.front());
            }
            else
                rec.Emplace(FluxCoefficients().CoupledField());
        }
        if (primitiveGradient)
            viscous.Emplace(*primitiveGradient);
        else if (controls.viscous && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings) && rec)
        {
            if (controls.direct)
            {
                DNDS_check_throw_info(directViscousGradients.size() == 1, "device unlimited viscous gradient is missing");
                viscous.Emplace(directViscousGradients.front());
            }
            else
                viscous.Emplace(Coefficients().CoupledField());
            controls.distinctViscous = true;
        }
        const auto &recOwned = rec ? rec->Owned() : empty, &recGhost = rec && ghosts ? rec->Ghost() : empty;
        const auto &visOwned = viscous ? viscous->Owned() : empty, &visGhost = viscous && ghosts ? viscous->Ghost() : empty;
        const auto &prepared = auxiliary && auxiliary->meanThermodynamics ? *auxiliary->meanThermodynamics : empty;
        const auto &wave = auxiliary && auxiliary->cellWaveJump ? auxiliary->cellWaveJump->Owned() : empty;
        const auto &waveGhost = auxiliary && auxiliary->cellWaveJump && ghosts ? auxiliary->cellWaveJump->Ghost() : empty;
        const auto &pressure = auxiliary && auxiliary->cellPressureMinimum ? auxiliary->cellPressureMinimum->Owned() : empty;
        const auto &pressureGhost = auxiliary && auxiliary->cellPressureMinimum && ghosts ? auxiliary->cellPressureMinimum->Ghost() : empty;
        const bool shifted = bool(owner->shiftedWallSites);
        DNDS_check_throw_info(!shifted || (incoming && !shield), "stationary immersed wall has no current sites");
        const auto &packet = incoming && !shifted ? *incoming : empty;
        const auto &boundaryData = shifted ? *incoming : shield ? *shield
                                                                : empty;
        for (const auto *input : {&mean.Owned(), &mean.Ghost(), &recOwned, &recGhost, &visOwned, &visGhost,
                                  &prepared, &wave, &waveGhost, &pressure, &pressureGhost, &packet, &boundaryData, &viscosity})
        {
            DNDS_check_throw_info(!output.CoupledField().Owned().Storage().Overlaps(input->Storage()),
                                  "device residual aliases a flux input");
            if (lowOrderResidual)
                DNDS_check_throw_info(!lowOrderResidual->CoupledField().Owned().Storage().Overlaps(input->Storage()),
                                      "device low-order residual aliases a flux input");
        }
        const bool hasMean = auxiliary && bool(auxiliary->meanThermodynamics), hasIncoming = bool(incoming) && !shifted;
        const bool hasWave = auxiliary && bool(auxiliary->cellWaveJump), hasPressure = auxiliary && bool(auxiliary->cellPressureMinimum);
        auto &lowFace = lowOrderFaceFlux ? *lowOrderFaceFlux : faceFlux;
        auto &lowOutput = lowOrderResidual ? lowOrderResidual->CoupledField().Owned() : output.CoupledField().Owned();
        const auto shapes = deviceFlux->stencil.VisitTyped([&](const auto &stencil)
                                                           { return std::make_pair(stencil.RHSRows(region, true, owner->metrics.NumCell()).shape,
                                                                                   stencil.RHSRows(region, false, owner->metrics.NumCell()).shape); });
        const auto faceShape = shapes.first, cellShape = shapes.second;
        const auto &faces = faceShape.form == R::RowSelectionForm::IndexList
                                ? (region == CFV::ReconstructionRegion::Core ? owner->stencil.rhsCoreFaces : owner->stencil.rhsDependentFaces)
                                : deviceFlux->emptySelection;
        const auto &cells = cellShape.form == R::RowSelectionForm::IndexList
                                ? (region == CFV::ReconstructionRegion::All ? owner->stencil.allCells : region == CFV::ReconstructionRegion::Core ? owner->stencil.coreCells
                                                                                                                                                  : owner->stencil.dependentCells)
                                : deviceFlux->emptySelection;
        const auto pin = deviceFlux;
        const auto &meanInput = pin->Input(0, mean.Owned(), engine, stream);
        const auto &meanGhostInput = pin->Input(1, ghosts ? mean.Ghost() : empty, engine, stream);
        const auto &recInput = pin->Input(2, recOwned, engine, stream);
        const auto &recGhostInput = pin->Input(3, recGhost, engine, stream);
        const auto &visInput = pin->Input(4, visOwned, engine, stream);
        const auto &visGhostInput = pin->Input(5, visGhost, engine, stream);
        // Inactive low-order outputs alias their primary arrays deliberately;
        // the leaf never accesses them. Tracking merges their access footprints.
        R::SubmitArrays(engine, stream, [pin, faceShape, controls, ghosts, hasMean, hasIncoming, hasWave, hasPressure, useCenterViscosity = n.ransCellCenterViscosity, packageSlot = region == CFV::ReconstructionRegion::All ? 0 : region == CFV::ReconstructionRegion::Core ? 1
                                                                                                                                                                                                                                                                              : 2](R::ExecutionContext context, auto u, auto ug, auto rec, auto recg, auto vis, auto visg, auto prepared, auto packet, auto boundaryData, auto wave, auto waveg, auto pressure, auto pressureg, auto viscosity, auto high, auto low, auto force, auto status, auto counts, auto selected)
                        {
                CUDA::RHSFields fields;
                fields.mean = {u, ug}; fields.reconstruction = {rec, recg}; fields.viscousData = {vis, visg};
                fields.preparedMean = prepared; fields.incoming = packet; fields.boundaryData=boundaryData;
                fields.waveJump = {wave, waveg}; fields.pressureMinimum = {pressure, pressureg};
                fields.centerViscosity = CellCenterViscosityView::From(viscosity, useCenterViscosity);
                fields.hasPreparedMean = hasMean; fields.hasIncoming = hasIncoming; fields.hasWave = hasWave; fields.hasPressure = hasPressure;
                CUDA::EvaluateFluxFaces(context, *pin->geometry, pin->Parameters(), controls, fields, {high, low, force, status, counts}, {faceShape, selected}, ghosts,
                    pin->packages[packageSlot] ? pin->packages[packageSlot]->View() : CUDA::RHSFacePackageView{}); },
                        R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(meanGhostInput), R::ReadAs<R::UniformTableRows>(recInput), R::ReadAs<R::UniformTableRows>(recGhostInput), R::ReadAs<R::UniformTableRows>(visInput), R::ReadAs<R::UniformTableRows>(visGhostInput), R::ReadAs<R::TableRows>(prepared), R::ReadAs<R::TableRows>(packet), R::ReadAs<R::TableRows>(boundaryData), R::ReadAs<R::UniformTableRows>(wave), R::ReadAs<R::UniformTableRows>(waveGhost), R::ReadAs<R::UniformTableRows>(pressure), R::ReadAs<R::UniformTableRows>(pressureGhost), R::ReadAs<R::TableRows>(viscosity), R::WriteAs<R::TableRows>(faceFlux), R::WriteAs<R::TableRows>(lowFace), R::WriteAs<R::FixedRows<3>>(boundaryMomentumFlux), R::WriteAs<R::FixedRows<1>>(pin->faceStatus), R::WriteAs<R::FixedRows<1>>(pin->fallbackCounts), R::ReadAs<R::FixedRows<1>>(faces));
        if (pin->wallExchange)
        {
            DNDS_check_throw_info(region == CFV::ReconstructionRegion::All && !controls.frame.moving,
                                  "wallModel requires a stationary full-region RHS");
            const auto &data = *pin->wallExchange;
            const auto &wallGradient = pin->mixedWallControls.PureEquilibrium() ? meanInput
                                       : controls.direct                        ? (controls.distinctViscous ? visInput : recInput)
                                                                                : WallGradient(false, meanInput);
            R::SubmitArrays(engine, stream, [pin, low = controls.produceLow](R::ExecutionContext context, auto local, auto exchanged, auto points, auto localRef, auto exchangedRef, auto means, auto gradient, auto received, auto high, auto lowFlux, auto force, auto status)
                            {
                                const WallModel::WallRows rows{local, exchanged, points, localRef, exchangedRef};
                                CUDA::ApplyWallModel(context, *pin->geometry, pin->mixedWallControls, pin->Parameters(), rows, means, gradient,
                                                     received, {high, lowFlux, force, status, {}}, low); }, R::ReadAs<R::FixedRows<1>>(data.local), R::ReadAs<R::FixedRows<1>>(data.exchanged), R::ReadAs<R::FixedRows<1>>(data.points), R::ReadAs<R::FixedRows<1>>(data.localReference), R::ReadAs<R::FixedRows<1>>(data.exchangedReference), R::ReadAs<R::UniformTableRows>(meanInput), R::ReadAs<R::UniformTableRows>(wallGradient), R::ReadAs<R::UniformTableRows>(pin->wallReceive), R::ReadWriteAs<R::TableRows>(faceFlux), R::ReadWriteAs<R::TableRows>(lowFace), R::ReadWriteAs<R::FixedRows<3>>(boundaryMomentumFlux), R::ReadWriteAs<R::FixedRows<1>>(pin->faceStatus));
        }
        if (region != CFV::ReconstructionRegion::HaloDependent && owner->stencil.inactiveCells.RowCount())
            R::SubmitArrays(engine, stream, [low = controls.produceLow](auto where, auto holes, auto out, auto lowOut)
                            { CUDA::ClearHoleResiduals(where, holes, out, lowOut, low); }, R::ReadAs<R::FixedRows<1>>(owner->stencil.inactiveCells), R::WriteAs<R::TableRows>(output.CoupledField().Owned()), R::WriteAs<R::TableRows>(lowOutput));
        R::SubmitArrays(engine, stream, [pin, cellShape, low = controls.produceLow](R::ExecutionContext context, auto highFaces, auto lowFaces, auto faceStatus, auto high, auto lowValues, auto status, auto cells)
                        { CUDA::GatherFluxCells(context, *pin->geometry, highFaces, lowFaces, faceStatus, high, lowValues, status, {cellShape, cells}, low); }, R::ReadAs<R::TableRows>(faceFlux), R::ReadAs<R::TableRows>(lowFace), R::ReadAs<R::FixedRows<1>>(pin->faceStatus), R::WriteAs<R::TableRows>(output.CoupledField().Owned()), R::WriteAs<R::TableRows>(lowOutput), R::WriteAs<R::FixedRows<1>>(pin->cellStatus), R::ReadAs<R::FixedRows<1>>(cells));
        R::SubmitArrays(engine, stream, [pin](R::ExecutionContext context, auto status, auto partial, auto result)
                        { CUDA::ReduceNumericalStatus(context, status, result.ConstView(), partial, result); }, R::ReadAs<R::FixedRows<1>>(pin->cellStatus), R::WriteAs<R::FixedRows<1>>(pin->partial), R::ReadWriteAs<R::FixedRows<1>>(pin->result));
        pin->submittedRegions |= mask;
#else
        DNDS_check_throw_info(false, "CUDA flux execution is not built");
#endif
    }
}
