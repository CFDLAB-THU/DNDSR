#include "Cauchy/Discretization/BoundaryFluxInput.hpp"
#include "Cauchy/Discretization/FiniteVolumeAuxiliaryInternal.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeAuxiliaryKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    FiniteVolume::AuxiliaryPreparation::AuxiliaryPreparation(std::shared_ptr<QueuedState> state) : _queued(std::move(state)) {}

#ifdef DNDS_USE_CUDA
    namespace
    {
        /// An issued write epoch identifies queued input content without
        /// requiring completion. Access ordering/readiness remain the engine's
        /// contract; this stamp only detects later mutation/rebinding at Finish.
        struct QueuedArrayStamp
        {
            R::ArrayStorage::Shared storage;
            uint64_t shape, epoch;
            template <class T>
            explicit QueuedArrayStamp(const R::Array<T> &array)
                : storage(array.SharedStorage()), shape(array.ShapeVersion()), epoch(array.MutationEpoch()) {}
            void Check() const
            {
                DNDS_check_throw_info(storage->IsValid() && storage->ShapeVersion() == shape &&
                                          storage->Values().MutationEpoch() == epoch,
                                      "queued auxiliary operand changed after submission");
            }
        };
    }
    struct AuxiliaryValues::QueuedStorage
    {
        R::SessionAccess session;
        R::Array<real> empty;
        R::Array<NumericalStatus> meanStatus, faceStatus, partial, result;
        QueuedStorage(R::Device device, index means, index faces)
            : empty(R::RowLayout::Dense(0, 0), device),
              meanStatus(R::RowLayout::Dense(means, 1), device), faceStatus(R::RowLayout::Dense(faces, 1), device),
              partial(R::RowLayout::Dense(CUDA::StateReductionScratchRows(means + faces), 1), device),
              result(R::RowLayout::Dense(1, 1), device)
        {
            meanStatus.SetName("Cauchy/auxMeanStatus", DNDS_ALLOCATION_SITE());
            faceStatus.SetName("Cauchy/auxFaceStatus", DNDS_ALLOCATION_SITE());
            partial.SetName("Cauchy/auxStatusPartials", DNDS_ALLOCATION_SITE());
            result.SetName("Cauchy/auxStatusResult", DNDS_ALLOCATION_SITE());
        }
    };
    struct FiniteVolume::AuxiliaryPreparation::QueuedState : std::enable_shared_from_this<QueuedState>
    {
        FiniteVolume owner;
        std::shared_ptr<const Data> data;
        EquationDofs source;
        AuxiliaryValues buffers;
        std::shared_ptr<AuxiliaryValues::QueuedStorage> scratch;
        R::SessionAccess::Lease session;
        FiniteVolumeStencilStorage::ReadAccess stencil;
        CellSourceRateView sourceRate;
        bool hasWall = false;
        std::optional<CFV::WallDistanceRead> walls;
        std::optional<MeanGradients> gradients;
        std::optional<BoundaryInputs> boundary;
        RigidFrameParameters frame;
        real time;
        int phase = 0;
        bool boundaryPending = false, independentDone = false, needFaces = false;
        std::vector<QueuedArrayStamp> inputs, outputs;

        QueuedState(const FiniteVolume &plan, const EquationDofs &state, AuxiliaryValues output, real atTime, AuxiliaryInputs input)
            : owner(plan), data(plan._data), source(state.NumericAlias()), buffers(std::move(output)), scratch(buffers._queuedStorage),
              session(scratch->session.Acquire()), stencil(data->stencil.Read({data->metrics.Device(), nullptr})),
              frame(data->motion.At(atTime).KernelParameters()), time(atTime), boundaryPending(input.deferBoundary)
        {
            if (buffers.cellSpectralSum && data->settings.bodyForcing.enabled)
            {
                sourceRate = {stencil.SolidRecords(), data->settings.bodyForcing.KernelParameters().rate};
                sourceRate.ValidateDevice(data->metrics.Device(), data->metrics.NumCellProc());
            }
            if (input.meanGradients)
            {
                gradients = *input.meanGradients;
                DNDS_check_throw_info(gradients->_data && gradients->fields.size() == 1,
                                      "CUDA auxiliary gradient publication must contain one combined field");
                gradients->_data->CheckQueued(source, gradients->fields, data, time, false);
                data->metrics.ValidateField(gradients->fields.front(), source.ComponentNumber() * data->metrics.Dimension());
            }
            if (input.boundary)
                boundary = *input.boundary;
            if ((data->fluxPolicy.UsesDESDissipation() && buffers.cellTurbulentViscosity) ||
                (data->equation.HasRANS() && data->equation.RANS().ComponentNumber() == 2))
            {
                DNDS_check_throw_info(gradients && data->metrics.WallDistance(), "RANS auxiliary transport or DES shielding requires current gradients and wall distance");
                hasWall = true;
                walls.emplace(data->metrics.WallDistance()->AcquireRead({data->metrics.Device(), nullptr}));
            }
            needFaces = bool(buffers.faceSpectralRadius || buffers.faceWaveJump || buffers.facePressureMinimum ||
                             buffers.cellSpectralSum || buffers.cellWaveJump || buffers.cellPressureMinimum);
        }
        R::Array<real> &Output(index i)
        {
            switch (i)
            {
            case 0:
                if (buffers.meanThermodynamics)
                    return *buffers.meanThermodynamics;
                break;
            case 1:
                if (buffers.faceSpectralRadius)
                    return *buffers.faceSpectralRadius;
                break;
            case 2:
                if (buffers.faceWaveJump)
                    return *buffers.faceWaveJump;
                break;
            case 3:
                if (buffers.facePressureMinimum)
                    return *buffers.facePressureMinimum;
                break;
            case 4:
                if (buffers.cellSpectralSum)
                    return buffers.cellSpectralSum->Owned();
                break;
            case 5:
                if (buffers.cellWaveJump)
                    return buffers.cellWaveJump->Owned();
                break;
            case 6:
                if (buffers.cellPressureMinimum)
                    return buffers.cellPressureMinimum->Owned();
                break;
            case 7:
                if (buffers.cellTurbulentViscosity)
                    return *buffers.cellTurbulentViscosity;
                break;
            case 8:
                if (buffers._faceScratch)
                    return *buffers._faceScratch;
                break;
            }
            return scratch->empty;
        }
        auto StateInput(CUDA::AuxiliaryInput owned, CUDA::AuxiliaryInput ghost,
                        CUDA::AuxiliaryInput gradOwned, CUDA::AuxiliaryInput gradGhost, CUDA::AuxiliaryInput wall,
                        CUDA::AuxiliaryInput cellLength = {}) const
        {
            CUDA::AuxiliaryStateInput result;
            if (data->equation.IsACM())
                result.acm = R::MetadataArrayView(data->deviceACMPhysics, owner.Device());
            else
                result.parameters = R::MetadataArrayView(data->devicePhysics, owner.Device());
            result.mean = {owned, ghost};
            result.gradient = {gradOwned, gradGhost};
            result.components = int(source.ComponentNumber());
            result.dimension = data->metrics.Dimension();
            result.hasGradient = bool(gradients);
            result.hasWall = hasWall && (data->fluxPolicy.UsesDESDissipation() || (data->equation.HasRANS() && data->equation.RANS().ComponentNumber() == 2));
            result.cellLength = cellLength;
            if (result.hasWall)
                result.wallMean = {wall.data, wall.offsets, wall.rows, wall.width, wall.stride, wall.sizes, wall.kind, wall.device};
            stencil.VisitTyped([&](const auto &view)
                               {
                if constexpr (!std::is_same_v<std::decay_t<decltype(view)>, FiniteVolumeStencilView>)
                {
                    result.activity = view.metric.Geometry().activeFaces.active;
                    result.hasActivity = true;
                    result.cartesianLengthKeys = view.metric.Geometry().mesh.cellKeys;
                    result.cartesianLengthSide = view.metric.worldExtentFactor * view.metric.Geometry().mesh.root.side;
                    result.cartesianLevelColumn = data->metrics.Dimension();
                }
                else if (view.metric.active)
                {
                    result.activity={view.metric.active,nullptr,view.metric.NumCellProc(),1,1,nullptr,R::RowLayoutKind::Table,owner.Device()};
                    result.hasActivity=true;
                } });
            return result;
        }
        void PinInput(bool ghost)
        {
            const auto &field = source.CoupledField();
            inputs.emplace_back(ghost ? field.Ghost() : field.Owned());
            if (gradients)
                inputs.emplace_back(ghost ? gradients->fields.front().Ghost() : gradients->fields.front().Owned());
        }
        void Submit(R::EagerEngine &engine, const R::ExecutionStream &stream,
                    bool ghost, bool means, AuxiliaryRegion region, const R::Array<LocalIndex> &faces, const R::Array<LocalIndex> &cells)
        {
            DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == owner.Device(), "auxiliary stream belongs to another backend/runtime");
            const auto &field = source.CoupledField();
            const auto &uGhost = ghost ? field.Ghost() : scratch->empty;
            const auto &gOwned = gradients ? gradients->fields.front().Owned() : scratch->empty;
            const auto &gGhost = gradients && ghost ? gradients->fields.front().Ghost() : scratch->empty;
            const auto selection = data->stencil.auxiliaryRegions[size_t(region)];
            const auto pin = shared_from_this();
            const index first = ghost ? data->metrics.NumCell() : 0;
            const index end = ghost ? data->metrics.NumCellProc() : data->metrics.NumCell();
            if (means && (buffers.meanThermodynamics || buffers.cellTurbulentViscosity))
                R::SubmitArrays(engine, stream, [pin, first, end](R::ExecutionContext context, auto u, auto ug, auto g, auto gg, auto out, auto viscosity, auto status, auto wall, auto length)
                                { CUDA::PrepareAuxiliaryMeans(context, pin->StateInput(u, ug, g, gg, wall, length), out, viscosity, status, first, end); }, R::ReadAs<R::TableRows>(field.Owned()), R::ReadAs<R::TableRows>(uGhost), R::ReadAs<R::TableRows>(gOwned), R::ReadAs<R::TableRows>(gGhost), R::WriteAs<R::TableRows>(Output(0)), R::WriteAs<R::TableRows>(Output(7)), R::WriteAs<R::FixedRows<1>>(scratch->meanStatus), R::ReadAs<R::TableRows>(hasWall ? data->metrics.WallDistance()->CellMeans() : scratch->empty), R::ReadAs<R::TableRows>(data->fluxPolicy.UsesDESDissipation() && !data->metrics.IsCartesian() ? data->metrics.CellMaxLenScale() : scratch->empty));
            if (!needFaces)
                return;
            const auto &incoming = boundary ? FiniteVolumeDetail::BoundaryFluxInput(data->stencil, *boundary)
                                            : scratch->empty;
            if (boundary)
                inputs.emplace_back(incoming);
            R::SubmitArrays(engine, stream, [pin, selection](R::ExecutionContext context, auto u, auto ug, auto g, auto gg, auto prepared, auto incoming, auto spectral, auto wave, auto pressure, auto scratchValues, auto status, auto selected, auto wall, auto wallFaces)
                            { pin->stencil.VisitKernelDescriptor([&](auto descriptor)
                                                                 {
                    using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                    CUDA::AuxiliaryFaceRequestT<Stencil> request;
                    request.state = pin->StateInput(u, ug, g, gg, wall);
                    request.stencil = descriptor;
                    request.faceNumber = pin->data->stencil.stencilFaces.RowCount();
                    request.allCells = pin->data->metrics.NumCellProc();
                    request.conditions = R::MetadataArrayView(pin->data->deviceBoundaryKinds, context.device);
                    if (request.state.hasWall)
                    {
                        request.wallFaces = pin->walls->View().faces;
                        request.wallFaces.data = wallFaces.data;
                    }
                    request.preparedMeans = prepared;
                    request.incoming = incoming;
                    request.spectral = spectral; request.wave = wave; request.pressure = pressure; request.scratch = scratchValues;
                    request.status = status; request.frame = pin->frame;
                    request.needSpectral = bool(pin->buffers.faceSpectralRadius || pin->buffers.cellSpectralSum);
                    request.needWave = bool(pin->buffers.faceWaveJump || pin->buffers.cellWaveJump);
                    request.needPressure = bool(pin->buffers.facePressureMinimum || pin->buffers.cellPressureMinimum);
                    CUDA::PrepareAuxiliaryFaces(context, request, {selection.faces, selected}); }); }, R::ReadAs<R::TableRows>(field.Owned()), R::ReadAs<R::TableRows>(uGhost), R::ReadAs<R::TableRows>(gOwned), R::ReadAs<R::TableRows>(gGhost), R::ReadAs<R::TableRows>(Output(0)), R::ReadAs<R::TableRows>(incoming), R::WriteAs<R::TableRows>(Output(1)), R::WriteAs<R::TableRows>(Output(2)), R::WriteAs<R::TableRows>(Output(3)), R::WriteAs<R::TableRows>(Output(8)), R::WriteAs<R::FixedRows<1>>(scratch->faceStatus), R::ReadAs<R::FixedRows<1>>(faces), R::ReadAs<R::TableRows>(hasWall ? data->metrics.WallDistance()->CellMeans() : scratch->empty), R::Read(hasWall ? data->metrics.WallDistance()->FaceValues() : scratch->empty));
            if (!buffers.cellSpectralSum && !buffers.cellWaveJump && !buffers.cellPressureMinimum)
                return;
            R::SubmitArrays(engine, stream, [pin, selection](R::ExecutionContext context, auto spectral, auto wave, auto pressure, auto scratchValues, auto sum, auto jump, auto minimum, auto selected)
                            { pin->stencil.VisitKernelDescriptor([&](auto descriptor)
                                                                 {
                    using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                    CUDA::AuxiliaryCellRequestT<Stencil> request;
                    request.stencil = descriptor;
                    request.ownedCells = pin->data->metrics.NumCell();
                    request.faceNumber = pin->data->stencil.stencilFaces.RowCount();
                    request.spectral = spectral; request.wave = wave; request.pressure = pressure; request.scratch = scratchValues;
                    request.spectralSum = sum; request.waveMaximum = jump; request.pressureMinimum = minimum;
                    const auto &w = pin->frame.angularVelocity;
                    request.angularSpeed = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                    request.sourceRate = pin->sourceRate;
                    CUDA::ReduceAuxiliaryCells(context, request, {selection.cells, selected}); }); }, R::ReadAs<R::TableRows>(Output(1)), R::ReadAs<R::TableRows>(Output(2)), R::ReadAs<R::TableRows>(Output(3)), R::ReadAs<R::TableRows>(Output(8)), R::WriteAs<R::TableRows>(Output(4)), R::WriteAs<R::TableRows>(Output(5)), R::WriteAs<R::TableRows>(Output(6)), R::ReadAs<R::FixedRows<1>>(cells));
        }
        void ReduceStatus(R::EagerEngine &engine, const R::ExecutionStream &stream)
        {
            const auto pin = shared_from_this();
            R::SubmitArrays(engine, stream, [pin](R::ExecutionContext context, auto means, auto faces, auto partial, auto result)
                            { CUDA::ReduceNumericalStatus(context, means, faces, partial, result); }, R::ReadAs<R::FixedRows<1>>(scratch->meanStatus), R::ReadAs<R::FixedRows<1>>(scratch->faceStatus), R::WriteAs<R::FixedRows<1>>(scratch->partial), R::WriteAs<R::FixedRows<1>>(scratch->result));
            for (auto array : AuxiliaryDetail::EquationAuxiliaryArrays(buffers))
                if (array)
                    outputs.emplace_back(*array);
        }
    };

    FiniteVolume::AuxiliaryPreparation FiniteVolume::AuxiliaryPreparation::BuildQueuedState(
        const FiniteVolume &owner, const EquationDofs &state, AuxiliaryValues &output, real time, AuxiliaryInputs inputs)
    {
        DNDS_check_throw_info(owner.Device().space == R::MemorySpace::CUDA, "queued auxiliary backend is unavailable");
        DNDS_check_throw_info(!output.derivedOwned && !output.derivedGhost,
                              "CUDA auxiliary derived-field cache is unavailable; request direct mean thermodynamics");
        const index means = (output.meanThermodynamics || output.cellTurbulentViscosity) ? owner.Metrics().NumCellProc() : 0;
        const bool needFaces = bool(output.faceSpectralRadius || output.faceWaveJump || output.facePressureMinimum ||
                                    output.cellSpectralSum || output.cellWaveJump || output.cellPressureMinimum);
        const index faces = needFaces ? owner._data->stencil.stencilFaces.RowCount() : 0;
        if (!output._queuedStorage)
            output._queuedStorage = std::make_shared<AuxiliaryValues::QueuedStorage>(owner.Device(), means, faces);
        DNDS_check_throw_info(output._queuedStorage->meanStatus.RowCount() == means && output._queuedStorage->faceStatus.RowCount() == faces &&
                                  output._queuedStorage->result.GetDevice() == owner.Device(),
                              "auxiliary queued scratch selection/device changed; rebuild the bundle");
        return AuxiliaryPreparation(std::make_shared<QueuedState>(owner, state, output, time, inputs));
    }
    void FiniteVolume::AuxiliaryPreparation::ApplyIndependentQueued(R::EagerEngine &engine, const R::ExecutionStream &stream)
    {
        auto &s = *_queued;
        DNDS_check_throw_info(s.phase == 0 && s.boundaryPending && !s.independentDone, "auxiliary independent phase is unavailable");
        s.PinInput(false);
        s.Submit(engine, stream, false, true, AuxiliaryRegion::Independent, s.data->stencil.auxiliaryInterfaceIndependentFaces, s.data->stencil.interfaceIndependentCells);
        s.independentDone = true;
    }
    void FiniteVolume::AuxiliaryPreparation::ApplyQueued(R::EagerEngine &engine, const R::ExecutionStream &stream, CFV::ReconstructionRegion region)
    {
        const TimelineScope timeline("Cauchy/FV/Auxiliary/Submit");
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All || region == CFV::ReconstructionRegion::Core ||
                                  region == CFV::ReconstructionRegion::HaloDependent,
                              "invalid auxiliary region");
        auto &s = *_queued;
        if (region != CFV::ReconstructionRegion::HaloDependent)
        {
            DNDS_check_throw_info(s.phase == 0 && !s.boundaryPending, "auxiliary core was already submitted or boundary is pending");
            if (!s.independentDone)
                s.PinInput(false);
            s.Submit(engine, stream, false, !s.independentDone, s.independentDone ? AuxiliaryRegion::InterfaceCore : AuxiliaryRegion::Core,
                     s.independentDone ? s.data->stencil.auxiliaryInterfaceFaces : s.data->stencil.auxiliaryCoreFaces,
                     s.independentDone ? s.data->stencil.interfaceCoreCells : s.data->stencil.coreCells);
            s.phase = 1;
        }
        if (region != CFV::ReconstructionRegion::Core)
        {
            DNDS_check_throw_info(s.phase == 1, "auxiliary dependent phase requires the core submission");
            if (s.gradients)
                s.gradients->_data->CheckQueued(s.source, s.gradients->fields, s.data, s.time, true);
            s.PinInput(true);
            s.Submit(engine, stream, true, true, AuxiliaryRegion::Dependent, s.data->stencil.auxiliaryDependentFaces, s.data->stencil.dependentCells);
            s.ReduceStatus(engine, stream);
            s.phase = 2;
        }
    }
    void FiniteVolume::AuxiliaryPreparation::BindQueuedBoundary(const BoundaryInputs &input)
    {
        auto &s = *_queued;
        DNDS_check_throw_info(s.phase == 0 && s.boundaryPending, "auxiliary boundary is not pending");
        s.owner.ValidateBoundaryInputs(input, s.time);
        DNDS_check_throw_info(input.QuadratureValues().Device() == s.owner.Device(), "auxiliary boundary device differs");
        for (auto array : AuxiliaryDetail::EquationAuxiliaryArrays(s.buffers))
            if (array)
                FiniteVolumeDetail::RequireDistinctBoundaryOutput(*array, input);
        s.boundary = input;
        s.boundaryPending = false;
    }
    void FiniteVolume::AuxiliaryPreparation::FinishQueued(AuxiliaryValues &output)
    {
        const auto s = _queued;
        DNDS_check_throw_info(s && s->phase == 2 && s->scratch->result.Storage().IsIdle(),
                              "queued auxiliary publication requires a completed full preparation");
        const auto original = AuxiliaryDetail::EquationAuxiliaryArrays(s->buffers), current = AuxiliaryDetail::EquationAuxiliaryArrays(output);
        for (index k = 0; k < index(original.size()); ++k)
            DNDS_check_throw_info(bool(original[k]) == bool(current[k]) && (!original[k] || original[k]->SharedStorage() == current[k]->SharedStorage()),
                                  "queued auxiliary output was rebound");
        const std::array<const std::optional<CFV::FVField> *, 3> before{&s->buffers.cellSpectralSum, &s->buffers.cellWaveJump, &s->buffers.cellPressureMinimum};
        const std::array<const std::optional<CFV::FVField> *, 3> after{&output.cellSpectralSum, &output.cellWaveJump, &output.cellPressureMinimum};
        for (index i = 0; i < 3; ++i)
            if (*after[i])
                DNDS_check_throw_info((*after[i])->Space().Same(s->source.Space()) &&
                                          (*after[i])->Ghost().SharedStorage() == (*before[i])->Ghost().SharedStorage(),
                                      "queued auxiliary cell row space or ghost binding changed");
        for (const auto &stamp : s->inputs)
            stamp.Check();
        for (const auto &stamp : s->outputs)
            stamp.Check();
        // This is the explicit reporting/publication boundary after the
        // caller's drain. Only one mandatory status record crosses to the CPU.
        const auto status = s->scratch->result.To(R::Device::Host());
        RequireNumericalSuccess(status.Read().View<R::FixedRows<1>>()(0, 0), "queued auxiliary preparation");
        auto origin = std::make_shared<AuxiliaryValues::EquationOrigin>(s->data, s->source, output, s->time, s->boundary);
        // Internal FV scratch may be reused after completion. External
        // publications retain their explicit input-generation check.
        if (s->gradients && s->gradients->_data->stateBinding)
            for (const auto &field : s->gradients->fields)
                for (const auto *array : {&field.Owned(), &field.Ghost()})
                {
                    origin->gradientInputs.push_back(*array);
                    origin->gradientVersions.push_back({array->Version(), array->ShapeVersion()});
                }
        output._equationOrigin = std::move(origin);
        _queued.reset();
    }
#else
    FiniteVolume::AuxiliaryPreparation FiniteVolume::AuxiliaryPreparation::BuildQueuedState(
        const FiniteVolume &, const EquationDofs &, AuxiliaryValues &, real, AuxiliaryInputs)
    {
        DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
        return AuxiliaryPreparation(std::shared_ptr<QueuedState>{});
    }
    void FiniteVolume::AuxiliaryPreparation::ApplyQueued(R::EagerEngine &, const R::ExecutionStream &, CFV::ReconstructionRegion)
    {
        DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
    }
    void FiniteVolume::AuxiliaryPreparation::ApplyIndependentQueued(R::EagerEngine &, const R::ExecutionStream &)
    {
        DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
    }
    void FiniteVolume::AuxiliaryPreparation::BindQueuedBoundary(const BoundaryInputs &)
    {
        DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
    }
    void FiniteVolume::AuxiliaryPreparation::FinishQueued(AuxiliaryValues &)
    {
        DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
    }
#endif
}
