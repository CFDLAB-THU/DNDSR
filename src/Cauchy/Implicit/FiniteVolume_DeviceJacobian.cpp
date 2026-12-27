#include "Cauchy/Implicit/JacobianRowBatches.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels.hpp"
#include "Cauchy/Implicit/FiniteVolumeDeviceJacobian.hpp"
#include "Cauchy/Implicit/CUDA/ACMJacobianKernels.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    void FiniteVolume::PrepareDeviceJacobian(const EquationDofs &state, const AuxiliaryValues &auxiliary,
                                             const R::Array<real> &inversePseudoTime, LinearProblemContext &output,
                                             JacobianPreparation controls, real time, const JacobianContext &context) const
    {
        const TimelineScope timeline("Cauchy/Linear/PrepareJacobian");
#ifdef DNDS_USE_CUDA
        auto &work = context.workspace.get();
        ValidateWorkspace(state, work);
        output.Validate();
        const index n = state.ComponentNumber(), owned = Metrics().NumCell(), all = Metrics().NumCellProc();
        const auto device = Device();
        const bool acm = _data->equation.IsACM();
        DNDS_check_throw_info(context.stream && context.stream->Context().device == device &&
                                  device.space == R::MemorySpace::CUDA && state.Device() == device &&
                                  state.PhysicalFieldNumber() == 1 && output.Device() == device &&
                                  (controls.mapping ? controls.mapping.Matches(*this, output) && output.HasAssembledOffDiagonal() &&
                                                          output.DiagonalMode() == DiagonalStorage::Block
                                                    : output.Space().Same(state.Space())) &&
                                  output.Components() == n,
                              "device Jacobian requires one matching combined-AoS state, matrix and execution lane");
        const bool full = output.DiagonalMode() == DiagonalStorage::Block;
        DNDS_check_throw_info(acm || !controls.roeDissipation || (n == 5 && full),
                              "Roe Jacobian requires the flow5 full-block profile");
        DNDS_check_throw_info(std::isfinite(time) && std::isfinite(controls.physicalMass) && controls.physicalMass >= 0 &&
                                  std::isfinite(controls.residualScale) && controls.residualScale >= 0,
                              "invalid device Jacobian time or coefficients");
        DNDS_check_throw_info(_data->settings.equation.source == "none" && auxiliary.faceSpectralRadius,
                              "device Jacobian requires prepared signals and no chemical source");
        const auto checkTable = [&](const R::Array<real> &array, index rows, index width)
        {
            DNDS_check_throw_info(array.GetDevice() == device && array.Layout().Kind() == R::RowLayoutKind::Table &&
                                      array.RowCount() == rows && array.Layout().Width() == width,
                                  "device Jacobian input placement or AoS shape differs");
        };
        const auto &field = state.CoupledField();
        output.ConfigureInputLayout(_data->settings.execution.kernels.stateInputLayout == "aosoa32"
                                        ? LinearInputLayout::Tiled32
                                        : LinearInputLayout::Native);
        checkTable(field.Owned(), owned, n);
        checkTable(field.Ghost(), all - owned, n);
        checkTable(inversePseudoTime, owned, 1);
        checkTable(*auxiliary.faceSpectralRadius, _data->stencil.stencilFaces.RowCount(), 2);
        if (!controls.mapping)
            output.ValidateColumns(_data->jacobianColumns);
        const auto checkAlias = [&](const R::Array<real> &input)
        {
            DNDS_check_throw_info(!input.Storage().Overlaps(output.Diagonal().Storage()) &&
                                      (!output.HasAssembledOffDiagonal() || !input.Storage().Overlaps(output.OffDiagonal().Values().Storage())),
                                  "device Jacobian output aliases an input");
        };
        if (context.sourceDerivative)
            checkAlias(*context.sourceDerivative);
        checkAlias(field.Owned());
        checkAlias(field.Ghost());
        checkAlias(inversePseudoTime);
        checkAlias(*auxiliary.faceSpectralRadius);
        auto workspaceSession = work.session.Acquire();
        const auto boundary = PreparedBoundaryInputs(work);
        DNDS_check_throw_info(!HasInterfaces() || boundary, "device interface Jacobian requires its centered boundary publication");
        if (boundary)
            ValidateBoundaryInputs(*boundary, time);
        const auto &incoming = boundary ? boundary->FaceCenterValues().CoupledField().Owned() : _data->deviceEmpty;
        const auto &shiftedWallCenters = _data->shiftedWallCenters ? *_data->shiftedWallCenters : _data->deviceEmpty;
        checkAlias(incoming);
        // Volume operators use domain indices. Keep only their accumulator
        // local, and write the completed rows straight to the combined matrix.
        const auto accumulator = [&](auto &scratch) -> R::Array<real> &
        {
            if (!controls.mapping)
                return output.Diagonal();
            auto &local = scratch->localDiagonal;
            if (local.GetDevice() != device || local.RowCount() != owned || local.Layout().Width() != n * n)
                local = R::Array<real>(R::RowLayout::Dense(owned, n * n), device);
            return local;
        };
        if (acm)
        {
            DNDS_check_throw_info(full && output.HasAssembledOffDiagonal() && n >= 4 && n <= 6,
                                  "CUDA ACM Jacobian requires full assembled blocks of width four to six");
            if (_data->quadrature.source)
                ValidateEquationSourceJacobian(state, context, time);
            const auto &lane = *context.stream;
            auto engine = lane.LockEngine();
            if (!work.deviceJacobian)
                work.deviceJacobian = std::make_shared<Workspace::DeviceJacobianData>(_data, n, lane.Context());
            const auto scratch = work.deviceJacobian;
            auto physics = _data->equation.ACMParameters();
            physics.roe = _data->settings.numerics.flux == "Roe";
            std::array<bool, 6> active{};
            const Algebra::ComponentSelection selection(n, controls.updateComponents);
            for (index j = 0; j < n; ++j)
                active[j] = selection.Includes(j);
            R::SubmitArrays(engine, lane, [](auto where, auto result)
                            { CUDA::ClearNumericalStatus(where, result); }, R::WriteAs<R::FixedRows<1>>(scratch->result));
            if (_data->quadrature.source)
            {
                R::SubmitArrays(engine, lane, [](R::ExecutionContext where, auto diagonal)
                                { Algebra::ApplyRowViews(where, Algebra::PointwiseOperation::Fill, diagonal.DynamicView(), {}, {}, 0.0); }, R::WriteAs<R::UniformTableRows>(accumulator(scratch)));
                if (_data->settings.implicit.sourceJacobianMode == "rhsQuadrature")
                {
                    R::SubmitArrays(engine, lane, [scratch, n, full, rowMajor = output.RowMajorBlocks(), scale = controls.residualScale](auto where, auto source, auto diagonal)
                                    { scratch->metric.VisitCells([&](auto cells)
                                                                 { CUDA::ApplyVolumeSourceDerivative(where, cells, source, diagonal, n, full, rowMajor, scale); }); }, R::ReadAs<R::TableRows>(*context.sourceDerivative), R::ReadWriteAs<R::UniformTableRows>(accumulator(scratch)));
                }
                else
                    scratch->SubmitSource(work, engine, lane, state, accumulator(scratch), full, controls.residualScale, output.RowMajorBlocks());
            }
            auto blocks = output.OffDiagonal().Values();
            R::SubmitArrays(engine, lane, [scratch, physics, active, mapping = controls.mapping, partition = output.OffDiagonal().Partition(), profile = ResolveEquationPhysicsProfile(_data->equation), scale = controls.residualScale, mass = controls.physicalMass, rowMajor = output.RowMajorBlocks(), frame = _data->motion.At(time).KernelParameters(), physicalBoundary = controls.scalarBoundaryDerivative](auto where, auto owned, auto ghost, auto tau, auto radius, auto incoming, auto offsets, auto source, auto diagonal, auto blocks, auto status, auto shifted)
                            {
                const auto batches = scratch->stencil.VisitTyped([&](const auto &view)
                    { return JacobianRowBatches(view, owned.RowCount(), scratch->owner->settings.execution.overlap); });
                scratch->stencil.VisitKernelDescriptor([&](auto descriptor)
                {
                using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                CUDA::ACMJacobianInputT<Stencil> q{};
                q.mapping=mapping;
                q.localSource=source;
                q.input = {owned,ghost};
                q.stencil = descriptor;
                const auto bc = scratch->owner->deviceACMBoundaryConditions.View(where.device);
                q.conditions.rows = {bc.data(),nullptr,index(bc.size()),1,1,nullptr,R::RowLayoutKind::Table,where.device};
                q.physics = physics;
                q.tau = tau;
                q.radius = radius;
                q.incoming = incoming;
                q.shiftedWallCenters = shifted;
                if (scratch->walls) q.wallMean = scratch->walls->View().cellMean;
                q.diagonal = diagonal;
                q.offDiagonal = {blocks,offsets,owned.Width(),rowMajor,partition.View(where.device)};
                q.physicalInverseDt = mass;
                q.profile = profile;
                q.residualScale = scale;
                q.active = active;
                q.physicalBoundary = physicalBoundary;
                q.sstScalarColumns = scratch->owner->settings.execution.kernels.acmSSTScalarJacobian &&
                                     scratch->owner->settings.equation.rans.model == "KOmegaSST";
                q.frame = frame;
                q.sourcePrepared = scratch->owner->quadrature.source;
                for (const auto &rows : batches)
                    CUDA::PrepareACMFluxJacobian(where,q,rows,status);
                }); }, R::ReadAs<R::TableRows>(field.Owned()), R::ReadAs<R::TableRows>(field.Ghost()), R::ReadAs<R::TableRows>(inversePseudoTime), R::ReadAs<R::TableRows>(*auxiliary.faceSpectralRadius), R::ReadAs<R::TableRows>(incoming), R::ReadAs<R::FixedRows<1>>(output.OffDiagonal().OffsetArray()), R::ReadAs<R::UniformTableRows>(controls.mapping && _data->quadrature.source ? scratch->localDiagonal : _data->deviceEmpty), R::ReadWriteAs<R::UniformTableRows>(output.Diagonal()), R::ReadWriteAs<R::UniformTableRows>(blocks), R::WriteAs<R::FixedRows<1>>(scratch->rowsStatus), R::ReadAs<R::TableRows>(shiftedWallCenters));
            scratch->AppendStatus(engine, lane, scratch->rowsStatus);
            if (context.checks)
            {
                context.checks->Capture(IterationPhase::Jacobian, scratch->result);
                return;
            }
            lane.Record().WaitHost();
            const auto result = scratch->result.To(R::Device::Host(), lane.Context());
            RequireNumericalSuccess(result.Read().View()(0, 0), "CUDA ACM Jacobian preparation");
            return;
        }
        const auto physics = PerfectGasSpatialParameters::FromEquation(_data->equation, Metrics().Dimension());
        physics.Validate(int(n));
        const bool wave = controls.roeDissipation && _data->settings.numerics.riemann.useStencil && _data->fluxPolicy.transverseSignal;
        const bool pressure = controls.roeDissipation && _data->settings.numerics.riemann.useStencil && _data->fluxPolicy.pressureStencil;
        DNDS_check_throw_info((!wave || auxiliary.cellWaveJump) && (!pressure || auxiliary.cellPressureMinimum),
                              "Roe Jacobian requires the configured flux stencil signals");
        for (const auto *signal : {wave ? &*auxiliary.cellWaveJump : nullptr, pressure ? &*auxiliary.cellPressureMinimum : nullptr})
            if (signal)
            {
                DNDS_check_throw_info(signal->Space().Same(state.Space()), "Jacobian signal row space differs");
                const index width = pressure && signal == &*auxiliary.cellPressureMinimum ? 2 : 1;
                checkTable(signal->Owned(), owned, width);
                checkTable(signal->Ghost(), all - owned, width);
                checkAlias(signal->Owned());
                checkAlias(signal->Ghost());
            }
        if (_data->quadrature.source)
            ValidateEquationSourceJacobian(state, context, time);
        auto engine = context.stream->LockEngine();
        const auto &stream = *context.stream;
        if (!work.deviceJacobian)
            work.deviceJacobian = std::make_shared<Workspace::DeviceJacobianData>(_data, n, stream.Context());
        const auto scratch = work.deviceJacobian;
        if (scratch->inputOwned)
        {
            scratch->inputOwned->Refresh(engine, stream, field.Owned());
            scratch->inputGhost->Refresh(engine, stream, field.Ghost());
        }
        const auto &inputOwned = scratch->inputOwned ? scratch->inputOwned->Values() : field.Owned();
        const auto &inputGhost = scratch->inputOwned ? scratch->inputGhost->Values() : field.Ghost();
        const auto slot = scratch->Acquire(controls.roeDissipation);
        auto &values = slot->values;
        const auto cells = R::RowSelectionShape::AllRows(owned);
        CUDA::FrozenJacobianParameters parameters;
        parameters.frame = _data->motion.At(time).KernelParameters();
        parameters.gas = physics.gas;
        parameters.components = int(n);
        parameters.scale = controls.residualScale;
        parameters.roe = controls.roeDissipation;
        const Algebra::ComponentSelection selection(n, controls.updateComponents);
        for (index j = 0; j < n; ++j)
            parameters.active[j] = selection.Includes(j);

        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto result)
                        { CUDA::ClearNumericalStatus(context, result); }, R::WriteAs<R::FixedRows<1>>(scratch->result));
        R::SubmitArrays(engine, stream, [scratch, gas = physics.gas](R::ExecutionContext context, auto owned, auto ghost, auto means, auto p, auto dp, auto status)
                        { scratch->metric.VisitCells([&](auto cells)
                                                     { CUDA::FreezeJacobianMeans(context, cells, gas, owned, ghost, means, p, dp, status); }); }, R::ReadAs<R::UniformTableRows>(inputOwned), R::ReadAs<R::UniformTableRows>(inputGhost), R::WriteAs<R::UniformTableRows>(values.means), R::WriteAs<R::TableRows>(values.pressure), R::WriteAs<R::TableRows>(values.pressureDerivative), R::WriteAs<R::FixedRows<1>>(scratch->meansStatus));
        scratch->AppendStatus(engine, stream, scratch->meansStatus);
        R::SubmitArrays(engine, stream, [](R::ExecutionContext context, auto input, auto output)
                        { Algebra::ApplyRowViews(context, Algebra::PointwiseOperation::Copy, output.DynamicView(), input.DynamicView()); }, R::ReadAs<R::TableRows>(*auxiliary.faceSpectralRadius), R::WriteAs<R::TableRows>(values.radius));
        R::SubmitArrays(engine, stream, [scratch, cells, parameters, controls, full, rowMajorBlocks = output.RowMajorBlocks()](R::ExecutionContext context, auto tau, auto diagonal, auto status)
                        { scratch->metric.VisitCells([&](auto metric)
                                                     { CUDA::InitializePerfectGasFluxJacobianDiagonal(context, metric, tau, diagonal, status, cells,
                                                                                                      parameters.frame, controls.physicalMass, parameters.scale, parameters.components, full, rowMajorBlocks); }); }, R::ReadAs<R::TableRows>(inversePseudoTime), R::WriteAs<R::UniformTableRows>(accumulator(scratch)), R::WriteAs<R::FixedRows<1>>(scratch->rowsStatus));
        scratch->AppendStatus(engine, stream, scratch->rowsStatus);
        if (_data->quadrature.source)
        {
            if (_data->settings.implicit.sourceJacobianMode == "rhsQuadrature")
            {
                R::SubmitArrays(engine, stream, [scratch, n, full, rowMajor = output.RowMajorBlocks(), scale = parameters.scale](auto where, auto source, auto diagonal)
                                { scratch->metric.VisitCells([&](auto cells)
                                                             { CUDA::ApplyVolumeSourceDerivative(where, cells, source, diagonal, n, full, rowMajor, scale); }); }, R::ReadAs<R::TableRows>(*context.sourceDerivative), R::ReadWriteAs<R::UniformTableRows>(accumulator(scratch)));
            }
            else
                scratch->SubmitSource(work, engine, stream, state, accumulator(scratch), full, parameters.scale, output.RowMajorBlocks());
        }

        const auto freezeSignal = [&](const auto &input, R::Array<real> &target, const char *name)
        {
            if (target.GetDevice() != device || target.RowCount() != all || target.Layout().Width() != 1)
            {
                target = R::Array<real>(R::RowLayout::Dense(all, 1), device);
                target.SetName(name, DNDS_ALLOCATION_SITE());
            }
            R::SubmitArrays(engine, stream, [scratch](R::ExecutionContext context, auto owned, auto ghost, auto output)
                            {
                                // The approximate Jacobian uses only the AUSMPW+ minimum.
                                owned.width = ghost.width = 1;
                                scratch->metric.VisitCells([&](auto cells) { CUDA::FreezeJacobianSignal(context, cells, owned, ghost, output); }); }, R::ReadAs<R::TableRows>(input.Owned()), R::ReadAs<R::TableRows>(input.Ghost()), R::WriteAs<R::TableRows>(target));
        };
        if (wave)
            freezeSignal(*auxiliary.cellWaveJump, scratch->waveJump, "Cauchy/Jacobian/waveJump");
        if (pressure)
            freezeSignal(*auxiliary.cellPressureMinimum, scratch->pressureMinimum, "Cauchy/Jacobian/pressureMinimum");
        R::SubmitArrays(engine, stream, [scratch, splitRows = output.HasAssembledOffDiagonal() && _data->settings.execution.overlap, parameters, physics, controls, full, time, rowMajorBlocks = output.RowMajorBlocks()](R::ExecutionContext context, auto means, auto p, auto dp, auto radius, auto incoming, auto wave, auto minimum, auto initial, auto diagonal, auto magnitudes, auto status, auto shifted)
                        {
            const auto conditions = scratch->conditions.View<PerfectGasBoundaryParameters>();
            const auto batches = scratch->stencil.VisitTyped([&](const auto &view)
                { return JacobianRowBatches(view, scratch->owner->metrics.NumCell(), splitRows); });
            scratch->stencil.VisitKernelDescriptor([&](auto descriptor)
            {
            using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
            CUDA::JacobianFaceInputT<Stencil> request;
            request.stencil = descriptor;
            request.ownedCells = scratch->owner->metrics.NumCell();
            request.incidences = scratch->owner->stencil.IncidenceNumber();
            request.conditions = {conditions.data, nullptr, index(conditions.size), 1, 1, nullptr, R::RowLayoutKind::Table, context.device};
            request.means = means; request.pressure = p; request.pressureDerivative = dp; request.radius = radius;
            request.incoming = incoming; request.waveJump = wave; request.pressureMinimum = minimum;
            request.shiftedWallCenters = shifted;
            if (scratch->walls)
            {
                const auto mean = scratch->walls->View().cellMean;
                request.wallMean = {mean.data, mean.offsets, mean.rows, mean.width, mean.stride, mean.sizes, mean.kind, mean.device};
            }
            request.parameters = parameters; request.rans = physics.rans.kind;
            request.solver = scratch->owner->flux.Kind(); request.fluxSettings = scratch->owner->fluxPolicy.settings;
            request.mapping = controls.mapping;
            request.localDiagonal = initial;
            request.rowMajorBlocks = rowMajorBlocks;
            request.time = time; request.physicalBoundary = controls.scalarBoundaryDerivative;
            for (const auto &rows : batches)
                CUDA::AssemblePerfectGasFluxJacobian(context, request, rows, diagonal, full, magnitudes, status);
            }); }, R::ReadAs<R::UniformTableRows>(values.means), R::ReadAs<R::TableRows>(values.pressure), R::ReadAs<R::TableRows>(values.pressureDerivative), R::ReadAs<R::TableRows>(values.radius), R::ReadAs<R::TableRows>(incoming), R::ReadAs<R::TableRows>(wave ? scratch->waveJump : _data->deviceEmpty), R::ReadAs<R::TableRows>(pressure ? scratch->pressureMinimum : _data->deviceEmpty), R::ReadAs<R::UniformTableRows>(controls.mapping ? scratch->localDiagonal : _data->deviceEmpty), R::ReadWriteAs<R::UniformTableRows>(output.Diagonal()), R::WriteAs<R::TableRows>(values.magnitudes), R::ReadWriteAs<R::FixedRows<1>>(scratch->rowsStatus), R::ReadAs<R::TableRows>(shiftedWallCenters));
        scratch->AppendStatus(engine, stream, scratch->rowsStatus);
        if (output.HasAssembledOffDiagonal())
        {
            // Array handles share storage; submission owns the write reservation.
            auto blocks = output.OffDiagonal().Values();
            R::SubmitArrays(engine, stream, [scratch, owned, parameters, mapping = controls.mapping, partition = output.OffDiagonal().Partition(), rowMajorBlocks = output.RowMajorBlocks()](R::ExecutionContext context, auto means, auto p, auto dp, auto radius, auto magnitudes, auto blocks, auto offsets, auto status)
                            {
                const auto batches = scratch->stencil.VisitTyped([&](const auto &view)
                    { return JacobianRowBatches(view, owned, scratch->owner->settings.execution.overlap); });
                scratch->geometryRead->VisitTyped([&](auto geometry)
                {
                const CUDA::FrozenJacobianInputT<typename decltype(geometry)::StencilType> request{geometry, means, p, dp, radius, magnitudes, parameters, mapping};
                for (const auto &rows : batches)
                    CUDA::AssembleFrozenJacobian(context, request, rows, {blocks, offsets, parameters.components, rowMajorBlocks, partition.View(context.device)}, status);
                }); }, R::ReadAs<R::UniformTableRows>(values.means), R::ReadAs<R::TableRows>(values.pressure), R::ReadAs<R::TableRows>(values.pressureDerivative), R::ReadAs<R::TableRows>(values.radius), R::ReadAs<R::TableRows>(values.magnitudes), R::ReadWriteAs<R::UniformTableRows>(blocks), R::ReadAs<R::FixedRows<1>>(output.OffDiagonal().OffsetArray()), R::WriteAs<R::FixedRows<1>>(scratch->assemblyStatus));
            scratch->AppendStatus(engine, stream, scratch->assemblyStatus);
        }
        // Fixed-work Jacobi consumes the status in lane order. Immediate callers
        // observe this preparation before acquiring the published evaluator.
        if (context.checks)
            context.checks->Capture(IterationPhase::Jacobian, scratch->result);
        else
        {
            stream.Record().WaitHost();
            const auto result = scratch->result.To(R::Device::Host(), stream.Context());
            RequireNumericalSuccess(result.Read().View()(0, 0), "device Jacobian preparation");
        }
        if (!output.HasAssembledOffDiagonal())
        {
            auto publication = std::make_shared<FrozenJacobianOperator>(output.Space().Pin(), scratch->publicationGeometry,
                                                                        values, parameters, stream.Context());
            output.PublishOffDiagonalEvaluator(publication);
            slot->publication = publication;
        }
#else
        (void)state;
        (void)auxiliary;
        (void)inversePseudoTime;
        (void)output;
        (void)controls;
        (void)time;
        (void)context;
        DNDS_check_throw_info(false, "CUDA Jacobian preparation is not compiled");
#endif
    }
}
