#include "Cauchy/Config/BuildFeatures.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FlowErrorOperator.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeStateKernels.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Algebra/DofHalo.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumePointKernels.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/LimitedVRInternal.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/ViscousFlux.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Input/FlowProfile.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "Cauchy/State/MeanStateCheck.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "CFV/Math/PeriodicFrame.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Implicit/CUDA/NonlinearKernels.hpp"
#endif
#include <limits>
#include <climits>
#include <cstdlib>
#include <chrono>
#include <cstdio>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    FiniteVolume::FiniteVolume(ssp<Geom::UnstructuredMesh> mesh, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress)
        : FiniteVolume(PrepareUnstructuredDomainGeometry(mesh, mesh ? mesh->getMPI().comm : MPI_COMM_NULL,
                                                         settings.implicit.collectiveChecks),
                       settings, equation, std::move(progress), {}) {}
    FiniteVolume::FiniteVolume(PreparedDomainGeometry geometry, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress)
        : FiniteVolume(std::move(geometry), settings, equation, std::move(progress), {}) {}
    FiniteVolume FiniteVolume::WithImmersedStage(PreparedDomainGeometry geometry) const
    {
        DNDS_check_throw_info(geometry.Immersed() && geometry.Immersed() == PreparedGeometry().Immersed() &&
                                  !geometry.Activity() && !PolynomialReconstruction(),
                              "incompatible immersed stage geometry");
        auto metrics = geometry.VisitSource([&](const auto &source) -> CFV::FiniteVolumePlan
                                            {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed stage requires a Cartesian tree");
            else
                return Metrics().WithCartesianSolid(source.solid); });
        return FiniteVolume(std::move(geometry), _data->settings, _data->equation, {}, std::move(metrics));
    }

    FiniteVolume FiniteVolume::Redistribute(CFV::DerivedDataTransfer &transfer, CFV::DerivedDataPolicy policy,
                                            Runtime::ExecutionContext context, Diagnostics::SetupProgress progress) const
    {
        auto metrics = _data->metrics.Redistribute(transfer, policy);
        std::optional<CFV::VariationalReconstructionPlan> reconstruction;
        if (_data->reconstruction)
            reconstruction = _data->reconstruction->Redistribute(metrics, transfer, policy, progress,
                                                                 _data->settings.execution.device == "cpu");
        auto destination = transfer.IsCartesian()
                               ? transfer.VisitCartesian([](const auto &geometry)
                                                         { return PreparedDomainGeometry(geometry.destinationSpace, geometry.destinationSolid); })
                               : PreparedDomainGeometry(transfer.Mesh().DestinationMesh());
        FiniteVolume result(std::move(destination), _data->settings, _data->equation, progress,
                            std::move(metrics), std::move(reconstruction), policy == CFV::DerivedDataPolicy::Migrate ? this : nullptr, &transfer);
        transfer.Record("CFV/gradient/operators", 0, false, "rebuild destination incidence weights and boundary slots");
        if (_data->limitedVRGeometry)
            transfer.Record("CFV/LVR/stencil", 0, false, "rebuild destination neighbor and halo routes");
        transfer.Record("Cauchy/routing-workspace-linear", 0, false, "partition-dependent setup");
        return context.device == R::Device::Host() ? result : result.Placed(context.device, context);
    }
    FiniteVolume::FiniteVolume(PreparedDomainGeometry geometry, const DomainSettings &settings, const EquationSystem &equation,
                               Diagnostics::SetupProgress progress, std::optional<CFV::FiniteVolumePlan> preparedMetrics,
                               std::optional<CFV::VariationalReconstructionPlan> preparedReconstruction,
                               const FiniteVolume *source, CFV::DerivedDataTransfer *transfer)
    {
        // Agree the actual selection before optional stages can diverge. The
        // metric plan retains this immutable policy for subsequent operators.
        R::CommunicationDetail::AgreePolicy(geometry.Communicator(), settings.implicit.collectiveChecks);
        R::CommunicationDetail::LocalStage(geometry.Communicator(), settings.implicit.collectiveChecks, [&]
                                           {
            geometry.Validate();
            settings.bodyForcing.Validate();
            DNDS_check_throw_info(!settings.bodyForcing.enabled || geometry.IsCartesian(),
                                  "body forcing requires Cartesian solid classification");
            RequireBuiltEquation(equation.IsACM(), geometry.Dimension());
            if (geometry.IsCartesian())
            {
                DNDS_check_throw_info(settings.mesh.dimension == geometry.Dimension(), "domain dimension differs from prepared geometry");
                DNDS_check_throw_info((settings.numerics.reconstruction == "constant" || settings.numerics.reconstruction == "gradient" ||
                                      settings.numerics.reconstruction == "variational") &&
                                      !RigidMotion(settings.motion, geometry.Dimension()).At(0).moving,
                                      "Cartesian Cauchy requires a supported stationary reconstruction policy");
                for (const auto &[zone, condition] : settings.boundaries)
                    DNDS_check_throw_info(condition.kind != "interface" || geometry.Activity(), "Cartesian interfaces require a settled overset assembly");
            }
            else
            {
                auto required = Geom::MeshReadRequirements::CellFlux();
                required.allFaceCellsLocal = true;
                const auto closure = geometry.UnstructuredOwner()->AcquireRead(required);
            }
            settings.numerics.riemann.ValidateDissipation(!equation.IsACM(),
                equation.HasRANS() ? std::string_view(equation.RANS().Settings().model) : "none",
                equation.HasRANS() ? equation.RANS().Settings().desScale : veryLargeReal);
            settings.numerics.riemann.ValidatePressureBlend(!equation.IsACM(), !equation.HasMixture());
            if (settings.numerics.riemann.dissipationMode == Riemann::DissipationMode::DES)
                for (const auto &[zone, condition] : settings.boundaries)
                    DNDS_check_throw_info(condition.kind != "interface",
                        "DES dissipation requires the remote cell shield across a coupled-domain interface");
            settings.numerics.ValidatePositivity();
            DNDS_check_throw_info(settings.execution.redistributionSetup != CFV::DerivedDataPolicy::Unknown,
                                  "unknown redistribution setup policy");
            DNDS_check_throw_info(!settings.numerics.resolvedCellOmega ||
                                      (equation.IsACM() && equation.HasRANS() && equation.RANS().Kind() == Physics::RANS::ModelKind::KOmegaSST &&
                                       equation.ACMParameters().kinematicViscosity > 0),
                                  "resolvedCellOmega requires viscous ACM SST");
            settings.numerics.reconstructionSolver.Validate();
            DNDS_check_throw_info(!settings.numerics.reconstructionSolver.UsesAMG() ||
                                      (settings.numerics.reconstruction == "variational" && settings.numerics.limiter != "LVR"),
                                  "AMG reconstruction requires variational reconstruction without LVR; LVR-AMG is deferred");
            DNDS_check_throw_info(settings.numerics.vrBoundaryValue == "physicalTrace" || settings.numerics.vrBoundaryValue == "physicalMirrored",
                                  "vrBoundaryValue must be physicalTrace or physicalMirrored");
            DNDS_check_throw_info(settings.numerics.firstLayerWallDistanceMethod == "cellCenter" ||
                                      settings.numerics.firstLayerWallDistanceMethod == "halfMaxNodal",
                                  "firstLayerWallDistanceMethod must be cellCenter or halfMaxNodal");
            DNDS_check_throw_info(settings.initialState.is_null() && settings.referenceState.is_null(),
                                  "resolve tagged physical inputs before constructing FiniteVolume directly");
            if (equation.HasRANS())
                DNDS_check_throw_info(std::isfinite(settings.numerics.wallDistanceFloor) && settings.numerics.wallDistanceFloor >= 0 &&
                                          (geometry.IsCartesian() || geometry.UnstructuredOwner()->HasNodeWallDist()),
                                      "RANS FV requires a wall-distance source and a finite nonnegative wallDistanceFloor");
            settings.numerics.limitedVR.Validate();
            DNDS_check_throw_info(!NumericsSettings::IsP1OnlyLimiter(settings.numerics.limiter) ||
                                      settings.numerics.reconstruction == "gradient" ||
                                      (equation.HasRANS() && settings.numerics.UsesRANSGradientLimiterAlias()),
                                  "Barth and WBAP_Barth require direct gradient reconstruction or a variational RANS P1 overlay");
            DNDS_check_throw_info(settings.numerics.limiter != "WBAP" ||
                                      settings.numerics.reconstruction != "constant",
                                  "WBAP needs gradient or variational reconstruction");
            DNDS_check_throw_info(!equation.HasMixture() || settings.numerics.limiter != "LVR",
                                  "mixture LVR policy is not connected yet");
            DNDS_check_throw_info(!equation.IsACM() || settings.numerics.limiter != "LVR" || !settings.numerics.limitedVR.Active(),
                                  "the active Cauchy LVR physical policy requires a compressible equation");
            DNDS_check_throw_info(settings.numerics.limiter != "LVR" || (settings.numerics.reconstruction == "variational" && settings.numerics.cfv.maxOrder >= 2),
                                  "LVR requires degree2/3 variational reconstruction");
            DNDS_check_throw_info(settings.numerics.viscousGradient == "primitive" || settings.numerics.viscousGradient == "polynomial",
                                  "unknown Cauchy viscous gradient scheme"); }, "invalid Cauchy finite-volume setup");
        auto data = std::make_shared<Data>(std::move(geometry), ResolveSweepOrdering(settings), equation, progress,
                                           std::move(preparedMetrics), std::move(preparedReconstruction));
        if (equation.HasRANS())
        {
            auto setupStage = progress.Stage("FV/RANS-geometry");
            real minimum[]{data->metrics.WallDistance()->LocalMinimumCellCenterDistance(),
                           data->metrics.WallDistance()->LocalMinimumFirstLayerDistance()};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<real>{minimum, 2}, data->metrics.Communicator());
            auto wallDistanceReport = progress.Stage("FV/wall-center-distance", fmt::format("global min {:.9e}; quadrature samples use {}", minimum[0],
                                                                                            settings.numerics.cellCenterWallDistanceForQuadrature ? "cell center" : "quadrature policy"));
            if (std::isfinite(minimum[1]))
            {
                auto firstLayerReport = progress.Stage("FV/first-layer-distance",
                                                       fmt::format("{} global min {:.9e}", settings.numerics.firstLayerWallDistanceMethod, minimum[1]));
            }
        }
        const bool limitedVR = settings.numerics.limiter == "LVR" && settings.numerics.limitedVR.Active();
        {
            auto setupStage = progress.Stage("FV/stencil");
            data->BuildStencil();
        }
        {
            auto setupStage = progress.Stage("FV/source-quadrature");
            if (source && source->_data->quadrature.volumeSampling)
                data->quadrature.volumeSampling.emplace(data->metrics, *data->reconstruction,
                                                        settings.numerics.RHSIntegrationOrder(), equation.HasRANS() ? 1 : 0,
                                                        &*source->_data->quadrature.volumeSampling, transfer);
            else if (transfer)
                transfer->Record("CFV/sampling/volumeBasis", 0, false, "operator rebuild policy or absent cache");
            data->BuildSourceQuadrature();
        }
        if (!equation.IsACM())
        {
            auto setupStage = progress.Stage("FV/positivity-quadrature");
            data->BuildPositivityQuadrature(limitedVR);
        }
        data->stencil.Freeze(data->metrics);
        if (limitedVR)
        {
            auto setupStage = progress.Stage("FV/limited-VR");
            data->limitedVRGeometry = std::make_shared<LimitedVRGeometry>(*data);
        }
        if (data->settings.execution.device == "cpu")
            data->PrepareWallColumns({});
        _data = std::move(data);
        if (_data->equation.HasRANS())
            Metrics().Communication()->LocalStage([&]
                                                  { BuildRANSWallFunctionTargets(); },
                                                  "RANS wall-function target setup failed on another rank");
    }
    const CFV::FiniteVolumePlan &FiniteVolume::Metrics() const { return _data->metrics; }
    const NumericalReductions &FiniteVolume::Reductions() const { return _data->reductions; }
    R::TransferBinding FiniteVolume::BindHalo(CFV::FVField &field) const { return _data->BindHalo(field); }
    const EquationSystem &FiniteVolume::Equation() const { return _data->equation; }
    const DomainSettings &FiniteVolume::Settings() const { return _data->settings; }
    bool FiniteVolume::HasPressureBoundary() const { return _data->hasPressureBoundary; }
    bool FiniteVolume::IsPressureAnchorZone(int zone) const
    {
        const auto kind = _data->boundary.At(zone).kind;
        return kind == BoundaryKind::PressureOutlet || kind == BoundaryKind::Farfield;
    }
    OptionalRef<const CFV::VariationalReconstructionPlan> FiniteVolume::PolynomialReconstruction() const
    {
        return _data->reconstruction ? OptionalRef<const CFV::VariationalReconstructionPlan>(*_data->reconstruction)
                                     : OptionalRef<const CFV::VariationalReconstructionPlan>();
    }
    const PreparedDomainGeometry &FiniteVolume::PreparedGeometry() const { return _data->geometry; }
    const Geom::UnstructuredMesh &FiniteVolume::Mesh() const { return *_data->geometry.UnstructuredOwner(); }
    Geom::MeshReadAccess FiniteVolume::AcquireMeshRead(Geom::MeshReadRequirements requirements) const
    {
        Metrics().Validate();
        return _data->geometry.UnstructuredOwner()->AcquireRead(requirements);
    }
    const RigidMotion &FiniteVolume::Motion() const { return _data->motion; }

    Json FiniteVolume::ReconstructionMetadata() const
    {
        index components = 0;
        Json blocks = Json::array();
        for (const auto &block : _data->equation.Schema().blocks)
        {
            components += index(block.components.size());
            blocks.push_back({{"name", block.name}, {"components", block.components.size()}});
        }
        return {{"dimension", Metrics().Dimension()},
                {"family", _data->settings.numerics.reconstruction},
                {"coefficient_dofs", _data->reconstruction ? _data->reconstruction->NRecDOF() : 0},
                {"components", components},
                {"blocks", std::move(blocks)},
                {"coefficient_role", "unlimitedGuess"},
                {"cfv", _data->settings.numerics.cfv}};
    }
    void FiniteVolume::Initialize(EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive) const
    {
        Metrics().Communication()->LocalStage([&]
                                              {
            state.RequireSchema(_data->equation.Schema());
            DNDS_check_throw_info(!_data->equation.HasMixture() && !_data->equation.HasRANS() && state.ComponentNumber() == 5,
                                  "analytic flow-profile initialization currently requires a pure flow5 equation");
            DNDS_check_throw_info(Device() == R::Device::Host() && state.Device() == Device() &&
                                      state.Space().Same(Metrics().Space()),
                                  "flow profile initialization requires matching host geometry and state");
            const auto frame = _data->motion.At(0);
            if (_data->geometry.IsCartesian())
            {
                const auto baseline = frame.LocalState(_data->equation.Gas().Conservative(primitive));
                DNDS_check_throw_info(_data->equation.Gas().Admissible(baseline), "flow profile baseline is not admissible");
                constexpr int order = Geom::Elem::INT_ORDER_MAX;
                const auto prepared = Metrics().WithCellQuadratures({{order, false, true, true}});
                const auto quadrature = prepared.AcquireVolumeQuadratureRead(order);
                auto write = state.WriteOwned();
                const auto flow = write.Block("flow");
                quadrature.VisitTyped([&](const auto &rule)
                                      { RequireNumericalSuccess(CPU::InitializeFlowProfile(rule, flow, profile, primitive, _data->equation.Gas(), frame), "flow profile initialization"); });
            }
            else
            {
                auto meshRead = _data->geometry.UnstructuredOwner()->AcquireRead(Geom::MeshReadRequirements::CellFlux());
                const auto mesh = meshRead.HostView();
                auto write = state.WriteOwned();
                const auto flow = write.Block("flow");
                RequireNumericalSuccess(CPU::InitializeFlowProfile(mesh, flow, profile, primitive, _data->equation.Gas(), frame), "flow profile initialization");
            } });
    }
    std::array<FlowState, 3> FiniteVolume::Error(const EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive, real time,
                                                 std::optional<R::ExecutionStream> stream) const
    {
        auto engine = stream ? stream->LockEngine() : R::EagerEngine{};
        const auto lane = stream ? *stream : engine.CreateCPUStream();
        std::optional<FlowErrorOperator> operation;
        Metrics().Communication()->LocalStage([&]
                                              { operation.emplace(*this, lane.Context()); });
        return operation->Evaluate(engine, lane, state, profile, primitive, time);
    }
    void FiniteVolume::ApplyResolvedCellOmega(R::EagerEngine &engine, const R::ExecutionStream &stream, EquationDofs &candidate) const
    {
        if (!_data->settings.numerics.resolvedCellOmega || _data->hasModeledWallFunction)
            return;
        const auto &cells = _data->metrics.WallDistance()->FirstLayerCells();
        if (!cells.RowCount())
            return;
        const auto block = candidate.LocateBlock("rans");
        const index column = block.firstComponent + 1;
        const real coefficient = (6.0 / 0.075) * _data->equation.ACMParameters().kinematicViscosity;
        R::SubmitArrays(engine, stream, [column, coefficient](R::ExecutionContext context, auto selected, auto state)
                        {
                            if (context.device == R::Device::Host())
                                for (index i = 0; i < selected.RowCount(); ++i)
                                {
                                    const auto cell = selected(i, 0);
                                    state(cell.cell, column) = coefficient / sqr(cell.distance);
                                }
#ifdef DNDS_USE_CUDA
                            else
                                CUDA::SetResolvedCellOmega(context, selected, state, column, coefficient);
#endif
                        },
                        R::ReadAs<R::FixedRows<1>>(cells), R::ReadWriteAs<R::UniformTableRows>(candidate.PhysicalField(block.physicalField).Owned()));
    }
    void FiniteVolume::BuildRANSWallFunctionTargets()
    {
        if (!_data->equation.HasRANS())
            return;
        const bool legacyResolved = _data->settings.numerics.resolvedCellOmega;
        const auto kind = _data->equation.RANS().Kind();
        const bool sst = kind == Physics::RANS::ModelKind::KOmegaSST;
        _data->hasModeledWallFunction = false;
        _data->wallProjectionColumns = 0;
        for (const auto &condition : _data->boundaryConditions)
            _data->hasModeledWallFunction = _data->hasModeledWallFunction ||
                                            condition.wallFunction == WallFunctionKind::NicholsNelson ||
                                            (condition.wallFunction == WallFunctionKind::AllmarasKnopp && sst);
        // Preserve the historical first-layer-cell selector and arithmetic
        // exactly when only the resolved omega option is active.
        if (!_data->hasModeledWallFunction)
            return;

        struct Candidate
        {
            index cell = -1;
            real distance = 0;
            std::array<real, 3> point{}, normal{};
            int zone = 0;
        };
        std::map<index, Candidate> selected;
        auto faceRead = ReadBoundaryFaces();
        const auto faces = faceRead.View<R::FixedRows<1>>();
        const auto metricRead = _data->metrics.AcquireRead();
        metricRead.VisitTyped([&](const auto &view)
                              {
            for (index i = 0; i < faces.RowCount(); ++i)
            {
                const auto face = faces(i, 0);
                if (face.interface)
                    continue;
                const auto &condition = _data->boundary.At(face.zone);
                if (condition.kind != BoundaryKind::NoSlipWall ||
                    (condition.wallFunction == WallFunctionKind::AllmarasKnopp && !sst) ||
                    (condition.wallFunction == WallFunctionKind::Resolved && !legacyResolved))
                    continue;
                const index cell = index(face.cell);
                const auto center = view.GetCellCent(cell);
                real signedDistance = 0;
                for (int d = 0; d < 3; ++d)
                    signedDistance += (center[d] - face.point[d]) * face.normal[d];
                const real distance = std::abs(signedDistance);
                DNDS_check_throw_info(std::isfinite(distance) && distance > 0,
                                      "wall-function first-cell normal distance is invalid");
                Candidate row{cell, distance, {face.point[0], face.point[1], face.point[2]},
                              {face.normal[0], face.normal[1], face.normal[2]}, face.zone};
                const auto found = selected.find(cell);
                const auto lexicographicallyBefore = [&](const Candidate &old)
                {
                    if (face.zone != old.zone)
                        return face.zone < old.zone;
                    for (int d = 0; d < 3; ++d)
                        if (face.point[d] != old.point[d])
                            return face.point[d] < old.point[d];
                    return false;
                };
                if (found == selected.end() || distance < found->second.distance ||
                    (distance == found->second.distance && lexicographicallyBefore(found->second)))
                    selected[cell] = row;
            } });
        std::vector<uint8_t> constraintMasks(size_t(_data->metrics.Space().OwnedRows()), 0);
        std::vector<FiniteVolumeDetail::RANSWallProjectionRow> projectionRows;
        projectionRows.reserve(selected.size());
        if (!selected.empty())
        {
            for (const auto &[cell, candidate] : selected)
            {
                const auto &condition = _data->boundary.At(candidate.zone);
                FiniteVolumeDetail::RANSWallProjectionRow row{};
                row.cell = candidate.cell;
                row.distance = candidate.distance;
                row.wallTemperature = condition.temperature;
                row.law = condition.wallFunction;
                row.point = candidate.point;
                row.normal = candidate.normal;
                row.isothermal = condition.isothermal;
                row.wallMovesWithMesh = condition.wallMovesWithMesh;
                for (int d = 0; d < 3; ++d)
                    row.velocity[d] = condition.velocity[d];
                projectionRows.push_back(row);
                // Legacy resolved omega is projected but has no modeled-wall defect mask.
                _data->wallProjectionColumns |= FiniteVolumeDetail::WallProjectionColumns(row.law, sst, legacyResolved);
                constraintMasks[size_t(cell)] = FiniteVolumeDetail::WallProjectionColumns(row.law, sst, false);
            }
        }
        _data->preparedRANSWallTargets = R::Array<FiniteVolumeDetail::RANSWallProjectionRow>(
            R::RowLayout::Dense(index(projectionRows.size()), 1));
        if (!projectionRows.empty())
        {
            auto write = _data->preparedRANSWallTargets.Write();
            const auto rows = write.View<R::FixedRows<1>>();
            for (index i = 0; i < index(projectionRows.size()); ++i)
                rows(i, 0) = projectionRows[size_t(i)];
        }
        _data->preparedRANSWallTargets.SetName("Cauchy/RANS/wallFunctionTargets", DNDS_ALLOCATION_SITE());
        const bool hasConstraint = std::any_of(constraintMasks.begin(), constraintMasks.end(), [](uint8_t bits)
                                               { return bits != 0; });
        if (hasConstraint)
            _data->wallFunctionConstraintMasks = R::MetadataBuffer<uint8_t>(constraintMasks);
    }
    const R::MetadataBuffer<uint8_t> &FiniteVolume::WallFunctionConstraintMasks() const
    {
        return _data->wallFunctionConstraintMasks;
    }
    bool FiniteVolume::HasRANSWallFunctionTargets() const
    {
        return _data->preparedRANSWallTargets.RowCount() != 0;
    }
    void FiniteVolume::ApplyRANSWallFunction(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                             EquationDofs &state, real time, uint8_t columns) const
    {
        if (!(columns & _data->wallProjectionColumns))
            return;
        DNDS_check_throw_info(std::isfinite(time), "wall-function projection time is nonfinite");
        const auto flow = state.LocateBlock("flow");
        const auto rans = state.LocateBlock("rans");
        const bool sst = _data->equation.RANS().Kind() == Physics::RANS::ModelKind::KOmegaSST;
        const bool sa = _data->equation.RANS().Kind() == Physics::RANS::ModelKind::SA;
        DNDS_check_throw_info(sst || sa, "first-cell wall functions require SA or SST");
        FiniteVolumeDetail::RANSWallProjectionParameters parameters{};
        parameters.acm = _data->equation.IsACM();
        parameters.sst = sst;
        parameters.columns = columns;
        parameters.legacyOmega = _data->settings.numerics.resolvedCellOmega;
        parameters.frame = Motion().At(time).KernelParameters();
        parameters.flowFirst = flow.firstComponent;
        parameters.ransFirst = rans.firstComponent;
        parameters.viscosityReference = _data->equation.RANS().Settings().viscosityReference;
        if (parameters.acm)
            parameters.acmKinematicViscosity = _data->equation.ACMParameters().kinematicViscosity;
        else
            parameters.gas = _data->equation.Gas();
        if (flow.physicalField == rans.physicalField)
        {
            auto &field = state.PhysicalField(flow.physicalField).Owned();
            R::SubmitArrays(engine, stream, [parameters](R::ExecutionContext context, auto selected, auto state)
                            {
                                if (context.device == R::Device::Host())
                                    for (index i = 0; i < selected.RowCount(); ++i)
                                        FiniteVolumeDetail::ProjectRANSWallTarget(selected(i, 0), parameters, state.ConstView(), state);
#ifdef DNDS_USE_CUDA
                                else
                                    CUDA::ApplyRANSWallFunction(context, selected, state.ConstView(), state, parameters);
#endif
                            },
                            R::ReadAs<R::FixedRows<1>>(_data->preparedRANSWallTargets), R::ReadWriteAs<R::UniformTableRows>(field));
        }
        else
        {
            auto &flowField = state.PhysicalField(flow.physicalField).Owned();
            auto &ransField = state.PhysicalField(rans.physicalField).Owned();
            R::SubmitArrays(engine, stream, [parameters](R::ExecutionContext context, auto selected, auto flow, auto rans)
                            {
                                if (context.device == R::Device::Host())
                                    for (index i = 0; i < selected.RowCount(); ++i)
                                        FiniteVolumeDetail::ProjectRANSWallTarget(selected(i, 0), parameters, flow, rans);
#ifdef DNDS_USE_CUDA
                                else
                                    CUDA::ApplyRANSWallFunction(context, selected, flow, rans, parameters);
#endif
                            },
                            R::ReadAs<R::FixedRows<1>>(_data->preparedRANSWallTargets), R::ReadAs<R::UniformTableRows>(flowField), R::ReadWriteAs<R::UniformTableRows>(ransField));
        }
    }
    AdmissibilityPolicy FiniteVolume::PrepareAdmissibility(
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        DNDS_check_throw_info(
            _data->equation.HasMixture() == bool(workers),
            "equation admissibility needs exactly its mixture worker pool");
        std::optional<AdmissibilityPolicy> result;
        Metrics().Communication()->LocalStage([&]
                                              { result.emplace(
                                                    _data->equation, _data->settings.numerics.densityFloor,
                                                    _data->settings.numerics.temperatureFloor,
                                                    _data->settings.numerics.sensibleEnergyFloor,
                                                    _data->settings.numerics.pressureFloor,
                                                    _data->equation.HasRANS()
                                                        ? ResolveRANSStatePolicy(
                                                              _data->equation,
                                                              _data->settings.numerics.ransState)
                                                        : RANSStateView{},
                                                    workers ? workers->Acquire()
                                                            : Physics::Chemistry::ChemicalWorkerPool::Lease{}); });
        return std::move(*result);
    }
    const ThermalBounds &FiniteVolume::ThermalConstraints() const
    {
        return _data->FixedFlowThermalBounds();
    }
    bool FiniteVolume::Admissible(const EquationDofs &state) const
    {
        DNDS_check_throw_info(
            _data->defaultAdmissibility,
            "mixture finite-volume admissibility needs an explicitly prepared policy");
        return Admissible(state, *_data->defaultAdmissibility);
    }
    bool FiniteVolume::Admissible(
        const EquationDofs &state,
        const AdmissibilityPolicy &policy) const
    {
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(
            policy.PropertyKey() == _data->equation.PropertyKey(),
            "admissibility policy belongs to another equation material");
        const auto bounds = policy.View();
        DNDS_check_throw_info(
            bounds.thermal.components == state.ComponentNumber(),
            "admissibility policy and equation state widths differ");
        int valid = 1;
        Metrics().Communication()->LocalStage([&]
                                              {
            DNDS_check_throw_info(state.Device() == Device() && state.Space().Same(Metrics().Space()),
                                  "finite-volume admissibility state placement or row space differs");
            // Synchronous public convenience, sharing the same resident
            // acceptance operator as Domain. Only its scalar status crosses
            // to the controller; no device field is downloaded for CPU physics.
            Runtime::EagerEngine engine;
            Runtime::ExecutionStream stream;
            if (Device() == Runtime::Device::Host()) stream = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
            else stream = engine.CreateStream(std::make_shared<Runtime::CUDALauncher>(Device().ordinal));
#else
            else DNDS_check_throw_info(false, "CUDA admissibility is not compiled");
#endif
            MeanStateCheck check(Metrics(), policy, stream.Context());
            valid = bool(check.Evaluate(engine, stream, state)); });
        valid = Reductions().Value<R::Reduction::Min>(valid);
        return valid;
    }
}
