#include "SpatialPreparation.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "ImmersedColumns.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Algebra/DofHalo.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/ViscousFlux.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using namespace EquationFVDetail;
    void FiniteVolume::InitializeConstant(EquationDofs &state, const FlowState &primitive,
                                          const std::map<std::string, real> &massFractions, real temperature,
                                          std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                          const std::map<std::string, real> &ransConservative) const
    {
        Metrics().Communication()->LocalStage([&]
                                              { InitializeConstantLocal(state, primitive, massFractions, temperature, std::move(workers), ransConservative); });
    }
    void FiniteVolume::InitializeConstantLocal(EquationDofs &state, const FlowState &primitive,
                                               const std::map<std::string, real> &massFractions, real temperature,
                                               std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                               const std::map<std::string, real> &ransConservative) const
    {
        Metrics().Validate();
        state.RequireSchema(_data->equation.Schema());
        _data->equation.ResolveKernelProfile(state.Device());
        const auto rans = ResolveRANSValues(_data->equation, ransConservative);
        DNDS_check_throw_info(state.Space().Same(Metrics().Space()) && _data->equation.HasMixture() == bool(workers),
                              "equation initialization row space/worker profile differs");
        auto fractions = _data->equation.IndependentMassFractions(massFractions);
        for (auto &value : fractions)
            value *= primitive[0];
        const auto value = [&]
        {
            auto evaluator = _data->equation.MakePointEvaluator(workers ? workers->Acquire() : Physics::Chemistry::ChemicalWorkerPool::Lease{}, {});
            return _data->motion.At(0).LocalState(evaluator.FromPrimitive(primitive, {fractions.data(), int(fractions.size())}, temperature));
        }();
        if (Metrics().IsCartesian())
        {
            // Release the EOS worker before preparing bounds. The policy
            // reads all logical components, including turbulence and Ns-1.
            std::vector<real> row(value.begin(), value.end());
            if (_data->equation.HasRANS())
                row.insert(row.end(), rans.begin(), rans.begin() + _data->equation.RANS().ComponentNumber());
            row.insert(row.end(), fractions.begin(), fractions.end());
            DNDS_check_throw_info(index(row.size()) == state.ComponentNumber() && PrepareAdmissibility(workers).View().Admissible(row),
                                  "Cartesian initialization baseline is inadmissible");
        }
        // Resolve/validate EOS input before obtaining any state writer.
        auto output = state.WriteOwned();
        const auto flow = output.Block("flow");
        CPU::FillConstantRows(flow, {value.data(), index(value.size())});
        if (!fractions.empty())
        {
            const auto species = output.Block("species");
            CPU::FillConstantRows(species, {fractions.data(), index(fractions.size())});
        }
        if (_data->equation.HasRANS())
        {
            const auto scalars = output.Block("rans");
            CPU::FillConstantRows(scalars, {rans.data(), scalars.ComponentNumber()});
        }
    }

    std::shared_ptr<FiniteVolume::Workspace> FiniteVolume::BuildWorkspace(EquationDofs &state,
                                                                          std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                                                          WorkspaceOptions options) const
    {
        using P = SpatialPreparation;
        auto slots = P::Prepare(MPIInfo(Metrics().Communicator()), {P::Input{*this, state, std::move(workers), options}}, P::Parts::Workspace);
        P::BindStandaloneNorm(*slots.front().workspace);
        return std::move(slots.front().workspace);
    }
    std::shared_ptr<FiniteVolume::ReconstructionState> FiniteVolume::BuildReconstructionState(EquationDofs &state) const
    {
        auto slots = SpatialPreparation::Reconstruct(MPIInfo(Metrics().Communicator()), {SpatialPreparation::Reconstruction{*this, state}});
        return std::move(slots.front());
    }
    std::shared_ptr<FiniteVolume::MeanWorkspace> FiniteVolume::BuildMeanWorkspace(EquationDofs &state,
                                                                                  std::optional<Physics::Chemistry::ChemicalWorkerPool> workers) const
    {
        auto slots = SpatialPreparation::BuildMeanWorkspaces(MPIInfo(Metrics().Communicator()), {SpatialPreparation::Input{*this, state, std::move(workers)}});
        return std::move(slots.front());
    }

    std::string SpatialPreparation::WorkspaceControls(const Input &input, bool meanOnly)
    {
        using RHSKernelPolicy = FiniteVolume::RHSKernelPolicy;
        const auto &_data = input.plan._data;
        const auto &options = input.options;
        const auto &workers = input.workers;
        auto &state = input.state;
        const auto &n = _data->settings.numerics;
        // Resolve an operator-local fixed-width leaf without changing the one
        // EquationDofs workspace or outer schedule. Unsupported layouts and
        // physics retain the generic equation kernel.
        const bool flow5Profile = !_data->equation.HasMixture() && !_data->equation.HasRANS() &&
                                  state.ComponentNumber() == 5 && state.PhysicalFieldNumber() == 1;
        std::string operationControls;

        if (state.Device() == R::Device::Host())
            _data->equation.ResolveKernelProfile(state.Device());
        else
        {
            // Placement/workspace construction does not enable the full
            // solver backend. Each queued operator resolves its own leaf;
            // Execute keeps its capability gate until all paths are wired.
            if (!_data->equation.IsACM())
                PerfectGasSpatialParameters::FromEquation(_data->equation, input.plan.Metrics().Dimension()).Validate(int(state.ComponentNumber()));
            const auto &field = state.CoupledField();
            DNDS_check_throw_info(field.Owned().Layout().Kind() == R::RowLayoutKind::Table &&
                                      field.Ghost().Layout().Kind() == R::RowLayoutKind::Table,
                                  "CUDA FV workspace requires combined AoS state");
        }
        DNDS_check_throw_info(state.Space().Same(input.plan.Metrics().Space()) && state.Device() == input.plan.Device(),
                              "equation FV state belongs to another row space or device");
        DNDS_check_throw_info(options.rhsKernel != RHSKernelPolicy::FixedFlow5 || flow5Profile,
                              "fixed flow5 RHS kernel requires one perfect-gas flow5 physical field");
        DNDS_check_throw_info((n.reconstruction == "constant" || n.reconstruction == "gradient" || n.reconstruction == "variational") &&
                                  n.reconstructionIterations >= 0 && n.reconstructionResidualCheckInterval > 0,
                              "invalid equation reconstruction controls");
        DNDS_check_throw_info(!n.reconstructionSolver.UsesAMG() || _data->reconstructionAMG,
                              "AMG reconstruction requires an explicit CUDA placement and available single-device provider");
        DNDS_check_throw_info(!_data->equation.HasMixture() || _data->fluxPolicy.rusanov,
                              "extended EOS or stencil flux needs an explicit preparation provider");
        DNDS_check_throw_info(NumericsSettings::IsP1Limiter(n.limiter) || n.limiter == "LVR",
                              "requested extended FV flux/PP/limiter profile is not connected yet");
        DNDS_check_throw_info(!n.positivity || n.positivityReconstruction != "Segment" || flow5Profile,
                              "Segment reconstruction PP is available only for one perfect-gas flow5 field");
        DNDS_check_throw_info(!_data->equation.Viscous() || n.viscousGradient == "polynomial" || flow5Profile,
                              "extended viscosity requires the conservative polynomial gradient");
        DNDS_check_throw_info(_data->settings.equation.source == "none" ||
                                  (_data->settings.equation.source == "chemical" && _data->equation.HasMixture()),
                              "unavailable equation volume source");
        _data->boundary.ValidateEquationProducers(_data->boundaryZones);
        if (_data->equation.HasMixture())
        {
            DNDS_check_throw_info(workers, "mixture FV requires explicit chemistry workers");
            auto checked = _data->equation.MakePointEvaluator(workers->Acquire(), {});
        }
        else
            DNDS_check_throw_info(!workers, "perfect-gas FV does not require chemistry workers");
        operationControls = Json{{"meanOnly", meanOnly}, {"device", int(state.Device().space)}, {"fittedColumns", bool(_data->wallTables)}, {"immersedColumns", bool(_data->immersedColumns)}, {"observeSpatialResidual", options.observeSpatialResidual}, {"rhsKernel", int(options.rhsKernel)}, {"boundaryFlux", options.captureBoundaryFlux}, {"numerics", _data->settings.numerics}, {"equation", _data->settings.equation}, {"bodyForcing", _data->settings.bodyForcing}, {"motion", _data->settings.motion}, {"boundaries", _data->settings.boundaries}, {"overlap", _data->settings.execution.overlap}, {"collectiveChecks", _data->settings.implicit.collectiveChecks}, {"properties", _data->equation.PropertyKey().parameters}, {"rans", _data->equation.HasRANS() ? Json(_data->equation.RANS().Settings()) : Json()}}.dump();

        return operationControls;
    }

    std::vector<std::vector<R::TransferBinding>> SpatialPreparation::BindHalos(
        const MPIInfo &control, const std::vector<std::vector<Halo>> &slots)
    {
        return CompileHalos(control, slots, {});
    }

    std::vector<std::vector<R::TransferBinding>> SpatialPreparation::CompileHalos(
        const MPIInfo &control, const std::vector<std::vector<Halo>> &slots, std::optional<WallSetup> walls)
    {
        R::FixedBindingBatch::Requests requests;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(slots.size());
            for (size_t k = 0; k < slots.size(); ++k)
            {
                for (const auto &halo : slots[k])
                {
                    DNDS_check_throw_info(!halo.channel.empty(), "empty spatial halo channel");
                    const auto &metrics = halo.plan.Metrics();
                    metrics.ValidateField(halo.field, halo.field.Width());
                    auto options = halo.plan._data->HaloTransferOptions(halo.channel);
                    const auto transport = options.provider ? R::TransferTransport::DevicePacked : R::TransferTransport::Direct;
                    requests[k].emplace_back(metrics.HaloRoute(), halo.field.Owned(), halo.field.Ghost(), transport, std::move(options));
                }
                if (!walls || !walls->inputs.at(k)) continue;
                const auto &input = *walls->inputs.at(k);
                auto &result = walls->results.at(k);
                const auto &work = result.workspace;
                const auto &data = *input.plan._data;
                if (work && work->meanOnly) continue;
                if (data.immersedColumns)
                {
                    const auto &plan = *data.immersedColumns;
                    const auto &mean = input.state.PhysicalField(0).Owned();
                    const auto transport = mean.GetDevice() == R::Device::Host()
                                               ? R::TransferTransport::Direct : R::TransferTransport::DevicePacked;
                    // Even a detached midpoint or observation state must
                    // pull from its own means when it borrows a workspace.
                    if (result.reconstruction && !plan.sampling.polynomial)
                    {
                        auto &stage = result.reconstruction->stationMeans.emplace();
                        stage.samples = R::Array<real>(R::RowLayout::Dense(plan.route.DestinationRows(), 5), mean.GetDevice());
                        stage.samples.SetName("Cauchy/WallModel/IBM/donorMeans", DNDS_ALLOCATION_SITE());
                        requests[k].emplace_back(plan.route, mean, stage.samples, transport,
                                                 data.HaloTransferOptions("immersed-stations"));
                    }
                    if (!work) continue;
                    // LVR provides its target before modal differentiation.
                    // Direct P1 follows the viscous gradient selection.
                    const auto &fields = work->nativeDirectGradient && !work->directViscousGradients.empty()
                                            ? work->directViscousGradients : work->directGradients;
                    OptionalRef<const R::Array<real>> gradient;
                    if (data.immersedColumns->controls.NeedsShortColumn())
                    {
                        DNDS_check_throw_info(work->prepareP1 && fields.size() == 1,
                                              "mixed immersed columns require direct P1 or the LVR target gradient");
                        gradient.Emplace(fields.front().Owned());
                    }
                    work->immersedColumns = std::make_shared<ImmersedColumnWorkspace>(
                        plan, data.equation.Gas(), mean, *data.shiftedWallSites, gradient, bool(input.accepted));
                    const auto &local = work->immersedColumns->local;
                    if (plan.sampling.polynomial)
                        requests[k].emplace_back(plan.route, local.packed, local.polynomialSamples, transport,
                                                 data.HaloTransferOptions("immersed-stations"));
                    if (gradient)
                        requests[k].emplace_back(plan.route, *gradient, local.gradients, transport,
                                                 data.HaloTransferOptions("immersed-stations-gradients"));
                    if (plan.projection.route)
                        requests[k].emplace_back(*plan.projection.route, local.values, local.ghostValues, transport,
                                                 data.HaloTransferOptions("immersed-stations-wall-results"));
                    if (const auto &observation = work->immersedColumns->observation)
                    {
                        input.state.RequireCompatible(*input.accepted);
                        const auto &stage = result.reconstruction->stationMeans.value();
                        requests[k].emplace_back(plan.route, input.accepted->PhysicalField(0).Owned(), stage.samples,
                                                 transport, data.HaloTransferOptions("immersed-accepted"));
                        if (plan.projection.route)
                            requests[k].emplace_back(*plan.projection.route, observation->fields.values,
                                                     observation->fields.ghostValues, transport,
                                                     data.HaloTransferOptions("immersed-observation-results"));
                    }
                    continue;
                }
                if (!work || !data.wallTables) continue;
                // The station route has its own row order but shares the
                // admitted mesh namespace. Every member contributes a field,
                // including ranks without donor tasks or receiving wall rows.
                const auto &route = data.wallTables->route;
                DNDS_check_throw_info(route && route->Valid() && route->Context()->SharesResource(*data.metrics.Communication()),
                                      "wall station route differs from the admitted FV namespace");
                const auto buffers = work->PrepareWallBuffers();
                if (MPIInfo(data.metrics.Communicator()).size == 1) continue;
                const auto transport = data.metrics.Device() == R::Device::Host()
                                           ? R::TransferTransport::HostPacked : R::TransferTransport::DevicePacked;
                requests[k].emplace_back(*route, buffers.send, buffers.receive, transport, data.HaloTransferOptions("wall-column-payload"));
            } }, "invalid spatial field or wall station buffers on another rank");
        return R::FixedBindingBatch::Prepare(control, requests);
    }

    std::vector<SpatialPreparation::Result> SpatialPreparation::Build(
        const MPIInfo &control, const std::vector<std::optional<Input>> &inputs)
    {
        return Prepare(control, inputs, Parts::Full);
    }
    std::vector<std::shared_ptr<FiniteVolume::MeanWorkspace>> SpatialPreparation::BuildMeanWorkspaces(
        const MPIInfo &control, const std::vector<std::optional<Input>> &inputs)
    {
        auto slots = Prepare(control, inputs, Parts::Mean);
        std::vector<std::shared_ptr<FiniteVolume::MeanWorkspace>> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            for(size_t k=0;k<slots.size();++k)
                if(inputs[k])
                    result[k]=std::make_shared<FiniteVolume::MeanWorkspace>(
                        FiniteVolume::MeanWorkspace{std::move(slots[k].reconstruction),std::move(slots[k].workspace)}); });
        return result;
    }
    std::vector<std::shared_ptr<FiniteVolume::ReconstructionState>> SpatialPreparation::Reconstruct(
        const MPIInfo &control, const std::vector<std::optional<Reconstruction>> &slots)
    {
        std::vector<std::optional<Input>> inputs;
        std::vector<std::shared_ptr<FiniteVolume::ReconstructionState>> result;
        MPI::LocalStage(control, [&]
                        {
            inputs.resize(slots.size());
            result.resize(slots.size());
            for(size_t k=0;k<slots.size();++k)
                if(slots[k]) inputs[k].emplace(Input{slots[k]->plan,slots[k]->state}); });
        auto built = Prepare(control, inputs, Parts::Reconstruction);
        for (size_t k = 0; k < slots.size(); ++k)
            result[k] = std::move(built[k].reconstruction);
        return result;
    }

    std::vector<SpatialPreparation::Result> SpatialPreparation::Prepare(
        const MPIInfo &control, const std::vector<std::optional<Input>> &inputs, Parts parts)
    {
        using RHSKernelPolicy = FiniteVolume::RHSKernelPolicy;
        const bool meanOnly = parts == Parts::Mean;
        const bool withWorkspace = parts != Parts::Reconstruction;
        const bool withState = parts != Parts::Workspace;
        std::vector<MPI::GroupDescription> descriptions;
        std::vector<Result> results;
        std::vector<std::vector<Halo>> halos;
        std::vector<size_t> members;
        // A malformed standalone batch must fail before the first
        // slot-sized collective, even on a rank with no input slots.
        const int count = inputs.size() <= size_t(std::numeric_limits<int>::max() / 4) ? int(inputs.size()) : -1;
        std::array<int, 2> range{count, -count};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(range, control.comm);
        DNDS_check_throw_info(count >= 0 && range[0] == -range[1], "invalid or inconsistent spatial slot count");
        // Slot order is the admitted simulation order. Prove identical
        // operation controls before any conditional provider can be entered.
        MPI::LocalStage(control, [&]
                        {
            descriptions.resize(inputs.size());
            results.resize(inputs.size());
            halos.resize(inputs.size());
            for(size_t k=0;k<inputs.size();++k)
                if(const auto &selected=inputs[k])
                {
                    const auto &input=*selected;
                    const auto &plan=input.plan;
                    const auto &data=*plan._data;
                    auto &state=input.state;
                    state.RequireSchema(data.equation.Schema());
                    DNDS_check_throw_info(state.Space().Same(plan.Metrics().Space()) && state.Device()==plan.Device(),
                                          "spatial state belongs to another row space or device");
                    const MPIInfo group(plan.Metrics().Communicator());
                    const auto controls=withWorkspace ? WorkspaceControls(input,meanOnly) : std::string{};
                    const auto ranks=MPI::ControlRanks(group.comm,group.size,control.comm);
                    const bool stationMeans = data.immersedColumns && !data.immersedColumns->sampling.polynomial && !meanOnly;
                    descriptions[k]={group.size,group.rank==0,Json{ranks,int(parts),stationMeans,stationMeans && bool(input.accepted),
                                                                    EquationBindingDescriptor(state,controls)}.dump()};
                    members.push_back(k);
                } }, "invalid spatial setup on another rank");
        const auto canonical = MPI::PublishGroupDescriptions(control, descriptions);
        MPI::LocalStage(control, [&]
                        {
            for(auto k:members)
                DNDS_check_throw_info(descriptions[k].bytes==canonical[k],
                    "equation physical grouping/schema/operation controls differ across ranks"); }, "equation physical grouping/schema/operation controls differ across ranks");

        // Local allocations are stable until the entire binding batch has
        // succeeded. No pointer to an unfinished workspace escapes this scope.
        MPI::LocalStage(control, [&]
                        {
            for(auto k:members)
            {
                const auto &input=*inputs[k];
                const auto &plan=input.plan;
                auto &state=input.state;
                const auto &_data=plan._data;
                auto &fields=halos[k];
                if(withState)
                {
                    auto &rec=results[k].reconstruction;
                    rec=std::make_shared<FiniteVolume::ReconstructionState>(_data,state);
                    for(index f=0;f<state.PhysicalFieldNumber();++f)
                    {
                        fields.push_back({plan,state.PhysicalField(f),"cauchy-mean"});
                        if(rec->coefficients) fields.push_back({plan,rec->coefficients->PhysicalField(f),"cauchy-warm"});
                        if(rec->fluxCoefficients) fields.push_back({plan,rec->fluxCoefficients->PhysicalField(f),"cauchy-finalized"});
                    }
                }
                if(!withWorkspace) continue;
                const auto &n=_data->settings.numerics;
                const auto &options=input.options;
                auto &result=results[k].workspace;
                result=std::make_shared<FiniteVolume::Workspace>(_data,state,input.workers,meanOnly,options.captureBoundaryFlux);
                result->observeSpatialResidual=options.observeSpatialResidual;
        const bool flow5Profile = !_data->equation.HasMixture() && !_data->equation.HasRANS() &&
                                  state.ComponentNumber() == 5 && state.PhysicalFieldNumber() == 1;
        result->genericFluxOracle = options.rhsKernel == RHSKernelPolicy::Generic;
        const bool needsFixedFlow5 = (n.positivity && n.positivityReconstruction == "Segment") ||
                                     (_data->equation.Viscous() && n.viscousGradient != "polynomial");
        DNDS_check_throw_info(!_data->shiftedWallSites || options.rhsKernel != RHSKernelPolicy::FixedFlow5,
                              "immersed walls require the equation RHS operator");
        if (flow5Profile && !_data->shiftedWallSites && state.Device() == R::Device::Host() &&
            (options.rhsKernel == RHSKernelPolicy::FixedFlow5 ||
             (options.rhsKernel == RHSKernelPolicy::Auto && needsFixedFlow5)))
            result->fixedFlowRHS.emplace(plan.AcquireRHSOperator());
        auto request = plan.CompleteRHSAuxiliaryRequest({});
        request.meanThermodynamics = request.meanThermodynamics || request.cellWaveJump || request.cellPressureMinimum;
        if (request.meanThermodynamics || request.cellTurbulentViscosity)
            result->rhsAuxiliary.emplace(plan.BuildAuxiliaryValues(request));

                CollectWorkspaceHalos(plan,*result,fields);
                if(!meanOnly && _data->reconstruction && n.reconstructionTolerance>0)
                    result->PrepareReconstructionNorm();
            } }, "spatial allocation failed on another rank");
        auto bindings = CompileHalos(control, halos, WallSetup{inputs, results});
        MPI::LocalStage(control, [&]
                        {
            for(auto k:members)
            {
                auto &slot=bindings.at(k);
                auto &out=results[k];
                auto &state=inputs[k]->state;
                const auto &route=inputs[k]->plan.Metrics().HaloRoute();
                if (out.reconstruction && out.reconstruction->stationMeans)
                {
                    const auto first = halos[k].size();
                    out.reconstruction->stationMeans->pull.emplace(std::move(slot.at(first)));
                    slot.erase(slot.begin() + first);
                }
                if (out.workspace && out.workspace->immersedColumns)
                    out.workspace->immersedColumns->Install(slot, halos[k].size());
                else if (slot.size() > halos[k].size())
                {
                    DNDS_check_throw_info(out.workspace && slot.size() == halos[k].size() + 1,
                                          "unexpected spatial wall binding count");
                    out.workspace->wallBinding.emplace(std::move(slot.back()));
                    slot.pop_back();
                }
                size_t cursor=0;
                if(auto &rec=out.reconstruction)
                    for(index f=0;f<state.PhysicalFieldNumber();++f)
                    {
                        rec->meanHalo.emplace_back(Algebra::DofHalo<>::FromPrepared(
                            state.PhysicalField(f),route,std::move(slot.at(cursor++))));
                        if(rec->coefficients) rec->coefficientHalo.emplace_back(std::move(slot.at(cursor++)));
                        if(rec->fluxCoefficients) rec->fluxHalo.emplace_back(std::move(slot.at(cursor++)));
                    }
                slot.erase(slot.begin(),slot.begin()+cursor);
                if(out.workspace) InstallWorkspaceHalos(*out.workspace,std::move(slot));
                else DNDS_check_throw_info(slot.empty(),"spatial preparation left unclaimed halos");
            } }, "spatial binding installation failed on another rank");

        return results;
    }
}
