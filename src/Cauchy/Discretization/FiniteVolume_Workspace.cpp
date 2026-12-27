#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FieldAllocationName.hpp"
#include "Cauchy/Discretization/FiniteVolumeAuxiliaryInternal.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Discretization/ViscousReconstruction.hpp"
#include "Cauchy/Physics/CompactGradientCharacteristics.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    bool SpatialPreparation::UsesMeanGradientHalo(const FiniteVolume &plan)
    {
        const auto &equation = plan.Equation();
        return plan._data->fluxPolicy.UsesDESDissipation() ||
               (equation.HasRANS() && equation.RANS().ComponentNumber() == 2);
    }

    namespace
    {
        /// Visit the same P1 roles in the same order for declaration and
        /// attachment. Raw and limited arrays can alias, but their consumers
        /// use different channels at distinct points in the spatial schedule.
        template <class Visitor>
        void VisitDirectGradientHalos(FiniteVolume::Workspace &work, Visitor &&visit)
        {
            if (!work.prepareP1)
                return;
            const auto &settings = work.owner->settings;
            const auto &n = settings.numerics;
            const bool limited = n.P1Limiter() != "none" || settings.PreparedP1Positivity();
            const index flow = work.limitedVR ? work.boundary.LocateBlock("flow").physicalField : -1;
            for (index i = 0; i < work.physicalFieldNumber; ++i)
            {
                if (limited && (n.P1UsesWBAP() || (i == flow && n.limitedVR.weakAlphaMax > 0)))
                    visit(*work.fields[i].gradient, "cauchy-direct-gradient-input", work.directGradientInputHalo);
                if (work.nativeDirectGradient || i == flow)
                    visit(work.directGradients[i], "cauchy-direct-gradient", work.directGradientHalo);
                if (work.nativeDirectGradient && !work.directViscousGradients.empty())
                    visit(work.directViscousGradients[i], "cauchy-direct-unlimited-viscous-gradient", work.directViscousGradientHalo);
            }
        }
    }

    std::vector<FiniteVolume::Workspace::Field> FiniteVolume::Workspace::BuildFields(const Data &data, const EquationDofs &state, bool meanOnly)
    {
        std::vector<Field> result;
        result.reserve(size_t(state.PhysicalFieldNumber()));
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const auto &physical = state.PhysicalField(iField);
            std::vector<index> vectors;
            for (index iBlock = 0; iBlock < state.BlockNumber(); ++iBlock)
            {
                const auto location = state.LocateBlock(iBlock);
                if (location.physicalField == iField)
                    for (const auto first : state.Schema().blocks[iBlock].vectorStarts)
                        vectors.push_back(location.firstComponent + first);
            }
            std::sort(vectors.begin(), vectors.end());
            Field field;
            field.vectorStarts = vectors;
            field.boundaryValues = R::Array<real>(R::RowLayout::Dense(
                                                      data.BoundaryValueRows(), index(physical.Width())),
                                                  data.metrics.Device());
            if (data.reconstruction)
            {
                field.reconstruction.emplace(data.reconstruction->BuildWorkspace(
                    index(physical.Width()),
                    FiniteVolumeDetail::FieldLayout(
                        physical.Owned().Layout(), data.metrics.NumCell(),
                        index(physical.Width()) * data.reconstruction->NRecDOF()),
                    vectors));
                const auto name = "Cauchy/reconstruction/workspace/" + state.Fields().Name(iField);
                field.reconstruction->temporary.Owned().SetName(name + "/temporary/owned", DNDS_ALLOCATION_SITE());
                field.reconstruction->temporary.Ghost().SetName(name + "/temporary/ghost", DNDS_ALLOCATION_SITE());
                field.reconstruction->scratch.SetName(name + "/scratch", DNDS_ALLOCATION_SITE());
                field.reconstructionBoundary.emplace(
                    data.reconstruction->BuildBoundaryValues(index(physical.Width())));
                field.boundaryValues = field.reconstructionBoundary->values;
                field.boundaryValues.SetName(name + "/boundaryValues", DNDS_ALLOCATION_SITE());
                Algebra::Fill(field.reconstruction->temporary, 0.);
                if (data.reconstructionAMG && !meanOnly)
                    field.reconstructionAMG = data.reconstructionAMG->BuildWorkspace(index(physical.Width()));
            }
            // A mean-only forecast suppresses face reconstruction, not the
            // physical derivatives in the RANS source. Keep those gradients
            // and their frozen boundary values in the P0 workspace as well.
            const auto &numerics = data.settings.numerics;
            const bool meanSource = data.equation.HasRANS() &&
                                    (meanOnly || numerics.reconstruction == "constant");
            if (meanSource || (!meanOnly && (numerics.reconstruction == "gradient" || numerics.ransP1Overlay || data.limitedVRGeometry)))
            {
                field.gradient.emplace(data.metrics.BuildField(
                    FiniteVolumeDetail::FieldLayout(physical.Owned().Layout(), data.metrics.NumCell(),
                                                    index(physical.Width()) * data.metrics.Dimension()),
                    data.metrics.Device()));
                const auto name = "Cauchy/gradient/mean/" + state.Fields().Name(iField);
                field.gradient->Owned().SetName(name + "/owned", DNDS_ALLOCATION_SITE());
                field.gradient->Ghost().SetName(name + "/ghost", DNDS_ALLOCATION_SITE());
            }
            if (field.gradient)
                field.gradientExecution.emplace(data.gradient.BuildWorkspace(index(physical.Width()), vectors,
                                                                             !meanOnly && numerics.P1UsesWBAP() &&
                                                                                 (numerics.reconstruction == "gradient" || numerics.ransP1Overlay || data.limitedVRGeometry)));
            result.push_back(std::move(field));
        }
        return result;
    }
    void FiniteVolume::Workspace::BuildSourceSampling()
    {
        if (!owner->quadrature.constitutive)
            return;
        if (!meanOnly && owner->quadrature.volumeSampling)
            sourceSampling = &*owner->quadrature.volumeSampling;
    }
    EquationDofs FiniteVolume::Workspace::BindBoundary(const EquationDofs &state, const std::vector<Field> &fields, index rows)
    {
        const Algebra::DofSpace space(size_t(rows), 0, "equation boundary quadrature");
        Algebra::DofBundle bundle(space);
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            bundle.Add(state.Fields().Name(iField), CFV::FVField(space, fields[iField].boundaryValues,
                                                                 R::Array<real>(R::RowLayout::Dense(0, state.PhysicalField(iField).Width()), state.Device())));
        return FiniteVolumeDetail::BindFieldSchema(state, std::move(bundle), 1);
    }
    FiniteVolume::Workspace::Workspace(std::shared_ptr<const Data> data, EquationDofs &state,
                                       std::optional<Physics::Chemistry::ChemicalWorkerPool> pool, bool meanTrial, bool capture)
        : owner(std::move(data)), meanOnly(meanTrial), captureBoundaryFlux(capture), componentNumber(state.ComponentNumber()), physicalFieldNumber(state.PhysicalFieldNumber()),
          fields(BuildFields(*owner, state, meanOnly)),
          boundary(BindBoundary(state, fields, owner->BoundaryValueRows())),
          thermal(owner->equation, owner->settings.numerics.densityFloor, owner->settings.numerics.temperatureFloor,
                  owner->settings.numerics.sensibleEnergyFloor, owner->settings.numerics.pressureFloor,
                  pool ? pool->Acquire() : Physics::Chemistry::ChemicalWorkerPool::Lease{}),
          diagnostics(owner->zoneIds),
          workers(std::move(pool)),
          boundaryMomentumFlux(R::RowLayout::Dense(owner->BoundaryValueRows(), 3), owner->metrics.Device()),
          faceFlux(R::RowLayout::Dense(owner->stencil.stencilFaces.RowCount(), state.ComponentNumber()), owner->metrics.Device()),
          chemical(owner->settings.equation.source == "chemical")
    {
        index first = 0;
        std::vector<index> blockOffsets, vectorOffsets;
        std::vector<index> physicalFields(size_t(state.ComponentNumber()), -1),
            physicalComponents(size_t(state.ComponentNumber()), -1);
        for (const auto &block : state.Schema().blocks)
        {
            blockOffsets.push_back(first);
            const auto location = state.LocateBlock(index(blockOffsets.size() - 1));
            for (index j = 0; j < location.componentNumber; ++j)
            {
                physicalFields[size_t(first + j)] = location.physicalField;
                physicalComponents[size_t(first + j)] = location.firstComponent + j;
            }
            if (block.name == "flow")
                flowFirst = first;
            if (block.name == "species")
                speciesFirst = first;
            if (block.name == "rans")
                ransFirst = first;
            for (const auto vector : block.vectorStarts)
                vectorOffsets.push_back(first + vector);
            first += index(block.components.size());
        }
        logicalFirst = R::MetadataBuffer<index>(blockOffsets);
        vectorStarts = R::MetadataBuffer<index>(vectorOffsets);
        logicalField = R::MetadataBuffer<index>(physicalFields);
        logicalComponent = R::MetadataBuffer<index>(physicalComponents);
        if (!meanOnly && owner->settings.numerics.positivity)
        {
            if (owner->settings.numerics.reconstruction == "variational")
            {
                // Modal PP owns bounded point scratch and compact decisions.
                // It borrows the supplied coefficient fields at submission;
                // no dormant coefficient prototype or halo binding is needed.
                positivity = std::make_shared<PositivityWorkspace>(owner, state, workers);
            }
            // Conservative explicit flux blending is currently the
            // established pure-flow policy. Extended RANS/species stages
            // reject and retry their raw update instead of constructing a
            // false independently blended scalar system.
            if (!owner->equation.HasMixture() && !owner->equation.HasRANS() &&
                state.ComponentNumber() == 5 && state.PhysicalFieldNumber() == 1)
            {
                lowOrderResidual.emplace(EquationDofOperations::NewVector(state));
                FiniteVolumeDetail::NameField(lowOrderResidual->PhysicalField(0), "Cauchy/workspace/lowOrderResidual/flow", DNDS_ALLOCATION_SITE());
                lowOrderFaceFlux.emplace(R::RowLayout::Dense(owner->stencil.stencilFaces.RowCount(), state.ComponentNumber()), owner->metrics.Device());
            }
        }
        if (!meanOnly && owner->limitedVRGeometry)
        {
            const auto flow = state.LocateBlock("flow");
            DNDS_check_throw_info(!owner->equation.HasMixture() && flow.componentNumber == 5,
                                  "LVR requires a five-component perfect-gas flow block");
            limitedVR = std::make_unique<LimitedVRWorkspace>(*owner, state);
        }
        const auto &numerics = owner->settings.numerics;
        const auto &p1Limiter = numerics.P1Limiter();
        nativeDirectGradient = !meanOnly && numerics.reconstruction == "gradient";
        prepareP1 = nativeDirectGradient || bool(limitedVR) || (!meanOnly && numerics.ransP1Overlay);
        if (prepareP1)
        {
            // These are CPU row-local temporaries. CUDA leaves use local
            // fixed-width values and per-cell result/status arrays instead.
            if (owner->metrics.Device() == R::Device::Host())
            {
                cpuGradientWorkers = OMP::DistributedThreads();
                directLimiterScratch = R::Array<real>(R::RowLayout::Dense(6 * cpuGradientWorkers, componentNumber));
                if (owner->settings.PreparedP1Positivity())
                    directPPSamples = R::Array<real>(R::RowLayout::Dense(owner->maximumGradientPoints * cpuGradientWorkers, componentNumber));
            }
        }
        const bool modalWBAP = numerics.reconstruction == "variational" && numerics.limiter == "WBAP";
        const bool gradientWBAP = prepareP1 && numerics.P1UsesWBAP();
        if (!meanOnly && (modalWBAP || gradientWBAP) && numerics.characteristicLimiter)
        {
            const auto flow = state.LocateBlock("flow");
            DNDS_check_throw_info(flow.componentNumber == 5, "characteristic limiter requires one five-component flow block");
            flowCharacteristicField = flow.physicalField;
            const bool compact = gradientWBAP &&
                                 (numerics.gradientCharacteristics == GradientCharacteristics::MatrixFree ||
                                  (numerics.gradientCharacteristics == GradientCharacteristics::Auto &&
                                   !owner->equation.HasMixture() && !owner->equation.IsACM()));
            if (compact)
            {
                DNDS_check_throw_info(!owner->equation.HasMixture() && !owner->equation.IsACM(),
                                      "matrixFree gradient WBAP requires perfect-gas flow5");
                inlineGradientCharacteristics = owner->metrics.Device().space == R::MemorySpace::CUDA;
                if (!inlineGradientCharacteristics)
                {
                    gradientFlowCompact.emplace(R::RowLayout::Dense(owner->metrics.NumFaceProc(), CompactGradientCharacteristics::Width), owner->metrics.Device());
                    gradientFlowCompact->SetName("Cauchy/gradient/compactCharacteristics", DNDS_ALLOCATION_SITE());
                }
            }
            if (modalWBAP && gradientWBAP && !compact)
                std::tie(flowCharacteristic, gradientFlowCharacteristic) =
                    owner->gradient.BuildSharedQueuedFaceTransforms(*owner->reconstruction, flow.firstComponent, 5);
            else if (modalWBAP)
                flowCharacteristic.emplace(owner->reconstruction->BuildQueuedFaceTransform(flow.firstComponent, 5));
            else if (!compact)
                gradientFlowCharacteristic.emplace(owner->gradient.BuildQueuedFaceTransform(flow.firstComponent, 5));
        }
        if (numerics.reconstruction != "variational" || (meanOnly && owner->equation.HasRANS()) || prepareP1)
        {
            for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            {
                if (owner->settings.numerics.reconstruction == "constant" &&
                    !fields[iField].gradient)
                    continue;
                if (prepareP1)
                {
                    DNDS_check_throw_info(fields[iField].gradient,
                                          "explicit P1 has no prepared physical-gradient publication");
                    if (p1Limiter == "none" && !owner->settings.PreparedP1Positivity())
                        directGradients.push_back(*fields[iField].gradient);
                    else
                    {
                        directGradients.push_back(owner->metrics.BuildField(
                            FiniteVolumeDetail::FieldLayout(state.PhysicalField(iField).Owned().Layout(),
                                                            owner->metrics.NumCell(),
                                                            state.PhysicalField(iField).Width() * owner->metrics.Dimension()),
                            owner->metrics.Device()));
                        FiniteVolumeDetail::NameField(directGradients.back(), "Cauchy/gradient/limited/" + state.Fields().Name(iField), DNDS_ALLOCATION_SITE());
                    }
                    if (nativeDirectGradient && owner->equation.Viscous() &&
                        FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings))
                        directViscousGradients.push_back(*fields[iField].gradient);
                }
                else if ((meanOnly || owner->settings.numerics.reconstruction == "constant") && fields[iField].gradient)
                    // P0/mean-only RANS sources use this same unlimited
                    // physical gradient. No limiter writes a second version,
                    // so retain the field instead of allocating/copying it.
                    directGradients.push_back(*fields[iField].gradient);
                else
                {
                    directGradients.push_back(owner->metrics.BuildField(
                        FiniteVolumeDetail::FieldLayout(state.PhysicalField(iField).Owned().Layout(), owner->metrics.NumCell(),
                                                        state.PhysicalField(iField).Width() * owner->metrics.Dimension()),
                        owner->metrics.Device()));
                    FiniteVolumeDetail::NameField(directGradients.back(), "Cauchy/gradient/direct/" + state.Fields().Name(iField), DNDS_ALLOCATION_SITE());
                }
                if (!meanOnly && !prepareP1 && owner->reconstruction &&
                    owner->equation.Viscous() && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(owner->settings))
                {
                    directViscousGradients.push_back(owner->metrics.BuildField(
                        FiniteVolumeDetail::FieldLayout(state.PhysicalField(iField).Owned().Layout(), owner->metrics.NumCell(),
                                                        state.PhysicalField(iField).Width() * owner->metrics.Dimension()),
                        owner->metrics.Device()));
                    FiniteVolumeDetail::NameField(directViscousGradients.back(), "Cauchy/gradient/viscous/" + state.Fields().Name(iField), DNDS_ALLOCATION_SITE());
                }
            }
        }
        if (!meanOnly && owner->equation.Viscous() && owner->settings.numerics.viscousGradient == "primitive")
        {
            DNDS_check_throw_info(!owner->equation.HasMixture() && !owner->equation.HasRANS() &&
                                      state.ComponentNumber() == 5 && state.PhysicalFieldNumber() == 1,
                                  "primitive viscosity requires one perfect-gas flow5 field");
            primitive.emplace(owner->metrics.BuildField(5));
            primitiveGradient.emplace(owner->metrics.BuildField(5 * owner->metrics.Dimension()));
            primitiveBoundary.emplace(owner->gradient.BuildBoundaryValues(5));
            FiniteVolumeDetail::NameField(*primitive, "Cauchy/gradient/primitiveState", DNDS_ALLOCATION_SITE());
            FiniteVolumeDetail::NameField(*primitiveGradient, "Cauchy/gradient/primitiveGradient", DNDS_ALLOCATION_SITE());
            primitiveBoundary->SetName("Cauchy/gradient/primitiveBoundary", DNDS_ALLOCATION_SITE());
            primitiveGradientExecution.emplace(owner->gradient.BuildWorkspace(5, {1}));
        }
        // SST and DES may need a gradient exchange even when no P1 field
        // exists. Allocate it before the controller enumerates any routes.
        const FiniteVolume plan(owner);
        if (SpatialPreparation::UsesMeanGradientHalo(plan) ||
            std::any_of(fields.begin(), fields.end(), [](const auto &field)
                        { return bool(field.gradient); }))
            plan.EnsureMeanGradientWorkspace(state, *this);
        BuildSourceSampling();
        BuildPreparationStatus();
        BuildCharacteristicStorage();
        BuildDeviceFlux();
        boundaryMomentumFlux.SetName("Cauchy/workspace/boundaryMomentumFlux", DNDS_ALLOCATION_SITE());
        faceFlux.SetName("Cauchy/workspace/faceFlux", DNDS_ALLOCATION_SITE());
        if (lowOrderFaceFlux)
            lowOrderFaceFlux->SetName("Cauchy/workspace/lowOrderFaceFlux", DNDS_ALLOCATION_SITE());
        if (nativeDirectGradient || ransFirst >= 0)
            directGradientPublications.resize(directGradients.size());
    }
    void SpatialPreparation::CollectWorkspaceHalos(const FiniteVolume &plan, FiniteVolume::Workspace &work,
                                                   std::vector<Halo> &slots)
    {
        if (work.limitedVR)
        {
            slots.push_back({plan, work.limitedVR->branches});
            slots.push_back({plan, work.limitedVR->seeds});
            slots.push_back({plan, work.limitedVR->temporary});
        }
        VisitDirectGradientHalos(work, [&](CFV::FVField &field, const char *channel, auto &)
                                 { slots.push_back({plan, field, channel}); });
        if (work.primitiveGradient)
            slots.push_back({plan, *work.primitiveGradient, "cauchy-primitive-gradient"});
        if (UsesMeanGradientHalo(plan))
            for (auto &field : work.meanGradients->fields)
                slots.push_back({plan, field});
    }

    void SpatialPreparation::InstallWorkspaceHalos(FiniteVolume::Workspace &work,
                                                   std::vector<R::TransferBinding> bindings)
    {
        size_t cursor = 0;
        const auto take = [&]
        {
            DNDS_check_throw_info(cursor < bindings.size(), "missing spatial workspace binding");
            return std::move(bindings[cursor++]);
        };
        if (work.limitedVR)
            work.limiterRoutes.emplace(FiniteVolume::Workspace::LimiterRoutes{take(), take(), take()});
        VisitDirectGradientHalos(work, [&](CFV::FVField &, const char *, auto &destination)
                                 { destination.push_back(take()); });
        if (work.primitiveGradient)
            work.primitiveGradientHalo.emplace(take());
        if (UsesMeanGradientHalo(FiniteVolume(work.owner)))
            for (size_t i = 0; i < work.meanGradients->fields.size(); ++i)
                work.meanGradients->_data->gradientHalo.push_back(take());
        DNDS_check_throw_info(cursor == bindings.size(), "unexpected spatial workspace binding");
    }
}
