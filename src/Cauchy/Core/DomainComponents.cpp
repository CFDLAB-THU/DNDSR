#include "Cauchy/Core/DomainComponents.hpp"
#include "Cauchy/IO/BoundaryName.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Geometry/DomainGeometryAdmission.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "DNDS/Runtime/Communication/CollectiveValidation.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        DomainSettings SpatialSettings(const DomainSettings &settings,
                                       const TimeSettings &time)
        {
            time.ValidateSourceIntegration();
            auto result = settings;
            if (time.sourceSplitting == "strang" &&
                settings.equation.source == "chemical")
                result.equation.source = "none";
            return result;
        }
        R::RowLayout FlowLayout(const DomainSettings &settings,
                                index width = 5)
        {
            if (settings.execution.layout == "soa")
                return R::RowLayout::ColMajor(0, width);
            if (settings.execution.layout == "aosoa32")
                return R::RowLayout::TiledColMajor(0, width, 32);
            return R::RowLayout::Dense(0, width);
        }
        EquationDofs BuildState(
            const FiniteVolume &discrete, const EquationSystem &equation,
            const DomainSettings &settings,
            const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
            const std::vector<real> &initialConservative)
        {
            const auto &fv = discrete.Metrics();
            if (equation.IsACM() || equation.HasMixture() || equation.HasRANS())
            {
                const auto allocate = [&]
                {
                    if (settings.execution.fieldGrouping == "coupled")
                    {
                        index components = 0;
                        for (const auto &block : equation.Schema().blocks)
                            components += index(block.components.size());
                        return EquationDofs::Coupled(
                            equation.Schema(),
                            fv.BuildField(FlowLayout(settings, components)),
                            "equations");
                    }
                    Algebra::DofBundle fields(fv.Space());
                    for (const auto &block : equation.Schema().blocks)
                        fields.Add(block.name,
                                   fv.BuildField(FlowLayout(
                                       settings,
                                       index(block.components.size()))));
                    return EquationDofs::Separate(equation.Schema(),
                                                  std::move(fields));
                };
                auto state = allocate();
                if (!initialConservative.empty())
                    discrete.InitializeConservative(state,
                                                    initialConservative);
                else
                    discrete.InitializeConstant(
                        state, settings.initialPrimitive,
                        settings.initialMassFractions,
                        settings.initialTemperature, workers,
                        settings.initialRANS);
                discrete.InitializeField(state, workers);
                return state;
            }
            auto field = fv.BuildField(FlowLayout(settings));
            if (!initialConservative.empty())
            {
                auto state = EquationDofs::Coupled(equation.Schema(),
                                                   std::move(field));
                discrete.InitializeConservative(state, initialConservative);
                discrete.InitializeField(state, workers);
                return state;
            }
            auto primitive = settings.initialPrimitive;
            if (settings.initialTemperature > 0)
                primitive[4] = primitive[0] * equation.Gas().gasConstant *
                               settings.initialTemperature;
            auto state = EquationDofs::Coupled(equation.Schema(),
                                               std::move(field));
            discrete.Initialize(state, settings.initialProfile, primitive);
            discrete.InitializeField(state, workers);
            return state;
        }
        template <class Build>
        auto BuildObserved(Diagnostics::SetupProgress progress, std::string phase,
                           Build &&build) -> decltype(build())
        {
            auto setupStage = progress.Stage(std::move(phase));
            return build();
        }
        PreparedDomainGeometry WithWallDistance(PreparedDomainGeometry geometry,
                                                const EquationSystem &equation, const DomainSettings &settings,
                                                Diagnostics::SetupProgress progress)
        {
            if (!equation.HasRANS() || geometry.IsCartesian())
                return geometry;
            const auto comm = geometry.Communicator();
            R::CommunicationDetail::AgreePolicy(comm, settings.implicit.collectiveChecks);
            ssp<Geom::UnstructuredMesh> mesh;
            R::CommunicationDetail::LocalStage(comm, settings.implicit.collectiveChecks, [&]
                                               {
                geometry.Validate();
                mesh = geometry.UnstructuredOwner(); }, "invalid wall-distance source on another rank");
            mesh = EnsureDomainWallDistance(std::move(mesh), settings, progress);
            // Preserve the epoch's active projection when installing the
            // nodal wall field on a migrated foreground.
            if (geometry.Activity())
                return PreparedDomainGeometry(std::move(mesh)).WithActivity(*geometry.Activity(), geometry.InterfaceZone());
            return PrepareUnstructuredDomainGeometry(std::move(mesh), comm, settings.implicit.collectiveChecks);
        }
    }

    DomainProblem::DomainProblem(std::string domainName,
                                 ssp<Geom::UnstructuredMesh> mesh,
                                 const DomainSettings &settings,
                                 const TimeSettings &time,
                                 EquationSystem domainEquation,
                                 Diagnostics::SetupProgress progress)
        : DomainProblem(std::move(domainName), PrepareUnstructuredDomainGeometry(mesh, mesh ? mesh->getMPI().comm : MPI_COMM_NULL, settings.implicit.collectiveChecks), settings, time,
                        std::move(domainEquation), std::move(progress)) {}

    DomainProblem::DomainProblem(std::string domainName, PreparedDomainGeometry geometry,
                                 const DomainSettings &settings, const TimeSettings &time,
                                 EquationSystem domainEquation, Diagnostics::SetupProgress progress)
        : name(std::move(domainName)), equation(std::move(domainEquation)),
          finiteVolume(WithWallDistance(std::move(geometry), equation, settings, progress),
                       SpatialSettings(settings, time), equation, progress)
    {
        ValidateDomainGeometry(finiteVolume, equation);
    }

    DomainState::DomainState(
        const DomainProblem &problem, const DomainSettings &settings,
        const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
        const std::vector<real> &initialConservative,
        Diagnostics::SetupProgress progress)
        : accepted(BuildObserved(progress, "state/initialize", [&]
                                 { return BuildState(problem.finiteVolume, problem.equation, settings,
                                                     workers, initialConservative); })),
          trial(BuildObserved(progress, "state/trial", [&]
                              { return accepted.Clone(); })),
          residual(BuildObserved(progress, "state/residual", [&]
                                 { return EquationDofOperations::NewVector(accepted); })),
          initial(BuildObserved(progress, "state/initial", [&]
                                { return EquationDofOperations::NewVector(accepted); })),
          reconstruction(BuildObserved(progress, "state/reconstruction", [&]
                                       { return problem.finiteVolume.BuildReconstructionState(trial); }))
    {
        accepted.Fields().SetName(problem.name + "/accepted", DNDS_ALLOCATION_SITE());
        trial.Fields().SetName(problem.name + "/trial", DNDS_ALLOCATION_SITE());
        residual.Fields().SetName(problem.name + "/residual", DNDS_ALLOCATION_SITE());
        initial.Fields().SetName(problem.name + "/initial", DNDS_ALLOCATION_SITE());
    }

    DomainExecution::DomainExecution(
        DomainProblem &problem, DomainState &state,
        const ExecutionSettings &settings,
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
        Diagnostics::SetupProgress progress, bool alreadyPlaced)
        : context(settings, std::move(workers))
    {
        {
            auto placementStage = progress.Stage("device/place");
            const auto where = context.ComputeStream().Context();
            if (!alreadyPlaced && where.device != R::Device::Host())
            {
                // Mesh/CFV setup and programmable initial-value evaluation remain
                // host operations. Place the finalized immutable plan once, then
                // copy only owned initialized values; the first halo fills ghosts.
                // This is an explicit setup transfer, never a loop fallback.
                DNDS_check_throw_info(state.accepted.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                                      "CUDA domain placement requires combined AoS state");
                auto placed = problem.finiteVolume.Placed(where.device, where);
                auto field = placed.Metrics().BuildField(state.accepted.CoupledField().Owned().Layout(), where.device);
                field.Owned().CopyFrom(state.accepted.CoupledField().Owned(), where).Wait();
                auto accepted = EquationDofs::Coupled(problem.equation.Schema(), std::move(field), state.accepted.Fields().Name(0));
                auto trial = EquationDofOperations::NewVector(accepted);
                EquationDofOperations::Copy(context.Engine(), context.ComputeStream(), trial, accepted);
                context.Synchronize();
                state.accepted = std::move(accepted);
                state.trial = std::move(trial);
                state.initial = EquationDofOperations::NewVector(state.accepted);
                state.residual = EquationDofOperations::NewVector(state.accepted);
                problem.finiteVolume = std::move(placed);
                state.reconstruction = problem.finiteVolume.BuildReconstructionState(state.trial);
                state.accepted.Fields().SetName(problem.name + "/accepted", DNDS_ALLOCATION_SITE());
                state.trial.Fields().SetName(problem.name + "/trial", DNDS_ALLOCATION_SITE());
                state.initial.Fields().SetName(problem.name + "/initial", DNDS_ALLOCATION_SITE());
                state.residual.Fields().SetName(problem.name + "/residual", DNDS_ALLOCATION_SITE());
            }
        }
        {
            auto workspaceStage = progress.Stage("state/workspace");
            const auto &statistics = problem.finiteVolume.Settings().statistics;
            const bool captureBoundary = (statistics.enabled && statistics.boundary) ||
                                         problem.finiteVolume.Settings().boundaryFacialFluxes ||
                                         HasIntegratedBoundaries(problem.finiteVolume.Settings());
            workspace = problem.finiteVolume.BuildWorkspace(state.trial, context.ChemicalWorkers(),
                                                            FiniteVolume::WorkspaceOptions{FiniteVolume::RHSKernelPolicy::Auto, captureBoundary, true});
        }
    }
}
