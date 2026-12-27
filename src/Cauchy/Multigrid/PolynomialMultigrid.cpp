#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/Multigrid/PolynomialMultigrid.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Multigrid/PolynomialMultigridOperations.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Implicit/NonlinearPreparation.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"
#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include "Cauchy/Implicit/CorrectionBatch.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Solver/FAS.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Algebra/DofScratchPool.hpp"
#include "Cauchy/Core/LocalStage.hpp"
#include <tuple>
#include <cstdlib>
#include <cstdio>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        struct EquationProfile
        {
            using State = EquationDofs;
            using Operations = PolynomialMultigridOperations;
            using Solver = NonlinearSolver;
            using Workspace = FiniteVolume::Workspace;
            using ReconstructionState = FiniteVolume::ReconstructionState;
            using Report = NonlinearIterationReport;
            static Algebra::DofBundle Bundle(const State &state) { return state.Fields(); }
            static State BindScratch(const State &prototype, const Algebra::DofBundle &fields) { return prototype.RebindFields(fields); }
            static std::vector<real> Norms(const State &state) { return std::vector<real>(size_t(state.ComponentNumber())); }
            static State NewState(const FiniteVolume &fv, const State &prototype)
            {
                Algebra::DofBundle fields(fv.Metrics().Space());
                for (index iField = 0; iField < prototype.PhysicalFieldNumber(); ++iField)
                    fields.Add(prototype.Fields().Name(iField), fv.Metrics().BuildField(prototype.PhysicalField(iField).Owned().Layout()));
                std::vector<EquationDofBinding> bindings;
                for (index iBlock = 0; iBlock < prototype.BlockNumber(); ++iBlock)
                {
                    const auto location = prototype.LocateBlock(iBlock);
                    bindings.push_back({prototype.Schema().blocks[iBlock].name, prototype.Fields().Name(location.physicalField), location.firstComponent});
                }
                // The new operator owns another DofSpace with the same cell
                // order. Construct that association explicitly, never relax
                // EquationDofs' ordinary same-space rebinding contract.
                return {prototype.Schema(), std::move(fields), std::move(bindings)};
            }
            static auto BuildWorkspace(const FiniteVolume &fv, State &state, const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers)
            {
                return fv.BuildWorkspace(state, workers);
            }
            static auto BuildSolver(const FiniteVolume &fv, State &state, std::shared_ptr<ReconstructionState> reconstruction,
                                    std::shared_ptr<Workspace> workspace,
                                    R::EagerEngine &engine, const R::ExecutionStream &stream, const DomainSettings &settings,
                                    const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                                    std::shared_ptr<const real> pressureGauge)
            {
                const Algebra::ComponentSelection selection(state.ComponentNumber(), state.Schema().ResolveComponents(settings.implicit.ResolveResidualComponents(fv.Equation().IsACM())));
                return std::make_unique<Solver>(fv, state, std::move(reconstruction), std::move(workspace), engine, stream, settings, selection, workers, std::move(pressureGauge));
            }
            static void CheckTransfer(const State &a, const State &b)
            {
                a.Validate();
                b.Validate();
                a.RequireSchema(b.Schema());
                DNDS_check_throw_info(a.Space().OwnedRows() == b.Space().OwnedRows(), "polynomial FAS equation identity transfer shape mismatch");
            }
            static void SetBoundaryInputs(const FiniteVolume &fv, Workspace &workspace, const BoundaryInputs &input)
            {
                fv.SetBoundaryInputs(workspace, input);
            }
        };

        /// One p-hierarchy implementation for the canonical logical state.
        /// Physics, source quadrature and PP remain in the level stage solvers;
        /// time assembly and finest convergence remain outside the V-cycle.
        template <class Profile>
        struct PolynomialHierarchy
        {
            using State = typename Profile::State;
            using Operations = typename Profile::Operations;
            using Solver = typename Profile::Solver;
            using Report = typename Profile::Report;
            using Level = Multigrid::StateFASLevel<State>;
            using Transfer = Multigrid::StateFASTransfer<State>;
            using Cycle = Multigrid::StateFASCycle<State, Operations>;
            // Declared before hierarchy resources so it is destroyed after all
            // streams, solvers and scratch which may refer to its runtime.
            std::optional<DomainExecutionContext> executionOwner;
            Operations operations;
            struct SpatialRate
            {
                State rate;
                std::optional<typename Operations::Binding> stateStamp;
                real time = 0, scale = 0;
                std::optional<Runtime::Array<real>> derivative;
                OptionalRef<const Runtime::Array<real>> publishedDerivative;
                SpatialRate(const State &input, Solver &solver)
                    : rate(Operations::NewVector(input)), derivative(solver.BuildSourceDerivative(input)) {}
            };
            static void IdentityTransfer(const State &input, State &output, const MPIInfo &mpi,
                                         const Operations &operations, bool collectiveChecks = true, bool neutralHoles = false)
            {
                // Only construction-validated equal cell orders may use this
                // explicit cross-space copy. Ordinary algebra stays strict.
                const auto run = [&]
                {
                    Profile::CheckTransfer(input, output);
                    Operations::RequireDistinct(input, output);
                    if (neutralHoles)
                        operations.CopyActiveIdentityRows(input, output);
                    else
                        operations.CopyIdentityRows(input, output);
                    // Explicit level-edge publication: synchronous FAS
                    // callbacks return ready values and release pool borrows.
                    operations.Synchronize();
                };
                RunLocalStage(mpi, collectiveChecks, run,
                              "polynomial multigrid identity transfer failed");
            }
            struct Coarse
            {
                FiniteVolume discrete;
                State state;
                std::shared_ptr<typename Profile::ReconstructionState> reconstruction;
                std::shared_ptr<typename Profile::Workspace> workspace;
                std::unique_ptr<Solver> solver;
                static FiniteVolume PrepareLevel(const DomainSettings &settings,
                                                 const FiniteVolume &fine, R::ExecutionContext context)
                {
                    FiniteVolume level(fine.PreparedGeometry(), settings, fine.Equation());
                    return context.device == R::Device::Host() ? level : level.Placed(context.device, context);
                }
                Coarse(FiniteVolume level, const FiniteVolume &fine, const State &prototype,
                       const Operations &operations, bool collectiveChecks)
                    : discrete(std::move(level)), state(Profile::NewState(discrete, prototype))
                {
                    DNDS_check_throw_info(discrete.Metrics().Cells().SameOrder(fine.Metrics().Cells()),
                                          "polynomial FAS levels changed cell identity/order");
                    operations.BindLevel(discrete.Metrics());
                    // A level solver validates its physical background at
                    // construction. Restriction has not run yet: seed the
                    // owned state explicitly instead of exposing zero means.
                    IdentityTransfer(prototype, state, MPIInfo(discrete.Metrics().Communicator()), operations, collectiveChecks);
                }
                Coarse(const DomainSettings &settings, const FiniteVolume &fine,
                       const State &prototype, R::EagerEngine &engine, const R::ExecutionStream &stream,
                       const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers,
                       const std::optional<DomainExecutionContext> &context, std::shared_ptr<const real> pressureGauge,
                       const Operations &operations)
                    : Coarse(PrepareLevel(settings, fine, stream.Context()), fine, prototype, operations, true)
                {
                    reconstruction = discrete.BuildReconstructionState(state);
                    workspace = Profile::BuildWorkspace(discrete, state, workers);
                    if (context)
                        solver = std::make_unique<Solver>(discrete, state, reconstruction, workspace, *context, settings,
                                                          Algebra::ComponentSelection(state.ComponentNumber(), state.Schema().ResolveComponents(settings.implicit.ResolveResidualComponents(discrete.Equation().IsACM()))), pressureGauge);
                    else
                        solver = Profile::BuildSolver(discrete, state, reconstruction, workspace, engine, stream, settings, workers, std::move(pressureGauge));
                }
            };
            FiniteVolume fine;
            State state, value;
            // Retain the solver's shared implementation, not the caller's
            // movable facade. Stored level callbacks borrow this stable member.
            Solver fineSolver;
            ImplicitSettings settings;
            std::unique_ptr<NonlinearSolveSetup> nonlinearSetup;
            MPIInfo mpi;
            std::vector<std::unique_ptr<Coarse>> coarse;
            std::unique_ptr<Cycle> cycle;
            std::unique_ptr<Algebra::DofScratchPool> scratchPool;
            std::vector<std::array<index, 4>> scratchDescriptors;
            std::vector<Level> levelDefinitions;
            std::vector<Transfer> transferDefinitions;
            std::vector<real> smootherCFL, smootherBaseCFL, smootherMaxCFL;
            real mass = 0, rhsScale = 1, time = 0;
            real continuityRMS = 0;
            int stage = 0;
            Report *report = nullptr;
            // Opt-in local timings only: no barriers/reductions or clock calls
            // in ordinary runs. Profiles belong to this synchronous hierarchy.
            bool profileEnabled = std::getenv("DNDS_CAUCHY_PROFILE_PMG") != nullptr;
            bool profileAllRanks = std::getenv("DNDS_CAUCHY_PROFILE_ALL_RANKS") != nullptr;
            std::vector<NonlinearProfile> smootherProfiles;
            std::vector<real> operatorSeconds;
            std::vector<index> operatorCalls;
            std::vector<index> cachedRateUses;
            std::shared_ptr<SpatialRate> fineRate;
            std::vector<std::shared_ptr<SpatialRate>> cachedRates;
            PolynomialHierarchy(const FiniteVolume &discrete, State &input, Solver &solver, const DomainSettings &controls)
                : fine(discrete), state(input), value(Operations::NewVector(input)), fineSolver(solver.RetainForMultigrid()),
                  settings(controls.implicit), mpi(discrete.Metrics().Communicator())
            {
                // The shared controller agrees the ready set. Algebra and
                // binding checks inside each level remain entirely local.
                if (controls.coordinatedLinear)
                    settings.collectiveChecks = false;
                settings.ValidateComponents(Operations::ComponentNumber(input));
                DNDS_check_throw_info(settings.multigrid.levels > 0 && controls.numerics.reconstruction == "variational" &&
                                          controls.numerics.cfv.maxOrder >= 2,
                                      "polynomial FAS requires high-order variational reconstruction");
                auto iterationSettings = settings;
                iterationSettings.iterations = settings.multigrid.cycles;
                nonlinearSetup = std::make_unique<NonlinearSolveSetup>(
                    iterationSettings, fine.Equation().Schema(), mpi.rank,
                    "singleStageImplicit",
                    UpdatePolicyRequirements{
                        1,
                        NonlinearDetail::ResidualObservation::BeforeUpdate,
                        false});
            }
            Level MakeLevel(State input, Solver &solver, index level)
            {
                auto *relax = &solver;
                // The finest convergence evaluation already advances its VR
                // guess: consume that exact rate for the first correction,
                // rather than performing a second set of configured VR sweeps.
                // Direct-gradient levels may also reuse their preceding tau
                // evaluation because they have no iterative VR history.
                const auto cached = !level || settings.multigrid.reuseCoarseRate ? std::make_shared<SpatialRate>(input, solver) : nullptr;
                cachedRates.push_back(cached);
                if (!level)
                    fineRate = cached;
                const auto smooth = [this, relax, level, cached](auto &u, const auto &source, index count, const std::vector<index> &components)
                {
                    for (index correction = 0; correction < count; ++correction)
                    {
                        OptionalRef<const State> rate;
                        if (cached && cached->stateStamp)
                        {
                            cached->stateStamp->Check(u, true);
                            DNDS_check_throw_info(cached->time == time && cached->scale == rhsScale,
                                                  "FAS spatial rate belongs to another time/equation scale");
                            rate.Emplace(cached->rate);
                            if (profileEnabled)
                                ++cachedRateUses[level];
                        }
                        std::shared_ptr<NonlinearProfile> timing;
                        NonlinearSolveControl control{1, smootherCFL[level], {}, components};
                        if (profileEnabled)
                            control.profile = timing = std::make_shared<NonlinearProfile>();
                        const auto step = relax->CorrectOnce(u, source, mass, rhsScale, time, stage,
                                                             std::move(control), rate, rate ? cached->publishedDerivative : OptionalRef<const Runtime::Array<real>>{});
                        if (cached)
                            cached->stateStamp.reset();
                        if (profileEnabled)
                        {
                            for (index phase = 0; phase < NonlinearProfile::PhaseNumber; ++phase)
                                smootherProfiles[level].seconds[phase] += timing->seconds[phase];
                            smootherProfiles[level].residualEvaluations += timing->residualEvaluations;
                        }
                        NonlinearDetail::AccumulateWork(*report, step);
                    }
                    return count;
                };
                return {std::move(input),
                        [this, relax, level, cached](auto &u, auto &out)
                        { TimedOperator(*relax, u, out, mass, level, level ? cached.get() : nullptr); },
                        [smooth](auto &u, const auto &source, index count)
                        { return smooth(u, source, count, {}); },
                        [this, relax, cached](auto &u, const auto &delta)
                        {
                            if (cached)
                                cached->stateStamp.reset();
                            const auto [limited, alpha] = relax->ApplyCorrection(u, delta, settings.multigrid.damping,
                                                                                 settings.multigrid.updateComponents, time);
                            report->incrementLimited += limited;
                            report->minimumIncrementAlpha = std::min(report->minimumIncrementAlpha, alpha);
                        },
                        smooth,
                        [this, relax, level, cached](auto &u, auto &out)
                        { TimedOperator(*relax, u, out, 0, level, level ? cached.get() : nullptr); }};
            }
            void TimedOperator(Solver &solver, State &input, State &output, real equationMass, index level, SpatialRate *cached = nullptr)
            {
                const real start = profileEnabled ? MPI_Wtime() : 0;
                OptionalRef<Runtime::Array<real>> destination;
                if (cached && cached->derivative)
                    destination.Emplace(*cached->derivative);
                solver.EvaluateEquation(input, output, equationMass, rhsScale, time,
                                        cached ? OptionalRef<State>(cached->rate)
                                               : OptionalRef<State>{},
                                        destination);
                if (cached)
                {
                    cached->publishedDerivative = destination;
                    cached->stateStamp.emplace(input);
                    cached->time = time;
                    cached->scale = rhsScale;
                }
                if (profileEnabled)
                {
                    operatorSeconds[level] += MPI_Wtime() - start;
                    ++operatorCalls[level];
                }
            }
            void BuildCycle(bool setupAdmitted = false)
            {
                const auto &control = settings.multigrid;
                typename Cycle::AcquireScratch acquireScratch;
                if (control.scratchPool)
                {
                    scratchPool = std::make_unique<Algebra::DofScratchPool>();
                    const auto prototype = Profile::Bundle(levelDefinitions.front().state);
                    for (index slot = 0; slot < 4; ++slot)
                        scratchPool->Reserve(prototype);
                    scratchDescriptors.resize(levelDefinitions.size());
                    // Scratch holds owned residuals and corrections only.
                    // Smoothers exchange their own state via prepared plans.
                    for (index level = 0; level < index(levelDefinitions.size()); ++level)
                        for (index slot = 0; slot < 4; ++slot)
                            scratchDescriptors[level][slot] = scratchPool->PrepareOwned(slot, levelDefinitions[level].state.Space());
                    acquireScratch = [this](index level, typename Cycle::ScratchKind kind, index lane)
                    {
                        const index slot = 2 * lane + (kind == Cycle::ScratchKind::Residual ? 1 : 0);
                        auto borrow = std::make_shared<Algebra::DofScratchPool::Borrow>(scratchPool->Acquire(scratchDescriptors[level][slot]));
                        return typename Cycle::Scratch{Profile::BindScratch(levelDefinitions[level].state, borrow->Fields()), borrow};
                    };
                }
                auto sweeps = LevelSweeps(control);
                // The cycle validates its own construction through this hook,
                // before assignment to cycle. The enclosing controller already
                // agrees that setup. Standalone steps keep their normal checks.
                cycle = std::make_unique<Cycle>(levelDefinitions, transferDefinitions, std::move(sweeps), [this, setupAdmitted](const auto &run)
                                                { RunLocalStage(mpi, settings.collectiveChecks && (!setupAdmitted || cycle), [&]
                                                                {
                        run();
                        // FAS callbacks promise completion, particularly
                        // before reserved scratch is returned/reborrowed.
                        // Multiple algebra launches inside this segment stay
                        // queued; observation is at the recursion boundary.
                        operations.Synchronize(); }, "polynomial multigrid local phase failed"); }, std::move(acquireScratch), operations);
            }
            void Build(R::EagerEngine &engine, const R::ExecutionStream &stream,
                       const DomainSettings &controls, const std::optional<Physics::Chemistry::ChemicalWorkerPool> &workers = std::nullopt)
            {
                operations = Operations(stream, fine.Metrics());
                for (int level = 0; level < settings.multigrid.levels; ++level)
                    coarse.push_back(std::make_unique<Coarse>(PolynomialMultigrid::CoarseSettings(controls, level), fine, state,
                                                              engine, stream, workers, executionOwner, fineSolver.PressureGauge(), operations));
                FinishBuild(false);
            }
            /// Common local installation. All level solvers and their
            /// resident payload bindings must already own stable addresses.
            void FinishBuild(bool setupAdmitted)
            {
                DNDS_check_throw_info(index(coarse.size()) == settings.multigrid.levels, "incomplete polynomial hierarchy");
                smootherCFL.assign(size_t(settings.multigrid.levels + 1), settings.pseudoCFL);
                smootherProfiles.resize(smootherCFL.size());
                operatorSeconds.resize(smootherCFL.size());
                operatorCalls.resize(smootherCFL.size());
                cachedRateUses.resize(smootherCFL.size());
                smootherBaseCFL = {settings.pseudoCFL};
                smootherMaxCFL = {settings.maxPseudoCFL};
                levelDefinitions.push_back(MakeLevel(state, fineSolver, 0));
                const auto identity = [mpi = mpi, checks = settings.collectiveChecks, operations = operations](const State &input, State &output)
                {
                    IdentityTransfer(input, output, mpi, operations, checks);
                };
                const auto activeIdentity = [mpi = mpi, checks = settings.collectiveChecks, operations = operations](const State &input, State &output)
                {
                    IdentityTransfer(input, output, mpi, operations, checks, true);
                };
                for (const auto &level : coarse)
                {
                    const auto &lower = level->discrete.Settings();
                    smootherBaseCFL.push_back(lower.implicit.pseudoCFL);
                    smootherMaxCFL.push_back(lower.implicit.maxPseudoCFL);
                    levelDefinitions.push_back(MakeLevel(level->state, *level->solver, index(levelDefinitions.size())));
                    // These equations use cell-volume-normalized rates. Every
                    // level has the same schema and cell order. Identity
                    // restriction thus commutes with M for both I and the
                    // constant ACM pressure projection, even on curved cells.
                    // State restriction preserves the fixed hole reference.
                    // Residual/correction edges publish zeros before reading
                    // hole inputs, including full-component FAS cycles.
                    transferDefinitions.push_back({identity, activeIdentity, activeIdentity, true});
                }
                BuildCycle(setupAdmitted);
            }
            void BindEquation(const State &source, real equationMass, real equationScale, real equationTime, int equationStage, real pseudoCFL)
            {
                const auto validate = [&]
                {
                    Operations::CheckCompatible(state, source);
                    Operations::RequireDistinct(state, source);
                    DNDS_check_throw_info(std::isfinite(equationMass) && equationMass >= 0 && std::isfinite(equationScale) && equationScale > 0 &&
                                              std::isfinite(equationTime) && (pseudoCFL == 0 || (std::isfinite(pseudoCFL) &&
                                              pseudoCFL >= settings.pseudoCFL && pseudoCFL <= settings.maxPseudoCFL)), "invalid polynomial FAS equation coefficients"); };
                if (settings.collectiveChecks)
                {
                    MPI::LocalStage(mpi, validate);
                    std::array<real, 4> minimum{equationMass, equationScale, equationTime, pseudoCFL}, maximum = minimum;
                    MPI::AllreduceInPlace<MPI::Reduction::Min>(minimum, mpi.comm);
                    MPI::AllreduceInPlace<MPI::Reduction::Max>(maximum, mpi.comm);
                    DNDS_check_throw_info(minimum == maximum, "polynomial FAS coefficients differ between ranks");
                }
                else
                    validate();
                for (auto &cached : cachedRates)
                    if (cached)
                        cached->stateStamp.reset();
                mass = equationMass;
                rhsScale = equationScale;
                time = equationTime;
                stage = equationStage;
            }
            auto Measure(const State &source)
            {
                TimedOperator(fineSolver, state, value, mass, 0, fineRate.get());
                std::vector<real> sum;
                const bool acm = fine.Equation().IsACM();
                const auto accumulate = [&]
                {
                    sum = fineSolver.SubmitGlobalRateNorm(source, settings.normOrder, 0, std::cref(value),
                                                          acm ? OptionalRef<const State>(fineRate->rate) : OptionalRef<const State>{})();
                };
                // Only the diagnostic preflight is optional. The residual
                // norm below is a mathematical collective in both modes.
                // Unchecked failures propagate to the fail-fast frontend.
                if (settings.collectiveChecks)
                    MPI::LocalStage(mpi, accumulate);
                else
                    accumulate();
                return Normalize(sum);
            }
            std::vector<real> Normalize(const std::vector<real> &sum)
            {
                auto norms = Profile::Norms(state);
                const bool acm = fine.Equation().IsACM();
                const real volume = sum[norms.size()];
                DNDS_check_throw_info(volume > 0 && std::isfinite(volume), "invalid FAS global volume");
                if (acm)
                    continuityRMS = std::sqrt(sum.back() / volume);
                for (index j = 0; j < index(norms.size()); ++j)
                {
                    norms[j] = settings.normOrder == 1 ? sum[j] : std::sqrt(sum[j]);
                    DNDS_check_throw_info(std::isfinite(norms[j]), "nonfinite FAS finest residual");
                }
                return norms;
            }
            real BeginCycle(const State &source, real mass, real rhsScale, real time, int stage, real pseudoCFL,
                            OptionalRef<const State> rate, OptionalRef<const Runtime::Array<real>> derivative)
            {
                BindEquation(source, mass, rhsScale, time, stage, pseudoCFL);
                if (!cycle)
                    BuildCycle();
                if (rate)
                {
                    // Same contract as CorrectOnce: an external method owns
                    // time/stage/VR provenance. Internal Solve passes only the
                    // immediately preceding measured state, checked below.
                    if (rate.Get() != &fineRate->rate)
                    {
                        operations.Copy(fineRate->rate, *rate);
                        operations.Synchronize();
                    }
                    fineRate->publishedDerivative = derivative;
                    fineRate->stateStamp.emplace(state);
                    fineRate->time = time;
                    fineRate->scale = rhsScale;
                }
                const real cfl = pseudoCFL == 0 ? settings.pseudoCFL : pseudoCFL;
                for (index level = 0; level < index(smootherCFL.size()); ++level)
                    smootherCFL[level] = std::min(smootherMaxCFL[level], smootherBaseCFL[level] * (cfl / settings.pseudoCFL));
                return cfl;
            }
            DomainLinearRows VisitRows(const State &source, real mass, real rhsScale, real time, int stage,
                                       const State &rate, OptionalRef<const Runtime::Array<real>> derivative,
                                       Report &total, bool correcting, Runtime::SessionAccess::Lease lease = {});
            Report ApplyCycle(const State &source, real mass, real rhsScale, real time, int stage, real pseudoCFL,
                              OptionalRef<const State> rate = {}, OptionalRef<const Runtime::Array<real>> derivative = {},
                              OptionalRef<const std::vector<Multigrid::FASOperation>> steps = {})
            {
                const real cfl = BeginCycle(source, mass, rhsScale, time, stage, pseudoCFL, rate, derivative);
                Report work;
                work.residual = Profile::Norms(state);
                work.pseudoCFL = cfl;
                report = &work;
                try
                {
                    const auto counts = steps ? cycle->ApplySchedule(source, *steps) : cycle->Apply(source);
                    work.multigridCycles = work.iterations = 1;
                    work.levelCorrections = counts.corrections;
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("Cauchy multigrid cycle failed");
                    cycle.reset();
                    report = nullptr;
                    throw;
                }
                report = nullptr;
                return work;
            }
            Report Solve(const State &source, real mass, real rhsScale,
                         real time, int stage,
                         NonlinearSolveControl solveControl,
                         OptionalRef<const NonlinearSolveSetup> setup = {})
            {
                BindEquation(source, mass, rhsScale, time, stage, 0);
                fineSolver.BindControllerState(solveControl);
                auto residual = Profile::Norms(state);
                Report initial;
                initial.residual = residual;
                const real start = profileEnabled ? MPI_Wtime() : 0;
                const auto &activeSetup = setup ? *setup
                                                : *nonlinearSetup;
                auto session = NonlinearSession::Prepare(
                    activeSetup, stage,
                    {std::move(solveControl), std::move(initial), fineSolver.ReconstructionTolerance(), [&]
                     { residual = Measure(source); },
                     [&](auto &norms)
                     { norms = residual; },
                     [&]
                     { return fineSolver.ReconstructionStats(); },
                     [&](int coupledStage, auto &total, bool applyCorrection)
                     {
                         if (!applyCorrection)
                             return;
                         DNDS_check_throw_info(
                             coupledStage == 0,
                             "p-FAS single-stage policy requested another stage");
                         fineRate->stateStamp->Check(state, true);
                         NonlinearDetail::AccumulateWork(
                             total,
                             ApplyCycle(source, mass, rhsScale, time, stage,
                                        total.pseudoCFL,
                                        std::cref(fineRate->rate), fineRate->publishedDerivative));
                     },
                     {},
                     [this]
                     { return std::array<real, 2>{continuityRMS, 0}; }});
                const auto result = SolveNonlinear(session);
                if (profileEnabled && (!mpi.rank || profileAllRanks))
                {
                    Json levels = Json::array();
                    for (index level = 0; level < index(smootherProfiles.size()); ++level)
                        levels.push_back({{"level", level}, {"smoother_seconds", smootherProfiles[level].seconds}, {"smoother_rhs_calls", smootherProfiles[level].residualEvaluations}, {"cached_rate_uses", cachedRateUses[level]}, {"operator_seconds", operatorSeconds[level]}, {"operator_calls", operatorCalls[level]}});
                    const auto record = Json{{"rank", mpi.rank}, {"local_seconds", MPI_Wtime() - start}, {"cycles", result.multigridCycles}, {"levels", levels}}.dump();
                    std::fprintf(stdout, "CAUCHY_PMG_PROFILE %s\n", record.c_str());
                }
                return result;
            }
            NonlinearSession Start(
                const NonlinearSolveSetup &setup, const State &source,
                real mass, real rhsScale, real time, int stage,
                NonlinearSolveControl solveControl,
                std::shared_ptr<void> lifetime)
            {
                BindEquation(source, mass, rhsScale, time, stage, 0);
                fineSolver.BindControllerState(solveControl);
                auto residual = std::make_shared<std::vector<real>>(
                    Profile::Norms(state));
                auto lease = std::make_shared<SpatialLease>();
                auto read = std::make_shared<std::function<std::vector<real>()>>();
                // The finest equation is a member of the ordinary spatial
                // batch. Preserve its exact rate and derivative for FAS.
                auto input = [this, lease]() -> SpatialResidual
                {
                    OptionalRef<Runtime::Array<real>> derivative;
                    if (fineRate->derivative)
                        derivative.Emplace(*fineRate->derivative);
                    return fineSolver.SpatialRows(*lease, state, this->time, derivative);
                };
                auto produce = [this, lease, read, source = source.NumericAlias()](LocalNormSlots &slots)
                {
                    fineSolver.FinishSpatialRows(*lease, state, this->time, fineRate->rate,
                                                 std::ref(value), this->mass, this->rhsScale);
                    fineRate->publishedDerivative = {};
                    if (fineRate->derivative)
                        fineRate->publishedDerivative.Emplace(*fineRate->derivative);
                    fineRate->stateStamp.emplace(state);
                    fineRate->time = this->time;
                    fineRate->scale = this->rhsScale;
                    *read = fineSolver.ProduceRateNorm(source, settings.normOrder, slots[0], 0, std::cref(value),
                                                       fine.Equation().IsACM() ? OptionalRef<const State>(fineRate->rate) : OptionalRef<const State>{});
                };
                Report initial;
                initial.residual = *residual;
                return NonlinearSession::Prepare(
                    setup, stage,
                    {std::move(solveControl), std::move(initial), fineSolver.ReconstructionTolerance(), [this, residual, source = source.NumericAlias()]
                     { *residual = Measure(source); },
                     [this, residual, read](auto &norms)
                     { norms = *read ? Normalize(std::exchange(*read, {})()) : *residual; },
                     [this]
                     { return fineSolver.ReconstructionStats(); },
                     [this, source = source.NumericAlias(), mass, rhsScale, time, stage](int coupledStage, auto &total, bool applyCorrection)
                     {
                         if (!applyCorrection)
                             return;
                         DNDS_check_throw_info(
                             coupledStage == 0,
                             "p-FAS single-stage policy requested another stage");
                         fineRate->stateStamp->Check(state, true);
                         NonlinearDetail::AccumulateWork(
                             total,
                             ApplyCycle(source, mass, rhsScale, time, stage,
                                        total.pseudoCFL,
                                        std::cref(fineRate->rate), fineRate->publishedDerivative));
                     },
                     std::move(lifetime),
                     [this]
                     { return std::array<real, 2>{continuityRMS, 0}; },
                     [this, source = source.NumericAlias(), mass, rhsScale, time, stage](auto &total, bool correcting)
                     {
                         if (correcting)
                             fineRate->stateStamp->Check(state, true);
                         return VisitRows(source, mass, rhsScale, time, stage, fineRate->rate,
                                          fineRate->publishedDerivative, total, correcting);
                     },
                     {},
                     {},
                     input,
                     produce});
            }
            void SetBoundaryInputs(const BoundaryInputs &input)
            {
                for (auto &lower : coarse)
                    Profile::SetBoundaryInputs(lower->discrete, *lower->workspace, input);
            }
        };
    }
    struct PolynomialMultigrid::Data : PolynomialHierarchy<EquationProfile>
    {
        using PolynomialHierarchy::PolynomialHierarchy;
    };

    std::vector<std::unique_ptr<PolynomialMultigrid>> NonlinearPreparation::BuildHierarchies(
        const std::shared_ptr<R::CommunicationContext> &control, RankExecution &rank,
        const std::vector<std::optional<Input>> &inputs, const std::vector<std::unique_ptr<NonlinearSolver>> &fine)
    {
        using Hierarchy = PolynomialMultigrid::Data;
        const MPIInfo mpi(control->Communicator());
        // The endpoint, midpoint and all direct-gradient levels use the
        // same fine geometry and means for setup. None depends on another
        // level's output. Flatten them into one common provider schedule.
        std::array<int, 2> schedule{};
        for (const auto &input : inputs)
            if (input && input->settings.implicit.multigrid.levels)
            {
                schedule[0] = std::max(schedule[0], input->settings.implicit.multigrid.levels);
                schedule[1] = int(rank.Device() != R::Device::Host());
            }
        MPI::AllreduceInPlace<MPI::Reduction::Max>(schedule, mpi.comm);
        const auto depth = size_t(schedule[0]);
        std::vector<std::unique_ptr<PolynomialMultigrid>> result;
        std::vector<std::optional<FiniteVolumePreparation::Input>> plans;
        std::vector<size_t> members;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(inputs.size() == fine.size() && depth <= 2, "invalid polynomial setup slots or depth");
            result.resize(inputs.size());
            plans.resize(inputs.size() * depth);
            for (size_t i = 0; i < inputs.size(); ++i)
                if (const auto &input = inputs[i]; input && input->settings.implicit.multigrid.levels)
                {
                    DNDS_check_throw_info(fine[i] && !input->settings.rankLocalLinear && input->context.Rank().get() == &rank,
                                          "polynomial hierarchy requires an admitted independent solver");
                    auto h = std::make_shared<Hierarchy>(input->plan, input->state, *fine[i], input->settings);
                    h->executionOwner.emplace(input->context);
                    h->operations = PolynomialMultigridOperations(input->context.ComputeStream(), h->fine.Metrics());
                    for (int l = 0; l < h->settings.multigrid.levels; ++l)
                    {
                        const auto k = i * depth + l;
                        plans[k].emplace(FiniteVolumePreparation::Input{
                            h->fine.PreparedGeometry(), PolynomialMultigrid::CoarseSettings(input->settings, l),
                            h->fine.Equation(), {}, rank.PayloadWorker(input->settings.execution)});
                        members.push_back(k);
                    }
                    result[i].reset(new PolynomialMultigrid(std::move(h)));
                } }, "polynomial hierarchy inputs failed on another rank");
        if (!depth)
            return result;
        auto levels = FiniteVolumePreparation::Build(*control, rank, std::move(plans));
        // Device placement can initialize a numerical transport. CUDA
        // pMG is single-domain. Control-only ranks still join admission.
        if (schedule[1])
            Geom::Setup::PrepareGroups(mpi, members, [&](size_t k)
                                       {
                const auto &owner = inputs[k / depth]->context;
                levels[k] = levels[k]->Placed(rank.Device(), owner.ComputeStream().Context(), owner.Rank()); }, "polynomial level placement failed on another group");

        std::vector<std::optional<SpatialPreparation::Input>> fields;
        MPI::LocalStage(mpi, [&]
                        {
            fields.resize(levels.size());
            for (auto k : members)
            {
                auto &h = *result[k / depth]->_data;
                h.coarse.push_back(std::make_unique<Hierarchy::Coarse>(std::move(*levels[k]), h.fine, h.state, h.operations, false));
                auto &level = *h.coarse.back();
                fields[k].emplace(SpatialPreparation::Input{level.discrete, level.state, h.executionOwner->ChemicalWorkers()});
            } }, "polynomial coarse state seeding failed on another rank");
        auto spatial = SpatialPreparation::Build(mpi, fields);
        std::vector<std::optional<Input>> requests;
        MPI::LocalStage(mpi, [&]
                        {
            requests.resize(levels.size());
            for (auto k : members)
            {
                auto &h = *result[k / depth]->_data;
                auto &level = *h.coarse.at(k % depth);
                const auto &settings = level.discrete.Settings();
                const auto components = settings.implicit.ResolveResidualComponents(level.discrete.Equation().IsACM());
                level.reconstruction = std::move(spatial[k].reconstruction);
                level.workspace = std::move(spatial[k].workspace);
                requests[k].emplace(Input{level.discrete, level.state, level.reconstruction, level.workspace, *h.executionOwner,
                    settings, Algebra::ComponentSelection(level.state.ComponentNumber(), level.state.Schema().ResolveComponents(components)),
                    h.fineSolver.PressureGauge()});
            } }, "polynomial smoother inputs failed on another rank");
        auto solvers = Build(control, rank, requests);
        MPI::LocalStage(mpi, [&]
                        {
            for (auto k : members)
                result[k / depth]->_data->coarse.at(k % depth)->solver = std::move(solvers[k]);
            for (auto &hierarchy : result)
                if (hierarchy)
                    hierarchy->_data->FinishBuild(true); }, "polynomial cycle preparation failed on another rank");
        return result;
    }

    /// Domain-local portion of a V-cycle. No method on a visit starts
    /// communication. The cycle owns temporary fields through the exact
    /// consuming transition. Only one smoother or evaluation is live.
    class PolynomialVisit final
    {
        using Hierarchy = PolynomialHierarchy<EquationProfile>;
        using Cycle = Hierarchy::Cycle;
        using Request = Cycle::Request;
        Hierarchy &h;
        NonlinearIterationReport work;
        NonlinearIterationReport &total;
        Runtime::SessionAccess::Lease session;
        std::unique_ptr<Cycle::Visit> cursor;
        SpatialLease evaluation;
        bool pending = false;
        real started = 0;
        NonlinearSolver &Solver()
        {
            const auto level = cursor->LevelIndex();
            return level ? *h.coarse.at(level - 1)->solver : h.fineSolver;
        }
        Hierarchy::SpatialRate *Cached() const
        {
            const auto l = cursor->LevelIndex();
            // The fine level's tau evaluation does not seed a new rate.
            return (!l && cursor->Next() != Request::Smooth) ? nullptr : h.cachedRates.at(l).get();
        }
        void Check(Request kind, index level) const
        {
            DNDS_check_throw_info(cursor->Next() == kind && cursor->LevelIndex() == level,
                                  "polynomial traversal diverged from the shared schedule");
        }

    public:
        PolynomialVisit(Hierarchy &h, const EquationDofs &source, real cfl, NonlinearIterationReport &total, Runtime::SessionAccess::Lease session)
            : h(h), total(total), session(std::move(session)), cursor(h.cycle->Begin(source))
        {
            work.pseudoCFL = cfl;
        }
        index Depth() const { return index(h.coarse.size()); }
        index Count() const { return cursor->Count(); }
        bool Done() const { return cursor->Next() == Request::Complete; }
        std::optional<SpatialResidual> Input(index level, bool smooth, bool fine)
        {
            Check(smooth ? Request::Smooth : fine ? Request::FineValue
                                                  : Request::CoarseValue,
                  level);
            auto *cached = Cached();
            if (smooth && cached && cached->stateStamp)
                return {};
            OptionalRef<R::Array<real>> derivative;
            if (cached && cached->derivative)
                derivative.Emplace(*cached->derivative);
            pending = true;
            if (h.profileEnabled)
                started = MPI_Wtime();
            return Solver().LevelRows(evaluation, cursor->State(), h.time, smooth, derivative);
        }
        void Publish()
        {
            if (!pending)
                return;
            pending = false;
            const auto level = cursor->LevelIndex();
            const bool smooth = cursor->Next() == Request::Smooth;
            auto *cached = smooth ? nullptr : Cached();
            OptionalRef<EquationDofs> value, rate;
            if (!smooth)
                value.Emplace(cursor->Value());
            if (cached)
                rate.Emplace(cached->rate);
            Solver().FinishLevel(evaluation, cursor->State(), h.time, value, rate,
                                 !smooth && cursor->IdentityTau() ? 0 : h.mass, h.rhsScale);
            if (cached)
            {
                cached->publishedDerivative = {};
                if (cached->derivative)
                    cached->publishedDerivative.Emplace(*cached->derivative);
                cached->stateStamp.emplace(cursor->State());
                cached->time = h.time;
                cached->scale = h.rhsScale;
            }
            if (h.profileEnabled)
            {
                h.operatorSeconds[level] += MPI_Wtime() - started;
                ++h.operatorCalls[level];
            }
            if (!smooth)
                cursor->Advance();
        }
        DomainLinearRows Smooth(index level)
        {
            Check(Request::Smooth, level);
            NonlinearSolveControl control{1, h.smootherCFL[level], {}, h.settings.multigrid.updateComponents};
            auto *cached = Cached();
            OptionalRef<const EquationDofs> rate;
            OptionalRef<const R::Array<real>> derivative;
            if (cached && cached->stateStamp)
            {
                cached->stateStamp->Check(cursor->State(), true);
                DNDS_check_throw_info(cached->time == h.time && cached->scale == h.rhsScale, "invalid smoother rate epoch");
                rate.Emplace(cached->rate);
                derivative = cached->publishedDerivative;
                if (h.profileEnabled)
                    ++h.cachedRateUses[level];
            }
            auto result = Solver().PrepareGroupCorrection(cursor->State(), cursor->Source(), h.mass, h.rhsScale, h.time, h.stage,
                                                          std::move(control), rate, derivative, work, true);
            if (cached)
                cached->stateStamp.reset();
            return result;
        }
        void FinishSmooth(index count)
        {
            DNDS_check_throw_info(count >= Count(), "incomplete smoother schedule");
            cursor->Advance(Count());
        }
        DomainLinearRows Prolong(index level)
        {
            Check(Request::Update, level);
            if (auto *cached = Cached())
                cached->stateStamp.reset();
            return Solver().ProlongationRows(cursor->State(), h.settings.multigrid.damping,
                                             h.settings.multigrid.updateComponents, h.time, work);
        }
        const EquationDofs &Increment() const { return cursor->Correction(); }
        void FinishUpdate()
        {
            h.operations.Synchronize();
            cursor->Advance();
        }
        void Finish()
        {
            work.multigridCycles = work.iterations = 1;
            work.levelCorrections = cursor->Report().corrections;
            NonlinearDetail::AccumulateWork(total, work);
        }
    };

    template <class Profile>
    DomainLinearRows PolynomialHierarchy<Profile>::VisitRows(const State &source, real mass, real scale, real time, int stage,
                                                             const State &rate, OptionalRef<const Runtime::Array<real>> derivative,
                                                             Report &total, bool correcting, Runtime::SessionAccess::Lease lease)
    {
        auto rows = fineSolver.HeldRows(state, scale);
        if (correcting)
        {
            const auto cfl = BeginCycle(source, mass, scale, time, stage, total.pseudoCFL, std::cref(rate), derivative);
            rows.cycle = std::make_shared<PolynomialVisit>(*this, source, cfl, total, std::move(lease));
        }
        return rows;
    }
    DomainLinearRows PolynomialMultigrid::PrepareVisit(const EquationDofs &source, real mass, real scale, real time, int stage,
                                                       const EquationDofs &rate, OptionalRef<const R::Array<real>> derivative,
                                                       NonlinearIterationReport &total, bool correcting)
    {
        return _data->VisitRows(source, mass, scale, time, stage, rate, derivative, total, correcting,
                                _data->fineSolver.ReserveForMultigrid());
    }

    PolynomialBatch::PolynomialBatch(const SimulationConfig &config) : _checked(config.CheckLocalBatches())
    {
        const auto &control = config.Domains().front().settings.implicit.multigrid;
        auto schedule = LevelSweeps(control);
        down = std::move(schedule.preSmoothByLevel);
        up = std::move(schedule.postSmoothByLevel);
        down.push_back(control.levels ? schedule.coarseSmooth : 1);
        up.push_back(0);
    }

    /// All members traverse the admitted schedule. A completed system can
    /// still be held while another system finishes its own nonlinear solve.
    void PolynomialBatch::Execute(const std::vector<DomainLinearRows> &rows, const std::vector<index> &slots,
                                  SpatialBatch &spatial, CorrectionBatch &corrections, const Smoother &solve) const
    {
        const MPIInfo mpi(spatial.ControlCommunicator());
        const auto local = [&](auto &&run)
        {
            RunLocalStage(mpi, _checked, std::forward<decltype(run)>(run), "polynomial level preparation failed");
        };
        enum class Phase
        {
            Descent,
            FineValue,
            CoarseValue,
            Ascent
        };
        auto evaluate = [&](index level, Phase phase, index pass)
        {
            std::vector<SpatialResidual> inputs;
            std::vector<index> ready;
            const bool fine = phase == Phase::FineValue, ascending = phase == Phase::Ascent;
            const bool smooth = phase == Phase::Descent || ascending;
            local([&]
                  {
            for(size_t k=0;k<rows.size();++k)
            {
                const auto &v=rows[k].cycle;
                if(!v || v->Done() || v->Depth()<level+index(fine||ascending)) continue;
                if(smooth && pass>=v->Count()) continue;
                if(auto input=v->Input(level,smooth,fine))
                {
                    inputs.push_back(*input);
                    ready.push_back(slots.at(k));
                }
            } });
            spatial.EvaluateLevel(inputs, ready, level);
            local([&]
                  { for(const auto &r:rows) if(r.cycle) r.cycle->Publish(); });
        };
        auto smooth = [&](index level, index count, Phase phase)
        {
            const bool ascending = phase == Phase::Ascent;
            for (index pass = 0; pass < count; ++pass)
            {
                evaluate(level, phase, pass);
                std::vector<DomainLinearRows> requests;
                local([&]
                      {
                for(const auto &r:rows)
                {
                    if(auto &v=r.cycle;v && !v->Done() && v->Depth()>=level+index(ascending) && pass<v->Count())
                        requests.push_back(v->Smooth(level));
                    else if(!ascending && !level && !pass && !r.cycle)
                        requests.push_back(r);
                    else
                        requests.push_back(r.Held());
                } });
                solve(requests, level);
            }
            local([&]
                  {
            for(const auto &r:rows)
                if(auto &v=r.cycle;v && !v->Done() && v->Depth()>=level+index(ascending))
                    v->FinishSmooth(count); });
        };
        for (index level = 0; level <= Depth(); ++level)
        {
            smooth(level, down[level], Phase::Descent);
            if (level == Depth())
                break;
            evaluate(level, Phase::FineValue, 0);
            evaluate(level + 1, Phase::CoarseValue, 0);
        }
        for (index level = Depth() - 1; level >= 0; --level)
        {
            std::vector<DomainLinearRows> update;
            std::vector<const EquationDofs *> increments;
            local([&]
                  {
            for(const auto &r:rows)
            {
                auto &v=r.cycle;
                const bool active=v && v->Depth()>level && !v->Done();
                update.push_back(active ? v->Prolong(level) : r.Held());
                increments.push_back(active ? &v->Increment() : nullptr);
            } });
            corrections.Apply(update, increments);
            local([&]
                  {
            for(const auto &r:rows)
                if(auto &v=r.cycle;v && v->Depth()>level && !v->Done()) v->FinishUpdate(); });
            smooth(level, up[level], Phase::Ascent);
        }
        local([&]
              {for(const auto &r:rows) if(r.cycle) r.cycle->Finish(); });
    }

    DomainSettings PolynomialMultigrid::CoarseSettings(const DomainSettings &fine, index level)
    {
        DNDS_check_throw_info(level >= 0 && level < 2, "polynomial coarse level must be zero or one");
        auto lower = fine;
        lower.implicit = fine.implicit.ResolveCoarseLevel(level + 1);
        // Euler's coarse loop omits EvaluateCellRHSAlpha before the solve.
        // Match that default; explicit opt-in retains coarse RHS/dTau PP.
        // Reconstruction and final-increment admissibility are independent.
        if (!fine.implicit.multigrid.coarseRHSFPP)
            lower.implicit.positivity.rhsFPPMode = "none";
        // P0 drops reconstructed gradients only from its viscous face flux
        // (which retains the face-jump term). Keep reconstruction available
        // for all volume-source gradients, including RANS and chemistry.
        lower.numerics.reconstruction = "gradient";
        lower.numerics.ransP1Overlay = false;
        // Both direct-gradient levels assemble their source derivative from
        // the level's mean and physical gradient. Only the fine VR operator
        // can own a rate/derivative pair integrated over its modal quadrature.
        lower.implicit.sourceJacobianMode = "center";
        // The coarse direct-gradient operator has no variational system to
        // solve. Do not inherit the finest VR-only AMG selector; the separate
        // flow linear-solver settings above remain available on every level.
        lower.numerics.reconstructionSolver = ReconstructionSolverSettings{};
        lower.numerics.firstOrderConvection = level > 0;
        lower.numerics.cfv.maxOrder = 1;
        const auto &coarse = fine.implicit.multigrid;
        lower.numerics.p1Limiter = coarse.coarseGradientLimiter.empty() ? (coarse.coarseGradientBarth ? "Barth" : "none")
                                                                        : coarse.coarseGradientLimiter;
        lower.numerics.limiter = lower.numerics.p1Limiter;
        lower.coarseGradientPositivity = fine.equation.system == "compressible" &&
                                         fine.implicit.multigrid.coarseGradientPositivity;
        return lower;
    }

    PolynomialMultigrid::PolynomialMultigrid(const FiniteVolume &fine, EquationDofs &state,
                                             NonlinearSolver &solver, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream, const DomainSettings &settings,
                                             std::optional<Physics::Chemistry::ChemicalWorkerPool> workers)
    {
        MPI::LocalStage(MPIInfo(fine.Metrics().Communicator()), [&]
                        { _data = std::make_shared<Data>(fine, state, solver, settings); });
        _data->Build(engine, stream, settings, workers);
    }
    PolynomialMultigrid::PolynomialMultigrid(
        const FiniteVolume &fine,
        EquationDofs &state, NonlinearSolver &solver,
        DomainExecutionContext context, const DomainSettings &settings)
    {
        MPI::LocalStage(MPIInfo(fine.Metrics().Communicator()), [&]
                        { _data = std::make_shared<Data>(fine, state, solver, settings); });
        _data->executionOwner.emplace(context);
        _data->Build(context.Engine(), context.ComputeStream(), settings, context.ChemicalWorkers());
    }
    namespace
    {
        const FiniteVolume &CheckedLegacyGeometry(const ssp<Geom::UnstructuredMesh> &mesh, const FiniteVolume &fine)
        {
            MPI::LocalStage(MPIInfo(fine.Metrics().Communicator()), [&]
                            { DNDS_check_throw_info(!fine.PreparedGeometry().IsCartesian() && mesh &&
                                                        mesh == fine.PreparedGeometry().UnstructuredOwner(),
                                                    "polynomial multigrid mesh differs from the fine plan's prepared geometry"); });
            return fine;
        }
    }
    PolynomialMultigrid::PolynomialMultigrid(ssp<Geom::UnstructuredMesh> mesh, const FiniteVolume &fine, EquationDofs &state,
                                             NonlinearSolver &solver, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream,
                                             const DomainSettings &settings, std::optional<Physics::Chemistry::ChemicalWorkerPool> workers)
        : PolynomialMultigrid(CheckedLegacyGeometry(mesh, fine), state, solver, engine, std::move(stream), settings, std::move(workers)) {}

    PolynomialMultigrid::PolynomialMultigrid(ssp<Geom::UnstructuredMesh> mesh, const FiniteVolume &fine, EquationDofs &state,
                                             NonlinearSolver &solver, DomainExecutionContext context, const DomainSettings &settings)
        : PolynomialMultigrid(CheckedLegacyGeometry(mesh, fine), state, solver, std::move(context), settings) {}
    NonlinearIterationReport PolynomialMultigrid::Solve(const EquationDofs &source, real mass, real rhsScale, real time, int stage,
                                                        NonlinearSolveControl control)
    {
        auto session = _data->fineSolver.ReserveForMultigrid();
        return _data->Solve(source, mass, rhsScale, time, stage, std::move(control));
    }
    NonlinearSession PolynomialMultigrid::PrepareSolve(
        const NonlinearSolveSetup &setup, const EquationDofs &source,
        real mass, real rhsScale, real time, int stage,
        NonlinearSolveControl control)
    {
        struct Lifetime
        {
            std::shared_ptr<Data> data;
            Runtime::SessionAccess::Lease session;
        };
        auto lifetime = std::make_shared<Lifetime>(
            Lifetime{_data, _data->fineSolver.ReserveForMultigrid()});
        return _data->Start(setup, source, mass, rhsScale, time, stage,
                            std::move(control), std::move(lifetime));
    }
    NonlinearIterationReport PolynomialMultigrid::ApplyCycle(
        const EquationDofs &source, real mass, real rhsScale, real time, int stage, real pseudoCFL,
        OptionalRef<const EquationDofs> rate, OptionalRef<const Runtime::Array<real>> derivative)
    {
        auto session = _data->fineSolver.ReserveForMultigrid();
        return _data->ApplyCycle(source, mass, rhsScale, time, stage, pseudoCFL, rate, derivative);
    }
    void PolynomialMultigrid::UpdateLinearLimits(const ImplicitSettings &fine)
    {
        for (size_t i = 0; i < _data->coarse.size(); ++i)
        {
            auto &level = *_data->coarse[i];
            auto controls = level.discrete.Settings().implicit;
            controls.linear = fine.ResolveCoarseLevel(index(i + 1)).linear;
            level.solver->UpdateImplicitSettings(controls);
        }
    }

    index PolynomialMultigrid::CoarseLevelCount() const
    {
        return index(_data->coarse.size());
    }
    NonlinearIterationReport PolynomialMultigrid::ApplySchedule(
        const std::vector<Multigrid::FASOperation> &steps, const EquationDofs &source,
        real mass, real rhsScale, real time, int stage, real pseudoCFL)
    {
        auto session = _data->fineSolver.ReserveForMultigrid();
        return _data->ApplyCycle(source, mass, rhsScale, time, stage, pseudoCFL, {}, {}, std::cref(steps));
    }
    void PolynomialMultigrid::SetBoundaryInputs(const BoundaryInputs &input)
    {
        auto session = _data->fineSolver.ReserveForMultigrid();
        _data->SetBoundaryInputs(input);
    }
    std::function<void(const BoundaryInputs &)>
    PolynomialMultigrid::PrepareBoundaryInputBinding() const
    {
        using Receiver = std::pair<FiniteVolume, std::shared_ptr<FiniteVolume::Workspace>>;
        std::vector<Receiver> receivers;
        receivers.reserve(_data->coarse.size());
        for (const auto &level : _data->coarse)
            receivers.emplace_back(level->discrete, level->workspace);
        // Retain only receiver resources. Capturing the hierarchy would also
        // retain its execution context and form a cycle when this binding is
        // stored in that context's pending interface dependency.
        return [receivers = std::move(receivers)](const BoundaryInputs &input)
        {
            for (const auto &receiver : receivers)
                receiver.first.SetBoundaryInputs(*receiver.second, input);
        };
    }
    std::pair<size_t, index> PolynomialMultigrid::ScratchPoolStatistics() const
    {
        const auto *pool = _data->scratchPool.get();
        return pool ? std::pair<size_t, index>{pool->RetainedBytes(), pool->PeakBorrows()} : std::pair<size_t, index>{0, 0};
    }
}
