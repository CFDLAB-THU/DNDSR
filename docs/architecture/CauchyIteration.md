# Cauchy execution from the CLI to one mean update

These diagrams follow the production C++ driver. Read downward for execution
order. A box can submit work to a stream and return before the numerical work
completes. An observation, halo dependency or collective is shown at the point
where its result matters. The [kernel dispatch diagrams](CauchyDispatch.md)
expand the numerical operators.

## Owners and lifetimes

Solid edges indicate ownership or retained handles. Dotted edges indicate a
call or a borrow. The group and its domain sessions live for one implicit
stage group. In particular, the policy has a longer lifetime than a session.

```mermaid
flowchart TD
    CLI["cauchy CLI"] --> Sim["Simulation"]
    CLI --> IO["RunControl / ControlServer / OutputCoordinator"]
    Sim --> Placement["DomainPlacement and control reductions"]
    Sim --> Policy["UpdatePolicy"]
    Sim --> Iface["Optional InterfaceCoupling and ConnectedPressureGauge"]
    Sim --> Rank["Optional RankLinearSystem<br/>active rows of all local domains"]
    Sim --> Dom["Domain on each participating rank"]
    Dom --> Problem["DomainProblem"]
    Dom --> State["DomainState"]
    Dom --> Exec["DomainExecution"]
    Problem --> FV["EquationSystem, admissibility, FiniteVolume<br/>mesh, CFV plans, BC and flux policies"]
    State --> Values["EquationDofs, ReconstructionState,<br/>EquationTimeStepper and method history"]
    Exec --> Runtime["DomainExecutionContext<br/>EagerEngine and compute / communication streams"]
    Exec --> Work["FiniteVolume::Workspace<br/>temporary gradients, auxiliaries and interface bindings"]
    Exec --> NL["NonlinearSolver / optional PolynomialMultigrid"]
    NL --> Linear["LinearProblemContext and DofLinearSolver"]
    Sim -.->|creates for group| Sessions["NonlinearSolveGroup and local NonlinearSessions"]
    Policy -.->|drives| Sessions
    Sessions -.->|numerical callbacks| NL
    Sessions -.->|prepared rows for rankLocal| Rank
    IO -.->|observes and requests output| Sim
```

[Simulation](../../src/Cauchy/Core/Simulation.hpp) · [Domain owners](../../src/Cauchy/Core/DomainComponents.hpp) · [Solve resources](../../src/Cauchy/Implicit/NonlinearSolver.cpp).

## Step and stage dispatch

```mermaid
flowchart TD
    Start["ResolveCollective → ResolveRestartConfiguration if restarting<br/>Construct Simulation → ReadCheckpoint if requested"] --> Budget["PreparePhysicalInterval<br/>reassemble fitted meshes at an expired interval"]
    Budget --> Step["CLI selects a bounded dt and calls BeginAttempt"]
    Step --> S["Simulation::Advance<br/>prepare optional immersed trial, then Domain::BeginStep"]
    S --> G["Domain::PrepareGroup<br/>Agree on group shape and stage times"]
    G --> If["For coupled domains: prepare predictor and refined interface packets per slot"]
    If --> T{"Time group"}
    T -->|explicit| E["Domain::ApplyExplicitGroup"]
    T -->|one implicit stage| I["Domain::PrepareGroupSolve<br/>NonlinearSolver::PrepareSolve or PolynomialMultigrid::PrepareSolve"]
    T -->|two coupled stages| D["Domain::CreateCoupledNonlinearSession"]
    I & D --> Policy["SolveNonlinearGroup → UpdatePolicy::Solve"]
    Policy --> F["Domain::FinishGroupSolve"]
    E & F --> End["Domain::CompleteGroup"]
    End -->|more groups| G
    End -->|last group| C["Refresh accepted interface traces if needed<br/>Reserve every candidate, then CommitCandidate"]
    C --> Out["OutputCoordinator::CompleteAcceptedStep"]
    Out -->|more work| Budget
```

On a recoverable rejection the solver discards the trial, and the CLI retries
with half the physical step within the configured retry limit. Steady solves
advance the correction history while keeping physical time fixed.
[CLI](../../app/Cauchy/cauchy.cpp) · [Fitted intervals](../../src/Cauchy/Core/Simulation_Overset.cpp) · [Immersed trials](../../src/Cauchy/Core/Simulation_Immersed.cpp) · [Stage coordination](../../src/Cauchy/Core/Simulation_Advance.cpp) · [Domain stage factories](../../src/Cauchy/Core/Domain.cpp).

## Single-stage nonlinear update

This is the loop used for an implicit ESDIRK stage and for the steady Orion
corrections. The expanded numerical callbacks show the ordinary finest-level
solver. The configured polynomial multigrid alternative is described below.

```mermaid
flowchart TD
    A["SingleStageImplicitPolicy::Solve<br/>group.BeginIteration → RefreshInterfaces, slot 0"] --> B["group.ObserveAll: SubmitObservation for every local session"]
    B --> FV["EvaluateSpatial → FiniteVolume::ExecuteImpl → EvaluateImpl<br/>face fluxes and volume sources"]
    FV --> Def["NonlinearOperators::SubmitDefect<br/>assemble stage defect and submit norm reduction"]
    Def --> Measure["Observe each local session<br/>observe spatial checks and norms, publish auxiliary values,<br/>update residual and reconstruction stopping criteria"]
    Measure --> Agree["group.FinishInterfaces → AgreeTerminal"]
    Agree --> Q{"All domains terminal?"}
    Q -->|yes| Pub["group.PublishIteration"]
    Q -->|no| Active["group.Correct"]
    Active --> Choice{"Correction provider"}
    Choice -->|ordinary| Tau["PreparePseudoTime<br/>spectral pseudo-step and configured RHS positivity"]
    Tau --> J["FiniteVolume::PrepareJacobian<br/>flux and source linearization plus time diagonal"]
    J --> L["DofLinearSolver::Solve on the mean-system defect"]
    L --> U["ApplyCorrectionImpl → NonlinearOperators::ApplyCorrection<br/>relax and limit increment, validate and publish trial means"]
    Choice -->|polynomial multigrid| MG["ApplyCycle: finest/coarse nonlinear corrections"]
    Choice -->|rankLocal| R["Collect domain rows, apply RankLinearSystem::Correct<br/>and scatter increments to local domains"]
    U & MG & R --> Pub
    Pub -->|continue| A
    Pub -->|terminal or interrupted| Exit["Return group result to Simulation"]
```

`ObserveAll` has two passes. It submits all local-domain observations, then
visits the sessions to consume their results. The domain computes its own
norms; `AgreeTerminal` agrees termination across the simulation. Reaching
the iteration cap can make a session terminal with its convergence flag
false. For DIRK a terminal observation can supply the stored stage rate.
`PublishIteration` handles the connected-pressure projection when configured,
the correction-boundary stop request and each session's iteration publication.
[Policy loop](../../src/Cauchy/Implicit/UpdatePolicy.cpp) · [Session and group operations](../../src/Cauchy/Implicit/NonlinearSolve.cpp) · [Correction callbacks](../../src/Cauchy/Implicit/NonlinearSolver.cpp).

## Coupled DITR update

```mermaid
flowchart TD
    A["DITRSequential2StagePolicy::Solve → BeginIteration"] --> M["AdvanceCoupledStage 0<br/>refresh intermediate traces, optionally correct, finish the rate and exchange"]
    M --> E["AdvanceCoupledStage 1<br/>refresh endpoint traces, optionally correct, finish the rate and exchange"]
    E --> O["ObserveAll<br/>measure the method's coupled stopping residual"]
    O --> P["FinishDITRIteration<br/>agree on termination and any confirmations, then publish"]
    P -->|continue| A
    P -->|finished| X["Return to stage controller"]
```

The first slot uses `t + time.ditr.fraction * dt` and the second uses
`t + dt`. Round zero evaluates both rates at those times. Subsequent
per-domain corrections use `CorrectOnce` or `ApplyCycle` with the method's
cached rate. [Rank-local correction](CauchyImplicit.md#multidomain-correction)
collects both updating and held domains for each slot. Identity rows keep
held means fixed while their donors remain available. The endpoint consumes
the intermediate rate from this iteration. With
`stageFrozen` coupling both stage packets remain fixed. With
`nonlinearIteration` the policy posts a separate refresh for each slot.
[DITR callbacks](../../src/Cauchy/Core/Domain_ImplicitStep.cpp) · [Policy ordering](../../src/Cauchy/Implicit/UpdatePolicy.cpp).

## Spatial evaluation and halo dependencies

```mermaid
flowchart TD
    A["FiniteVolume::EvaluateImpl<br/>bind workspace and reconstruction state"] --> H["Post mean halo; optionally start first coefficient halo"]
    H --> I["Run eligible interface-independent work<br/>import receiver packet before reading interface values"]
    I --> B["SubmitBoundary / SubmitMeanGradientBoundary<br/>prepare requested gradients and auxiliary quantities"]
    B --> F{"Face representation"}
    F -->|P0| M["Use cell means"]
    F -->|direct P1| P["Prepare shared direct gradient<br/>apply configured gradient limiter and gradient PP"]
    F -->|VR| V["Prepare shared P1 if needed<br/>build LVR target and gate if enabled → VR sweeps"]
    V --> W["Configured modal WBAP → polynomial PP → optional RANS P1 overlay"]
    M & P & W --> X["Post required finalized coefficient or gradient transfers"]
    X --> C{"execution.overlap"}
    C -->|on| Core["SubmitRHS → SubmitVolumeSource for Core"]
    Core --> Wait["Await required transfers"]
    C -->|off| All["Await required transfers"]
    Wait --> Hdep["SubmitRHS → SubmitVolumeSource for HaloDependent"]
    All --> O["SubmitRHS → SubmitVolumeSource for All"]
    Hdep & O --> Y["Queue residual consumer; publish checks and auxiliary provenance at observation"]
```

The first coefficient exchange can start alongside the means for ordinary
relaxation with overlap and a positive sweep count. LVR requires its target
and gate first. A P0 RANS calculation can still need a physical gradient for
sources. An MPI core cell can touch an interface, so its boundary-consuming
work still waits for the receiver packet. Gradient-dependent auxiliary
preparation is used for two-equation RANS and DES dissipation.
[FV schedule](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp) · [Transfer dependencies](../../src/Cauchy/Core/OperatorSchedule.hpp).

## Interface refresh inside a stage

```mermaid
flowchart TD
    A["group.RefreshInterfaces for the current slot"] --> M{"Coupling policy"}
    M -->|no interfaces| N["Continue local domain solve"]
    M -->|stageFrozen| F["Reuse predictor/refined stage packet prepared by Simulation"]
    M -->|nonlinearIteration| P["PrepareInterface on local donors<br/>InterfaceCoupling::BeginValueRefresh"]
    P --> D["Sample donor fields and transfer results<br/>retain completion event and receiver rows"]
    D --> B["Domain::SetEvaluationDependency on receivers"]
    B --> O["Finest FV evaluation can submit interface-independent auxiliary work"]
    O --> W["OperatorSchedule::PublishAfter waits on the receiver event<br/>complete publication, then bind packet"]
    F & W --> C["Boundary-consuming spatial or correction operators"]
    C --> End["group.FinishInterfaces at the policy boundary"]
```

The controller supplies one donor refresh per configured round. Nested calls
on the finest level acquire the published dependency. DITR keeps separate
intermediate and endpoint packets. Each domain still owns its local mean and
coefficient halo exchanges. [Refresh and receiver binding](../../src/Cauchy/Core/Simulation_Advance.cpp) · [FV consumers](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp).
