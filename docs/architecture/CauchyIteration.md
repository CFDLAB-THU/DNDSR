# Cauchy execution from the run controller to one mean update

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
    CLI["cauchy CLI"] --> Driver["RunSimulation"]
    Python["pyCauchy"] --> Driver
    Driver --> Sim["Simulation"]
    Driver --> IO["RunControl / ControlServer / OutputCoordinator"]
    Sim --> Lanes["RankExecution<br/>one EagerEngine, compute and communication lanes"]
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
    Exec --> Runtime["DomainExecutionContext"]
    Runtime -->|shared owner| Lanes
    Sim --> Batch["SpatialBatch<br/>prepared routes and reduction slots"]
    Batch -.->|borrows| Lanes
    Exec --> Work["FiniteVolume::Workspace<br/>temporary gradients, auxiliaries and interface bindings"]
    Exec --> NL["NonlinearSolver / optional PolynomialMultigrid"]
    NL --> Linear["LinearProblemContext and DofLinearSolver"]
    Sim -.->|creates for group| Sessions["NonlinearSolveGroup and local NonlinearSessions"]
    Policy -.->|drives| Sessions
    Sessions -.->|numerical callbacks| NL
    Sessions -.->|prepared rows for rankLocal| Rank
    Sessions -.->|independent rows| Independent["IndependentLinearSystems"]
    Independent --> Linear
    IO -.->|observes and requests output| Sim
```

[Simulation](../../src/Cauchy/Core/Simulation.hpp) · [Domain owners](../../src/Cauchy/Core/DomainComponents.hpp) · [Solve resources](../../src/Cauchy/Implicit/NonlinearSolver.cpp).

[DomainPlacement](../../src/Cauchy/Core/DomainPlacement.cpp) creates a
separate communication context for each local domain. These contexts
isolate message matching. The domains share the rank engine. One blocking
`MPI_Comm_create_group` establishes each distinct ordered membership at
startup. Repeated memberships obtain private contexts in doubling rounds.
Each available parent issues at most one `MPI_Comm_idup` in a round.
All independent parents post before the wait.

### Mesh ingress and replay

[ReadDomainGeometries](../../src/Cauchy/Core/DomainMesh.cpp) admits the
ordered slots on the supplied control group. A rank outside a mesh group
keeps an empty slot and participates in control decisions. Fresh trees,
configured Cartesian archives and embedded checkpoint images share a
ghost discovery round. The controller calls
`StaticMeshBatch::Round::Submit`, runs `PrepareNativeDomains` for the
unstructured inputs, then calls `Wait` before consuming tree publications.
The same ordering applies to partition-only construction with fitted sizing.
The final FG size constraints depend on both sets of inputs.

Submission includes the work needed to identify the final leaf contacts.
File access, initial refinement, balance and checks with a data dependency
can complete inside this phase. The overlap window starts with the final
tree ghost requests. A detached candidate owns those requests through the
native read, partition, reorder and ghost work. On coordinated rejection
it drains matched traffic before releasing buffers. A successful join
publishes the spaces and preserves the solid mask supplied by an embedded
image. Local checkpoint readers return field data to the batch controller,
which coordinates pressure offsets and stage restoration.

### Local error reporting

Lease acquisition releases unmodified local writes before rethrowing.
Checkpoint readers validate metadata and return compatibility decisions.
Malformed warm-state JSON in production propagates to the enclosing
checkpoint stage. An ordinary incompatible guess requests a cold start
for its own slot.

CPU and CUDA time-stage arithmetic observe the producer prefix and report
a failing row or quadrature point locally. The explicit stage controller
and physical-step selector own production termination if a peer may
already have entered the next collective. The success path adds no vote.
Recoverable numerical step rejection still follows the shared decision.

### Reduction lifetimes

For nonlinear observations, the domain fills `LocalNorm::_partial` on
the compute device. A `LocalNormSlots` entry points to that local result.
It carries no communication request. `SpatialBatch` maps each contribution
to a domain and stage in a reusable `PackedSums` table. The table retains
the local and global arrays, offsets and provider binding. Presence counts
distinguish absent members from zero contributions.

`PackedSums::Combine` records the compute prefix and submits one collective
on the communication lane. CPU MPI creates a pending operation for that
submission. Runtime retains the source and destination leases and the
controller progresses the request until completion. The controller waits
explicitly at the common decision, validates the result and calls
`LocalNorm::Publish`. Readers consume their own slice before reuse.
The device providers use their own progress mechanisms behind the same
binding. Small host decisions can instead reduce temporary spans in place
and complete before the function returns. They have no persistent request.

### Finite-volume preparation across mesh kinds

[FiniteVolumePreparation](../../src/Cauchy/Discretization/FiniteVolume.cpp)
keeps the same slot order through initial setup, migration and rebuilding.
An absent slot contributes no domain operation. Its rank still participates
in the common control decisions. A member with no owned rows must service
the routes for that membership.

1. Each local candidate describes its metric inputs.
   [BuildMixed](../../src/CFV/Prepare/FiniteVolumePlan.cpp) admits the
   required contexts and compact numbering. Local assembly produces
   cell geometry and row descriptions. Migrated parent rows must arrive
   before computing dependent penalties. The provider submits the halo
   route checks for both mesh kinds before joining them.
2. If a first-layer mask or smoothing pass is required, the controller
   submits the ready payloads together. Independent Cartesian wall
   samples can run while those payloads are outstanding. Rejection drains
   the posted round before returning. Later smoothing passes require
   their predecessors' values.
3. [BuildOperators](../../src/CFV/Prepare/FiniteVolumePlan_Reconstruction.cpp)
   registers parent imports, exchanges them, then assembles local gradients
   and VR operators. The packed diagnostic count sum and condition maximum
   start together. A second reduction selects the smallest reported ID
   among ties at each maximum. Unstructured meshes use original cell IDs.
   Cartesian meshes use global rows in the current numerical numbering.
4. The controller admits boundary usage and sampling imports before
   publication. For stationary body-fitted walls,
   [BuildWallRayBatch](../../src/Cauchy/Boundary/WallRaySearch.cpp)
   advances all participating meshes by partition crossing depth.
   After the last crossing, the controller returns hits and sends
   donor requests. Local archive readers contribute to the same route
   admission. Each rank enters every control round even if its local
   ray queue is empty. CUDA placement reuses those tables and routes.
5. For NCCL, the rank controller [admits the requested providers](../../src/DNDS/Runtime/Communication/NCCLTransfer.cpp)
   and fixed reduction tables as one batch. Newly required communicators
   initialize inside one NCCL group. A recut can retain a compatible
   communicator while binding fresh tables for the new epoch. The
   standalone host API can defer provider creation until device placement.
6. [SpatialPreparation](../../src/Cauchy/Discretization/FiniteVolume_WorkspaceFactory.cpp)
   includes fitted station fields and immersed station, gradient and
   physical-site result routes in the same binding batch as cell halos.
   Immersed geometry preparation requires one tree spanning the control
   group. The controller admits the sampling mode and heights before
   entering its sparse receiver search once. Neither wall-column provider
   runs on a moving fitted FG/BG update.

During initial admission of independent Cartesian ACM domains,
[FindActiveComponentsBatch](../../src/Geom/Cartesian/CartesianActiveComponents.cpp)
contracts local regions and exchanges their labels over a common sparse
route. Each round combines progress flags across slots. A settled mesh
retains its labels until the last participating mesh has settled.
Component counts and pressure anchors are checked separately per domain.
Fitted interfaces have a separate connected-pressure analysis.

The solver lends its rank engine and communication stream. Standalone
construction uses the same metric batch and creates a temporary CPU
lane only when a field halo requires it. A controller that completes
an entire mesh kind before starting another can serialize ranks even
without a loop over domains. The communication checker's
[phase witnesses](../../scripts/diagnostics/runtime_check/README.md)
identify possible waits. The mixed MPI tests check actual posting order.

## Step and stage dispatch

```mermaid
flowchart TD
    Start["ResolveCollective → ResolveRestartConfiguration if restarting<br/>Construct Simulation → ReadCheckpoint if requested"] --> Budget["PreparePhysicalInterval<br/>reassemble fitted meshes at an expired interval"]
    Budget --> Step["Simulation::SelectPhysicalStep<br/>spectral and positivity limits, then output snapping and BeginAttempt"]
    Step --> S["Simulation::Advance<br/>prepare optional immersed trial, then StageCoordinator::Begin"]
    S --> G["StageCoordinator::PrepareGroup<br/>collect local group descriptions and agree on stage times"]
    G --> If["For coupled domains: prepare predictor and refined interface packets per slot"]
    If --> T{"Time group"}
    T -->|explicit| E["StageCoordinator::Explicit<br/>batch SSPRK work or defer the DIRK rate to Complete"]
    T -->|one implicit stage| I["Domain::PrepareGroupSolve<br/>NonlinearSolver::PrepareSolve or PolynomialMultigrid::PrepareSolve"]
    T -->|two coupled stages| D["Domain::CreateCoupledNonlinearSession"]
    I & D --> Policy["SolveNonlinearGroup → UpdatePolicy::Solve"]
    Policy --> F["Domain::FinishGroupSolve"]
    E & F --> End["StageCoordinator::Complete<br/>check stage rates before completing local history"]
    End -->|more groups| G
    End -->|last group| C["Refresh accepted interface traces if needed<br/>Reserve every candidate, then CommitCandidate"]
    C --> Out["OutputCoordinator::CompleteAcceptedStep"]
    Out -->|more work| Budget
```

[StageCoordinator](../../src/Cauchy/Core/StageCoordinator.hpp) owns the physical
group loop for both simulation and standalone calls. It reads domain slots
again after a solve that may replace their contents. A control-only rank
participates in decisions with empty numerical inputs. The simulation primes
the packets and selects one update policy for the whole ready group.

Domain slots are indexed in configuration order. The ordered rank lists
refer to the supplied simulation communicator. A nonmember has no domain,
no numerical arrays and no domain halo. A member with zero owned cells
still services the domain's prepared routes. Both can supply identities
to a controller decision. Retained placement supports disjoint and
overlapping lists. Joint weighted SFC placement requires a common ordered
group for all participating meshes.

The parent validates the ordered membership descriptor once. Only members
enter `MPI_Comm_create_group` for a domain. Preparation providers follow
the same slot order on overlapping memberships. Each provider must agree
its own outcome before returning. The simulation retains the first error
while servicing later memberships, then agrees on the whole phase.

DITR exposes its initial rate buffer before either stage guess can be used.
The controller prepares all required RHS inputs, evaluates them together,
and checks the initial algebraic rates before publishing the guesses. An
exact resume retains its saved rates. A mapped immersed rate has already
been checked on the previous support. DIRK exposes its stage rate at group
completion. Only an explicit DIRK stage needs a new RHS there. For an
implicit DIRK stage, the terminal observation stores the rate and joins
its producer. `StageCoordinator::Complete` checks that rate before any
[moving-wall history extension](DITR.md#moving-wall-stage-rates) and
finishes the group only after the extension returns.

For SSPRK, `StageCoordinator` evaluates the residuals together, collects
local counts, minima and endpoint safety flags, then agrees a separate
blend for each domain. The [time-stage operators](../../src/Cauchy/Core/TimeStageOperators.hpp)
borrow a [LocalCompute](../../src/DNDS/Runtime/Execution/LocalCompute.hpp)
lane for owned-row arithmetic. This also applies to the local CFL minimum
and physical-step positivity forecast. The controller orders incoming
data and owns the distributed decisions. The operators can wait for their
own compute prefix to read status or scalar results. On CUDA these
observations return compact summaries to the host.

On a recoverable rejection the solver discards the trial, and the CLI retries
with half the physical step within the configured retry limit. Steady solves
advance the correction history while keeping physical time fixed.
[CLI](../../app/Cauchy/cauchy.cpp) · [Fitted intervals](../../src/Cauchy/Core/Simulation_Overset.cpp) · [Immersed trials](../../src/Cauchy/Core/Simulation_Immersed.cpp) · [Stage coordination](../../src/Cauchy/Core/Simulation_Advance.cpp) · [Domain stage factories](../../src/Cauchy/Core/Domain.cpp).

### Transfer across an interval boundary

For a fitted change of support, the
[overset transition](../../src/Geom/TreeOverset/OversetTransition.hpp)
submits the joined FG activity exchange, builds the two BG transfer
directions, then consumes the FG result. The round retains its mask
leases and payloads until completion. Donor queries use the resulting
transitions after that join.

During a fitted update, the accepted donors stay alive through
reconstruction, transfer and receiver admission. `SpatialBatch` schedules
their halos and reconstruction together. Each source evaluates only its
own query points. `CellAverageTransferPlan` uses the supplied coupling
rank order for every route. It combines material copies and the return
of quadrature samples in one row transfer, preserving direct contributions
before sampled contributions in each donor slot. Only the assembled
receiver decides whether the new state is admissible. A rejected point
can trigger a coordinated retry with constant donors.

Integer pressure-component labels use the same transport with an exact
agreement check. A pure owner change can also transfer warm fields. The
descriptor includes each physical field width and any limiter history.
Different widths use ragged rows during transfer. Each recipient recovers
the original dense table shape. The sampling callback must be local.
The immersed regrid path prepares its accepted spatial publication before
entering this callback. See [cell transfer](../../src/CFV/Transition/CellAverageTransfer.hpp).

### Reporting boundaries

`HistoryBatch` combines scalar observations by domain at the end of
each sampled nonlinear round and at accepted-step reporting. For bounds,
the local pair is `(-minimum, maximum)`. A single maximum reduction and
sign change recover both extrema. A missing face trace on a participating
owner suppresses an incomplete nonlinear integral. At an accepted
endpoint, a stale cache on any member requests a refresh on the entire
group. All requested groups enter one zero-sweep spatial batch. The
observation borrows idle trial and step-start storage, preserving the
accepted state, solver residual and reconstruction diagnostics. A warm-only
restart can require detached reconstruction buffers. All ranks enter their
preparation together, including those with no warm slot of their own.
The controller copies the warm guess and finalizes it for observation.
Physical IBM loads use [physical wall quadrature](CartesianImmersedWall.md)
and a single-domain cache. A request for both force history and wall output
captures the site values once and reuses their integrated loads.

[Observation controller](../../src/Cauchy/Core/HistoryBatch.cpp) · [Output coordinator](../../src/Cauchy/IO/OutputCoordinator.cpp).

## Single-stage nonlinear update

This is the loop used for an implicit ESDIRK stage and for the steady Orion
corrections. The expanded numerical callbacks show the ordinary finest-level
solver. The configured polynomial multigrid alternative is described below.

```mermaid
flowchart TD
    A["SingleStageImplicitPolicy::Solve<br/>group.BeginIteration → RefreshInterfaces, slot 0"] --> B["group.ObserveAll: SubmitObservation for every local session"]
    B --> FV["SpatialBatch evaluates ready spatial rows<br/>face fluxes and volume sources"]
    FV --> Def["NonlinearOperators::SubmitDefect produces local sums<br/>the group combines observation slots"]
    Def --> Measure["Observe each local session<br/>observe spatial checks and norms, publish auxiliary values,<br/>update residual and reconstruction stopping criteria"]
    Measure --> Agree["group.FinishInterfaces → AgreeTerminal"]
    Agree --> Q{"All domains terminal?"}
    Q -->|yes| Pub["group.PublishIteration"]
    Q -->|no| Active["group.Correct"]
    Active --> Choice{"Correction provider"}
    Choice -->|standalone| Tau["PreparePseudoTime<br/>spectral pseudo-step and configured RHS positivity"]
    Choice -->|independent matrices| I["IndependentLinearSystems::Correct<br/>batch forecasts, linear actions and candidates"]
    Tau --> J["FiniteVolume::PrepareJacobian<br/>flux and source linearization plus time diagonal"]
    J --> L["DofLinearSolver::Solve on the mean-system defect"]
    L --> U["ApplyCorrectionImpl → NonlinearOperators::ApplyCorrection<br/>relax and limit increment, validate and publish trial means"]
    Choice -->|polynomial multigrid| MG["ApplyCycle: finest/coarse nonlinear corrections"]
    Choice -->|rankLocal| R["Collect domain rows, apply RankLinearSystem::Correct<br/>and scatter increments to local domains"]
    U & I & MG & R --> Pub
    Pub -->|continue| A
    Pub -->|terminal or interrupted| Exit["Return group result to Simulation"]
```

`ObserveAll` submits all local-domain observations and combines the local
sums before visiting sessions to consume their results. Each session
computes its own norms. `AgreeTerminal` agrees termination across the simulation. Reaching
the iteration cap can make a session terminal with its convergence flag
false. For DIRK a terminal observation can supply the stored stage rate.
`PublishIteration` handles the connected-pressure projection when configured,
the correction-boundary stop request and each session's iteration publication.
The output controller reads the published cursors once the group is ready.
An internal snapshot captures the trial before any pending redistribution.
The controller drains outstanding file work before replacing the mesh.
[Policy loop](../../src/Cauchy/Implicit/UpdatePolicy.cpp) · [Session and group operations](../../src/Cauchy/Implicit/NonlinearSolve.cpp) · [Correction callbacks](../../src/Cauchy/Implicit/NonlinearSolver.cpp).

## Independent implicit matrices

The `perDomain` policy gives each domain its own Jacobian and linear stopping
decision. A simulation uses the same group controller for one or many
independent implicit systems. Direct construction of a standalone `Domain`
keeps that domain's solver checks even when the caller supplies settings
resolved by a simulation.
[Linear preparation](CauchyImplicit.md#independent-linear-preparation)
binds solver inputs at initialization and redistribution. The group
prepares all correcting rows, including the local positivity forecasts,
then assembles each system from its own state. Each domain supplies its
prepared bindings. Held domains still serve interface donors.

`LinearBatch` submits all ready halo inputs before waiting on consumers.
Core matrix rows may execute during exchange. The middle SGS exchange
depends on completion of the forward sweeps. Local Jacobi sweeps continue
to reuse frozen remote values. GMRES exposes the next matrix action,
preconditioner or product request. A common sum table keeps separate slots
for the active product prefixes, with a membership count in every slot.
Each system decides whether to restart or stop from its own numbers.
Component scaling also has one slot per system.

The controller checks candidate means before publication. For DITR this
happens for the midpoint first, then for the endpoint. A rank-local
coupled graph uses the same linear iteration driver with one system.
Single-system callers retain the direct `Solve` entry point.

### Polynomial hierarchies

`PolynomialBatch` visits levels in depth order on descent and reverse
depth order on ascent. The schedule comes from the common configuration.
Each local `PolynomialVisit` exposes requests from the same FAS cycle used
by a single domain. A cached rate can satisfy a smoother without another
evaluation. New fine and coarse operator values go through `SpatialBatch`
with their original domain slots. The correction controller admits the
prolongated increments before the next smoother starts.

All domains use the same depth, cycle schedule, coarse rate reuse
and effective smoothing counts. The controller reads one admitted schedule for each level.
An independently converged domain holds its state while peers finish.
A rank outside a domain's placement creates no visit, halo or matrix for it.
It still participates in the simulation's control rounds. A domain
member with zero owned rows keeps its bindings and contributes neutral
values where appropriate.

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
corrections use the method's cached rate. Independent systems prepare
their rows together. Standalone solvers use `CorrectOnce` or `ApplyCycle`.
[Rank-local correction](CauchyImplicit.md#multidomain-correction)
collects both updating and held domains for each slot. Identity rows keep
held means fixed while their donors remain available. The endpoint consumes
the intermediate rate from this iteration. With
`stageFrozen` coupling both stage packets remain fixed. With
`nonlinearIteration` the policy posts a separate refresh for each slot.
[DITR storage and rate evaluation](DITR.md#ownership-and-execution-contract)
· [Stage bindings](../../src/Cauchy/Core/Domain_ImplicitStep.cpp)
· [Policy ordering](../../src/Cauchy/Implicit/UpdatePolicy.cpp).

## Spatial evaluation and halo dependencies

```mermaid
flowchart TD
    A["FiniteVolume::EvaluateImpl<br/>bind workspace and reconstruction state"] --> H["Post mean halo with any projected trace pull and eligible first coefficient halo"]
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

### Projected immersed traces

The CPU [projected ACM path](CartesianImmersedWall.md#scope) keeps the
face fit, donor table and transfer binding in the reconstruction state.
Each stage checks its bound mean storage locally. It reuses the sampling
plan at the same physical time. A stationary imported wall with prepared
surface support also permits reuse across times. A new reconstruction
or a time change outside that exception requires collective preparation.
The first use can therefore include projection, donor search and binding.

When a moving IBM stage needs different support, the stage controller
calls `BindMovingStage` directly for the single full-membership tree.
The new workspace and reconstruction use one binding batch. The domain
visit and the migration publication only check that the DITR midpoint
owns the expected mean storage.

For spatial residuals the controller posts the donor pull with the
mean halos. A replacement binding becomes current only after the
round is admitted. After the transfers and a local compute fence,
`ImmersedTrace::ApplyReady` fits fresh values into the current workspace
before the dependent core work. Midpoint and endpoint can share that
workspace while retaining separate bindings. The standalone trace
evaluator still prepares, posts and waits synchronously. Stationary
reconstruction uses its own shifted wall sites.

### Stationary immersed wall columns

Both direct FV construction and resolved configurations use the same
[sampling checks](../../src/Cauchy/Config/WallSampling.hpp). Fixed heights
apply only to equilibrium sampling on a single stationary reconstructed
IBM tree. Fitted rays and their archives accept cell centers only.

The [spatial controller](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp)
owns each exchange. The [local operators](../../src/Cauchy/Discretization/ImmersedColumns.hpp)
borrow a compute lane and the station fields. They have no transfer bindings.

1. Cell-center and fixed-ray samples share the ordinary mean halo round.
   Each reconstruction state binds its own mean allocation and compact
   receive rows, including a detached observer or DITR midpoint. The
   workspace shared by two stages holds only the gradient and projection
   scratch and the packed polynomial route if selected.
2. After limiting and positivity enforcement, fixed-reconstruction samples
   are packed from the finalized P2 modes. Mixed columns use the current
   direct P1 or LVR target gradients. The controller imports these late
   inputs before matching. Equilibrium center and fixed-ray sampling skip
   this round.
3. Each physical owner evaluates its sites once. The final spatial halo
   round also delivers remote results to Cartesian faces and observers.
   Local-only projections can run immediately. Remote projections follow
   completion and precede every dependent face flux.
4. A cold [load observation](../../src/Cauchy/Core/Simulation_Immersed.cpp)
   imports the requested accepted or trial means through a prebound
   route. Equilibrium matches and any remote site results use separate
   output arrays so a diagnostic during a trial preserves its terminal
   mixed loads. A missing polynomial publication makes polynomial
   matches unavailable. Both paths leave the accepted mean and
   reconstruction untouched. The observer combines site counts,
   including mixed sites, across bodies in one integer reduction.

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
intermediate and endpoint packets. The reconstruction state retains each
domain's mean and coefficient bindings. The spatial controller orders
their exchanges. [Refresh and receiver binding](../../src/Cauchy/Core/Simulation_Advance.cpp) · [FV consumers](../../src/Cauchy/Discretization/FiniteVolume_Evaluation.cpp).
