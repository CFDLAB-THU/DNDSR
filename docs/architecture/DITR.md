# Coupled DITR time equations

`Solver/TimeIntegration/DITRMethod.hpp` provides U2R2/U2R1 arithmetic without a
nonlinear loop. `StateDITR.hpp` is a forwarding alias. `FieldDITR` and Cauchy's
`EquationDITR` select storage/algebra adapters. Legacy Euler ODE is unchanged.

For initial, intermediate and endpoint states U0, Um, Ue, spatial rates
F0, Fm, Fe, and physical mass map M, the two equations are

```text
H = M(c0 U0+c1 Ue-Um)/dt + c2 F0+c3 Fe
I = M(U0-Ue)/dt + w0 F0+w1 Fm+w2 Fe
U2R2: c = [1-3a²+2a³, 3a²-2a³, a-2a²+a³, -a²+a³]
U2R1: c = [(1-a)², 2a-a², 0, -a+a²]
w = [1/2-1/(6a), -1/(6a(a-1)), 1/2+1/(6(a-1))]
```

Each common nonlinear iteration makes **one** correction to H+theta*I for Um,
refreshes Fm, makes **one** correction to I for Ue, refreshes Fe, then observes
the stopping residual. On common support this is I+H, matching Euler's
default thetaM2=0/thetaMMG=1. [Moving walls](#moving-wall-stage-rates)
can give the two equations different independent rows.
Defaults a=.55/theta=.9146 follow Euler. Cauchy's positive-scale correction
profile requires 0<a<2/3. U2R1 is available for reaction-dominated problems.
Temporal pMG and U3R1 are deferred.

## Ownership and execution contract

The method owns initial/intermediate state, initial/intermediate/endpoint rates
and resOther. The controller owns the endpoint trial. Begin copies initial
state and seeds both rate guesses with F(U0,t0). `PrepareCoupledStage` and
`CompleteCoupledStage` enforce intermediate/endpoint order. `AssembleStoppingResidual`
closes each iteration. The method does not choose convergence, mutate accepted
state, advance a clock or retain accepted-step history.

Prepared equations use resOther + alpha*F(U,t) - M*U/dt. resOther excludes the
current unknown and its RHS; the other state/rate and forcing remain frozen
through the whole correction, including a spatial V-cycle. CurrentRate exposes
the initial guess or last refreshed rate for that stage. Correction operators
can consume it while separately refreshing spectral auxiliary values and
chemical-Jacobian samples, without another reconstruction or chemical-rate pass.

The ODE method asks the controller to evaluate a rate for a specified state,
time and stage. It makes the same request for both stages. Cauchy prepares
the spatial inputs together, coordinates the halo exchanges, then publishes
the rates through the ODE completion callbacks. These callbacks preserve
owned input values, bindings, other-stage inputs and forcing. Version checks
stay outside hot loops. The equation operations use the rank compute stream.
A host observation waits for its producing work.

Midpoint solver setup is a separate operation. For a fixed support,
`DomainInitialization` binds the solver to the method's intermediate storage
before stepping. The initialization copy gives providers admissible values
for validation. It produces no physical history. A restart prepares a
replacement binding with the detached stepper before publication. For
moving IBM, stage geometry can change the support. The stage controller
prepares that binding once the stage geometry is known.

The midpoint and endpoint have independent states, rates, source derivatives
and durable reconstruction coefficients. On common support their serialized
corrections share temporary FV scratch. On a new trial the midpoint copies
the endpoint's warm reconstruction, and both rates start at F(U0,t0).
Exact internal restart
restores the saved midpoint and endpoint reconstructions and the active
method fields. Accepted-step restart uses the configured checkpoint contents.

Python can assemble the same two sources and the stopping residual with
`Cauchy.DITREquations`. It uses the native interpolation and integration
weights and queues owned row arithmetic on the supplied Runtime stream.
The pressure component of an ACM state has zero physical mass. Its rate
still contributes to the midpoint and endpoint equations.

### Moving ACM constraints

On moving support (immersed walls or a tree overset group with a positive
motion interval), continuity is an algebraic constraint at **each current
stage**, including on the background. The shared time stepper uses
`RateHistory::DifferentialOnly` for these cases. It retains momentum
history and the raw rates at both stages. When forming a correction source
it excludes the pressure row of a known rate. Thus the middle and endpoint
solves drive their own continuity defects to zero. The two stage RMS
checks still see the measured rates. The restart workspace and migrated
stepper use the same policy.

For example, at U2R1 with a = 1/3 and theta = 8/9 the initial rate has
zero weight. The two full pressure equations are (2/3) g_m = 0 and
(3/4) g_m + (1/4) g_e = 0, where g denotes the continuity defect. They
have the same exact solution as g_m = g_e = 0. If a middle correction
leaves a finite defect, the full second equation would instead target
g_e = -3 g_m during that sweep. With a moving mask, a defect inherited
from another support also has no physical accumulation. For methods
with nonzero initial weights, dropping an initial defect is an explicit
choice and equivalence to the full equations assumes consistent initial
data. Initial admission and refreshed endpoint checks remain separate.

### Moving wall stage rates

For each stage, `NonlinearSolveGroup::AdvanceCoupledStage` batches spatial
residuals before asking each session for its `CoupledStageRate`. Ordinary
rates finish locally. In the single-domain moving ACM case, a stage with
history targets needs a donor exchange. All ranks participate, including
those with no local targets.

Inside the method's `CompleteEquation` callback,
[`PublishExtended`](../../src/Cauchy/Core/StageCoordinator.cpp) finishes
the spatial rate and waits for its producer. The
[history extension](../../src/CFV/Prepare/ImmersedExtension.cpp) binds
the means and rate to the same prepared donor plan on each call. A
`TransferGroup` starts both pulls before either wait. The CPU fits the
means first, then uses the wall gradient in the momentum-rate fit.
Dependent rows receive three velocity rates and zero in the constraint
slot. The method checks that the input state is unchanged before advancing
to the next stage. Only the endpoint writes extended means back to the
trial, after that check. These synchronous history transfers are separate
from [projected face sampling](CauchyIteration.md#projected-immersed-traces).

When the midpoint needs a separate immersed operator, the controller
measures H+theta*I on the midpoint's independent rows and I on the
endpoint's. It uses the larger norm for each component. Both stage
continuity checks still apply.

## Common control and current validation

`DITRSequential2StagePolicy` observes after both corrections, once per iteration.
`LastCoupledTargetRatio` takes the maximum of the ordered component result
on the stopping residual and the two ACM stage continuity ratios when
present. All component norms remain observable. Compressible flow defaults to density.
ACM defaults to relative tests of velocity and pressure and checks spatial
continuity against a separate running maximum at each stage. See
[common convergence control](CauchyImplicit.md#ordered-component-conditions).
Reacting domains can select species by name. A finite admissible
capped iterate may be accepted by default, retaining converged=false; explicit
implicit.rejectUnconvergedStages rejects it.

Iteration limits and tolerances default to the domain's common `implicit`
controls. Explicit numeric `time.ditr` iteration/minimum/tolerance keys are
deprecated overrides; omitted/null keys inherit. Explicit zero is retained for
minimum iterations and tolerances. JSON serialization preserves inheritance
with null, so writing defaults does not turn them into overrides. Inherited and
overridden bounds must be consistent. They do not create an outer loop.

The built-in two-stage policy accepts `time.ditr.confirmations`, an
optional nonnegative number of extra globally successful observations
after the first one (default 0). With a positive count the policy keeps
the converged means fixed, refreshes both stage exchanges and observes
the two rates again. A failed recheck resets the count and releases the
affected domains for correction. Each round uses the same live iteration
budget. Exhausting the cap with confirmations outstanding records an
unconverged stage even if the last residual met its thresholds. The
controller saves the consecutive count for an internal restart.
Single-stage solves retain their before-correction stopping rule.

The canonical history records `stage_converged` on stage rows and
`capped_stages` on accepted rows. For ACM, `continuity_rms_0` and
`continuity_rms_1` and their `continuity_max_*` references are the
middle and endpoint spatial continuity samples for DITR. Single-stage
solves use slot 0. `rank_linear_solves` counts the writer rank's work
on the current graph. Moving mesh counts are global and repeated per
domain. Overset change counts refer to the current assembly epoch.
For IBM they describe the latest accepted mask and adaptation.
Named components, norm/reference and pseudo-CFL come from implicit.
There is no inner convergence tolerance for each individual correction.

Tests independently check two incomplete Euler-form iterations, both variants'
dense-system solutions, nonautonomous temporal order and retry/publication.
Public method and distributed implicit/FAS tests pass. Reacting-Domain
convergence qualification is in progress; the earlier nested-driver ratios are
not validation of this implementation. See [implicit contracts](CauchyImplicit.md).
