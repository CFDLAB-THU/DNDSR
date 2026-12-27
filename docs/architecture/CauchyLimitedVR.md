# Native limited variational reconstruction

The native LVR path is a penalty inside the variational reconstruction solve,
not a final WBAP pass on its answer. It preserves the Euler v2/v3 family with
explicit buffers on the Array, mesh, gradient and reconstruction facilities.
The physical adapter supports perfect-gas flow with or without appended RANS
variables. CPU supports coupled and split fields. CUDA uses coupled AoS.

```text
FiniteVolume immutable data                 Per-evaluation workspace
  Selected GradientPlan (GG/LS/GGMP)                  shared P1 gradient + P1 coefficients
  LimitedVRPlan (face-neighbor stencils)       mean pressure/density + scalar gates
  shared CFV face-center geometry             base / seeds / layer scratch
  shared canonical cell-face incidence         retained shock/contact history
                     |                                   |
mean + independent center traces -> selected gradient -> Barth or gradient WBAP -> center PP
                                                        |
          mean and finalized-O2 face sensors -> extremum correction / expansion
                                                        |
                       frozen P1 target + alpha = max(shock, contact, weak)
                                                        |
                   VR Jacobi / ordered two-buffer SOR with A-weighted penalty
                                                        |
                                existing final high-order positivity limiting
```

## Optional reflected WBAP boundary candidates

`numerics.wbapMirrorBoundaries` selects stationary slip or symmetry zones for
both physical-gradient WBAP and modal WBAP. A zone override takes precedence
over the boundary kind. The default selection is empty. For example, this selects
zone 22 alone.

```json
{"wbapMirrorBoundaries": {"zones": {"22": true}}}
```

Let $x_f$ be the face center and $n$ the unit face-averaged normal. The reflection
matrix is $H=I-2nn^T$ and the reflected point is $M(x)=x_f+H(x-x_f)$.
A scalar candidate has value $q(M(x))$. A vector candidate has value
$H u(M(x))$. For a gradient with vector components in its rows, the vector
gradient therefore transforms as $H(\nabla u)H^T$. The modal candidate uses
the same reflection of the entire polynomial, including translation between
the cell center and its image. Conservative momentum or ACM velocity uses
vector parity. Density, total energy and passive turbulence variables use
scalar parity.

Both limiters read the owner's frozen values on a selected face. Modal WBAP
uses the existing secondary change-of-basis matrix for that incidence.
When the P1 limiter is `WBAP_Barth`, the Barth bounds include the reflected
neighbor mean as well. This selection affects limiter candidates. Physical
boundary fluxes and the shock/contact sensor still use their own operators.
The implementation supports a stationary wall in a stationary frame.

## Responsibility and indexing

CFV owns generic scalar sensor mathematics, immutable neighbor stencils and
the reconstruction penalty. `CFV/Math/LimitedVR.hpp` centralizes settings and
pure ramps/extremum calculations. `LimitedVRPlan` consumes canonical mesh
incidences and exposes owned-only core and halo-dependent phases; it performs
no MPI. `DoReconstructionIterLimitedTo` receives explicit target/alpha arrays,
with the same two-buffer, row-layout and SOR ordering rules as the ordinary
iteration. For existing relaxation `r`, its update is

```text
new = (1-r)*old + r*((1-alpha)*unlimited_VR_update + alpha*O2_target).
```

Alpha zero follows the unlimited arithmetic exactly; alpha one omits neighbor
reconstruction terms. Inputs and outputs must not alias. Validation precedes
writer acquisition, and required active input/target values must be finite. The generic CFV
operation does not interpret density, pressure, sound speed or equation width.

Cauchy's private `Discretization/LimitedVRInternal.hpp` and `FiniteVolume_LimitedVR*`
provide the physical adapter and persistent scratch. The finite-volume RHS
prepares the P1 gradient once for LVR, the direct-P1 RHS and the RANS P1
overlay. LVR samples the accepted gradient for its sensors and converts the
owned gradient to modal coefficients for every variable, using the same alpha
for each physical field. The optional RANS overlay uses the accepted RANS
slopes after the VR sweeps and final high-order PP. Face-center sampling uses
the mapped reference center, including the preserved parent periodic frame;
it does not substitute an area-weighted centroid. Neighbor momentum is rotated
into the selected parent frame before sensing. Published face incidences retain
multiplicity, including periodic self-neighbors.

Only cell-face-cell neighbors enter the LVR sensor propagation. The cached mesh
work partition remains conservatively based on the prepared node-star halo.
Each propagation round reads a frozen previous layer through its ordinary
native halo binding. Core rows read owned input only, then dependent rows run
after transfer completion. There is no global-sized local scratch or special
single-rank algorithm. The public mean/reconstruction DOFs support AoS, SoA
and AoSoA through row views; the small private gate/history buffers use tables.

Cartesian LVR uses the same physical adapter and schedule with typed geometry.
The current Cartesian Cauchy profile is source-free perfect gas; RANS admission
is separate, and active ACM LVR has no physical policy. The P1 target is formed
by `GradientPlan::ConvertToCoefficients`, so root rotation and h/2 scaling are
shared with the other CFV consumers. A face needs two active numerical parents
to produce a jump sensor; this check precedes means or gradients, including
walls whose active cell is parent one. Scalar preparation uses the owned/ghost
offset when querying activity.

Inactive here refers to rows present in the field space. Stationary Cartesian
holes do not allocate rows. Inactive current scalars, branch/base rows and alpha are neutral. Private
target and layer scratch holes are initialized once per immutable workspace,
and the subsequent CFV operations preserve them. All-active plans skip that
initialization using existing metadata. Temporal history preserves its held
hole values; restoration validates finite values and caps only on active rows.
Zero-neighbor-layer publication follows the same activity rule as propagated
gates. No per-cell metric or basis arrays are introduced by this adapter.

## Configuration and gate order

Select `numerics.limiter="LVR"` with variational degree at least two. Controls
live under `numerics.limitedVR`; selecting a `variant` in an input layer resets
that section to its explicit preset before applying overrides from that layer.
Later configuration layers may override those values. Typed C++ callers can use
`LimitedVRSettings::ForVariant` to construct the same preset.

`numerics.p1Limiter` selects `Barth` (default), `WBAP`, or `WBAP_Barth` for
the shared P1 gradient. `WBAP_Barth` applies componentwise Barth in place to
the WBAP result before gradient positivity limiting and halo publication.
`none` is available to the direct-P1 RHS and RANS P1 overlay. LVR
requires a slope limiter. Its `o2ReferenceUsePP` field controls positivity of
the shared P1 target. The legacy `o2ReferenceLimiter` maps to `p1Limiter`.

With `p1Limiter="WBAP"` or `"WBAP_Barth"`, the gradient plan applies WBAP to physical slopes
and uses the flow block's face transforms when characteristic limiting is enabled.
Only `numerics.limiter="WBAP"` requests the modal secondary matrices, one
square block per owned cell–face incidence. LVR sweeps use the prepared P1 target.

`numerics.gradientCharacteristics="auto"` is the default. It selects compact
matrix-free characteristics for perfect-gas gradients, including appended SA
or two-equation RANS scalars, and dense characteristics for other supported
equations. Explicit `"dense"` and `"matrixFree"` choices remain available;
explicit matrix-free mode requires perfect gas. CPU uses the staged gradient
path. CUDA selects the qualified fused WBAP/Barth/PP implementation when its
shape and limiter requirements hold, otherwise the staged implementation.
Modal characteristic limiting continues to use dense matrices.

For CUDA matrix-free gradients, WBAP prepares the canonical-face Roe tuple
inside the consumer from the already available means. There is no separate
characteristic-preparation launch or persistent per-face tuple array. The
three-dimensional fused route prepares a cell's face tuples concurrently in
padded shared memory; standalone WBAP uses the same preparation and five-wave
action directly. Both retain the existing raw-gradient halo dependency and
core/dependent schedule. Small block summaries preserve numerical errors and
count fallback faces actually consumed by gradient WBAP; unused physical
boundary faces are not counted. CPU retains its separately prepared compact
tuple path. Modal WBAP independently retains any dense tables it requires.

The checked and unchecked CUDA consumers have separate compile-time dispatch
so the optional dense check does not raise the unchecked kernel's register
ceiling. With checking off, neither transformation matrix is materialized.

`numerics.characteristicFallbackCheck=false` skips the two inverse-identity
matrix products in the limiter-basis producer. Setting it to `true` restores
the historical check of both $LR$ and $RL$: each product $X$ must satisfy
$\|X-I\|_F^2 \le 10^{-22}\min(5,\|X\|_F^2)$. Failure selects componentwise
limiting on that face. The same setting applies to CPU/CUDA and dense/compact
consumers, including fused gradient limiting. Physical admissibility and
finite-coefficient validation always remain active. This numerical fallback
is distinct from `characteristicDiagnostics`, an optional post-production
dense-matrix diagnostic that reports failure rather than changing the basis.

| Preset | Shock cap | Contact cap | Extra contact seed layers |
|---|---:|---:|---:|
| v1 | 0.5 | 0 | 1 (inactive by default) |
| v2 | 0.5 | 0 | 1 (inactive by default) |
| v3 | 1 | 1 | 2 |

Pressure, compression and density jumps use configurable cubic start/full
threshold pairs. `detectExpansion=false` uses compressive normal-velocity jump;
true admits the absolute jump. Mean-pressure extremum support augments the
shock branch. v3 additionally uses the mean-density/contact extremum branch.
Boundary/equal-neighbor and support rules follow the legacy family. The previous
final shock/contact fractions supply the configured retained extremum support.

Expand the pressure correction seed by one face-neighbor layer. Expand the v3
contact correction seed by `contactLayers`. Merge each unexpanded base gate
only after that branch's own correction expansion. Finally apply
`neighborLayers` extra shock rounds, optionally only propagating saturated
values (`saturatedOnly`). Thus different branch depths do not accidentally
expand the base sensor or the other branch. The frozen alpha and O2 target are
then reused through that RHS evaluation's VR sweeps. Setting all caps to zero
omits the target/gate workspace and recovers ordinary unlimited VR.

`weakAlphaMax` enables the optional weak branch. It compares the mean-pressure
jump to unrestricted face increments and checks acoustic compression. Its
neighbor passes share the active gate exchanges. The first evaluation of each
time stage starts fresh, with optional relaxation, decay or freezing for later
evaluations in that stage. The proposed AMG true-residual formulation and
base-hierarchy reuse are recorded in the
[AMG deferred integration guide](../guides/amgx.md#deferred-lvr-integration-preserve-the-base-hierarchy).

## Numerical history, observation and restart

Retained LVR fractions are numerical warm state alongside reconstruction
coefficients. A physical trial saves both before its first stage; discard or
explicit rejection restores both before retry. Observation owns separate
scratch initialized from accepted warm state, so history/plot cadence cannot
change the production trajectory. A pending-trial checkpoint writes accepted
means, clock and the saved accepted warm state.

Default checkpoints omit both coefficients and LVR history. With reconstruction
enabled, the optional owned `limited_vr_history` array holds shock and contact,
plus a third column when the weak branch is enabled. It uses schema marker one
and the same exact persistent-cell-ID redistribution
as other checkpoint fields. A compatible warm load restores both together.
Missing optional history or incompatible polynomial metadata cold-starts both
at zero; a file declaring missing/malformed history is an error. Allocation,
shape, bounds and access checks complete before either warm destination changes.

Warm restart does not require writer layout or local row order to match the
reader. Native Array I/O uses component datasets for SoA/AoSoA without an AoS
normalization buffer at write time; Cauchy maps read shards into the configured
target storage. See [solver contracts](Cauchy.md) for conversion details.

An iteration cap follows Euler's default advance-at-cap control flow, retaining
an unconverged report. Only `implicit.rejectUnconvergedStages=true` rejects the
whole physical attempt on a cap. Invalid states/nonfinite operations remain
errors. This policy does not establish physical or inner convergence.

## Validation scope

`CFV/test_LimitedVR.cpp` compares pure sensors to legacy v2/v3, independently
checks ramps/extrema and distributed layer distances, and exercises penalty
limits, SOR/Jacobi, layouts, active halo writes and bad inputs.
`Cauchy/test_LimitedVR.cpp` exercises shock/expansion sensing, exact zero-cap
recovery, rank-inconsistent controls, warm-state access errors and periodic
split/unsplit execution. `Cauchy/test_LimitedVRCheckpoint.cpp` uses nonzero gates
to test restart, local permutation, degree change, output cadence and retry.
These are focused implementation gates; full DM240U completion and numerical
qualification are separate experiment records in the plan repository.
