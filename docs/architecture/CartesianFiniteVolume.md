# Cartesian finite-volume metric access

`CFV::FiniteVolumePlan` accepts either the existing `UnstructuredMesh` owner
or a `Geom::MeshFacade` containing an unstructured mesh or a 2D/3D
`CartesianCellSpace`. Field spaces, halo binding and placement remain methods
of that same plan. No separate numerical orchestration is introduced.

The internal immutable publication has one backend payload. The unstructured
payload retains its current metric arrays and generation stamp. The Cartesian
payload retains its compact Geom topology and two small reference quadrature
tables. It has no per-cell volumes, centers, scales, face metrics or quadrature
prefixes. Tree preparation remains a CPU operation.

The optional [projected reconstruction AMG adapter](../guides/amgx.md#experimental-vr-operator)
exports an explicit sparse operator from the same shared Cartesian bank.
This matrix belongs to AMG; it does not add per-cell metric, basis or
template-ID storage to the ordinary FV/VR publication. Arithmetic defect
evaluation shares the placed bank and its activity read, including sorted
physical-boundary packet addressing and periodic self-image folding.
Only inactive rows retained in a numerical space need identity matrix
blocks, zero defects and held output bytes.
The existing single-rank CUDA provider restrictions, fixed component
correction schedule and explicit synchronization remain unchanged.

## Typed reads and lifetime

Acquire once with `plan.AcquireRead(context)`, then call
`read.VisitTyped(visitor)` outside the cell loop or device launch. The visitor
receives `FiniteVolumeHostView`, `CartesianFiniteVolumeView<2>` or
`CartesianFiniteVolumeView<3>`. All three provide the usual cell and face
metric accessors. Cartesian metric access derives coordinates and measures
from a leaf key, the integration-face key and the root frame. Its cell scale
is the root-frame half-side `h/2`, and its maximum box extent is `h`.

The Cartesian view additionally exposes its typed geometric view and its
shared face/cell reference rules. `CellQuadratureBegin/End`, `GetCellPoint`
and `GetCellWeight` provide the configured volume integration rule over all
local cells. Conforming integration faces, including coarse/fine subfaces,
use the shared face rule at their own side length.

For either kind of entity, the sample layout is
`begin(entity) = entity * pointsPerEntity`; no prefix is constructed.
Setup checks counts and terminal offsets against the configured **CFV**
local index width, independently of Geom and Cauchy widths. Empty ranks retain
a nonempty reference rule and have zero entity samples.
Ranks agree the dimension and effective volume/face integration orders before
publishing the plan. `geometryOrder` is range-validated but does not affect
exact affine Cartesian metrics. Setup also rejects nonfinite or underflowing
reference Jacobians and mapped quadrature weights, even when the total cell
volume is still positive. Checking the minimum/maximum shared rule weights
keeps this admission scan linear in cells, faces and reference-rule size.

Retain the read until all operations using its borrowed view complete. Attach
`read.Complete(completion)` after the last submission when explicitly joining
execution; the completion must match the acquisition context and cover every
use. `Wait()` completes and seals the scope. A sealed or moved read cannot
produce another view. Dropping the read waits on its declared execution
context before releasing topology, rules and the unstructured generation
guard. Placement shares cell/DoF numbering and halo routes, while copying only
the selected backend's payload.

The legacy `View()/HostView()`, `MeshOwner()` and array-returning metric APIs
remain available for unstructured callers. They reject a Cartesian payload
with a checked exception instead of allocating a compatibility metric cache.
`MeshOwnerFacade()` retains access to the concrete owner through its setup
visitor. Explicit scalar cell getters work on either host backend.

`FiniteVolumeRead::VisitCells` projects cell-only access from that same retained
read. The stored projection borrows the existing volume array and owned-row
count; the Cartesian projection borrows compact geometry and the existing
solid activity flags. Both expose `NumCell`, `NumCellProc`, `IsActive` and
`GetCellVol`. The callback receives a temporary descriptor, which may be copied
for a kernel only while the enclosing read remains alive and unsealed. No
additional owner, transfer, face descriptor or per-cell metric array is created.

`FiniteVolumeRead::SolidRecords()` borrows the Cartesian solid records
projected into numerical order at preparation. It is empty for unstructured
data. The enclosing read retains the projection and leases. Body forcing
can read body, zone and classification without repeating classification.

Cell numerical kernels must test activity before reading physical input.
The following rules apply to retained inactive rows. Geometric volume
remains positive. Reductions exclude those rows. Defect,
rate and inverse-pseudo-time outputs are zero, and limiter alpha is one. A new
stage/correction result copies the reference/mean hole state without physical
arithmetic; an in-place pressure shift leaves hole bytes unchanged. These are
cell eligibility rules, independent of an equation component-selection mask.

## Dependency and profile boundaries

`CellWorkPartition()` preserves the existing unstructured node-star policy.
The Cartesian foundation classifies its current **face-neighbor** dependency
rows. It prepares that partition before device placement, so later queries
do not download topology. This partition does not certify a wider
reconstruction/gradient stencil; such operators must supply their actual
closure and dependency rows.

### Physical solid activity

`ConstructMetrics(space, solidMask, options)` retains the supplied
`CartesianSolidMask` over the same geometry and cell order. The `MeshFacade`
overload prepares an explicit all-active mask for a Cartesian source. Both
paths use Geom's existing owned/ghost activity and physical active-face
publication; CFV does not create another classification or hole mask.
Unstructured retains its no-hole numerical path.

`FiniteVolumeRead::VisitTyped` exposes arithmetic geometry and `activeFaces`.
`NumericalTopology()` supplies active face IDs, numerical neighbors, zones and
the original incidence slot/parent orientation. Raw geometric neighbors remain
available for split-face measures and template signatures. Historical
`CellIsFaceBack=true` means canonical parent zero. A physical wall can instead
have its active cell in parent one; boundary normals and packets use that
active side.

Use `AcquireTopologyRead()` for material topology. Use `ActiveIncidences(cell)`
for the numerical CSR row of an owned cell. Each live row preserves the
material slots, including repeated occurrences of a self-periodic face.
`ValidateHostIncidences()` checks the projected order, canonical parent side,
numerical neighbor, boundary role and zone before publication and when
replacing a solid stage. A masked row has no incidences.

A face traversal reads the two parents directly. `FaceCells(face)` masks
holes and geometry-only parents while retaining the two canonical slots.
The fast path requires the all-active certificate over **both** owned and
ghost cells and equal numerical and geometric extents. Identity numbering
alone says nothing about activity. The caller can reuse the pair for the
evaluation side and penalty distance. Cauchy's routed interface side takes
precedence over the first active parent. Raw geometric parents remain
available to evaluate the patch location.

The [numerical space](CartesianDomain.md#numerical-rows-and-material-leaves)
omits stationary holes. Moving IBM can retain an inactive row for another
sample of the same interval. Such rows have no numerical dependencies.
Operators preserve their held outputs and skip unused means, coefficients,
targets and indicators.
`SameNumericalDomain` checks the field identity and retained activity, including
across placement. Borrowed reads pin geometry and activity until completion.
Geom mask/incidence storage is distinct from the zero per-cell CFV metric and
matrix payload. Cauchy cell reductions, diagnostics, initialization and time
operators use the borrowed cell projection.

Root boundary label zero is allowed at the standalone CFV layer, where the
caller supplies explicit boundary packets; it can also name a weight override
or mirror policy. Numerical class IDs remain positive independently of that
label. Physical solid zones remain positive. A solver still validates that
each physical boundary has a configured BC; accepting a packet label does not
assign its physical boundary condition.

The Cartesian profile uses the configured integration order and either the
same face order or midpoint faces. Optional volume rules and requested penalty
distances use arithmetic providers described below. Wall-distance requests use
the selected represented physical patches and uniform quadrature addressing.
Pseudo-time scale smoothing is a solver numerical auxiliary; it does not
modify the center/h/2 basis or retain per-cell CFV geometry. The source and
sampling contracts are described in [Cartesian numerical profiles](CartesianNumericalProfiles.md). Translational periodic roots consume
the retained canonical paired topology described below; a BC label alone does
not create a periodic face. Physical-solid activity is a numerical input through the same
FV plan; these library operators alone do not make a solver hole-aware.

Raw `Geom::INTERNAL_ZONE` is not a boundary-condition or periodic code. It
currently has the same numeric value as one periodic BC identifier. Cartesian
interior faces are identified by their two parents; periodic-BC admission
examines only a one-parent boundary face. Downstream numerical dispatch must
consult parent topology and actual periodic metadata rather than interpreting
the sign or raw zone number alone.

The maintained Cartesian FV tests check analytic zeroth/first/second volume
moments, surface measure, closed normals and the divergence identity on
uniform/adaptive, rotated/reflected Morton/Hilbert meshes in 2D and 3D.
They exercise empty-rank layouts, retained reads, the shared field/halo
contract, checked legacy access and CUDA placement/execution. Existing
unstructured FV/VR tests remain the regression baseline. These checks qualify
metric access; they do not establish complete Cartesian solver parity.

## Translational periodic face frames

`CartesianFiniteVolumeView::GetFacePoint/GetFaceCent` return the actual
parent-zero material point, matching the stored FV convention. On a periodic
seam, that is the upper root side even though Geom's canonical face key lies
on the lower side. `Periodic().FacePoint(face, side, point)` maps this point
into the selected parent's frame; `OtherPoint` maps the opposite parent's
material coordinate into that frame. The latter adds a root period for side
zero and subtracts it for side one. Vectors and physical derivatives do not
rotate across this identification, including when the whole root is rotated.

Use the actual incidence `back`/parent slot. A periodic face can have the same
material cell in both slots, so comparing only cell IDs loses its orientation.
The quadrature basis selects the explicit parent map. Arbitrary points use
the mapped material coordinate. Gradient and limiter templates derive
signed local offsets from parent maps. No per-cell metric, translated ghost
row, or basis table is introduced.

A physical solid boundary can lie on a periodic seam. Boundary quadrature
points and penalty distances use its active parent's frame and read only
active numerical fields. The body's BC-zone resolver instead uses the inactive
body parent's material frame; it must not be given the active translated point.

## Optional volume and sampling reads

`WithCellQuadratures` and metric setup merge requests by order, retaining the
union of coordinate/weight flags and the larger owned/full-local range.
Cartesian `CellQuadrature` owns one small reference rule and a uniform arithmetic
layout. It stores no per-cell prefixes, points or weights. `PayloadBytes()`
counts only that rule's numerical buffers, excluding the shared Geom owner.
Its legacy array getters reject arithmetic storage; unstructured getters
retain their existing arrays.

Acquire `AcquireVolumeQuadratureRead(order, context)` from the FV plan and
dispatch with `VisitTyped` before a loop or launch. The stored and arithmetic
views expose `ParentCount`, `Begin/End`, `GetPoint`, `GetWeight` and
`IsActive`. Inspect request flags before using optional point/weight access.
Geometric quadrature remains defined on retained inactive rows. Numerical
consumers test `IsActive` before sampling. Stored prefix values must
be read on their execution device; host code can inspect layout metadata but
cannot dereference a device prefix to obtain sample offsets.

`CellPolynomialSampling::AcquireRead` composes the volume rule with the
existing polynomial basis. Its typed view exposes `quadrature`,
`PreparePoint(cell,q)` and `EvaluateAtPoint`. A Cartesian sampler owns
one reference table for its requested volume rule, including layout-only
rules and ranks with zero cells. `PreparePoint` selects the row at
`q - Begin(cell)` and supplies the half-side scaling. The table contains
all derivatives through the reconstruction degree. Each consumer may
request a smaller derivative range. The typed read retains the reference
table and its operands through completion.

Cached unstructured sampling exposes the owned prefix because its existing
cache contains owned samples only. Uncached unstructured and Cartesian reads
expose the requested full-local range. Consumers use the view's actual parent
count. Uncached unstructured sampling requires requested point coordinates.
The arithmetic sampler's array getters reject access instead of manufacturing
compatibility buffers.

Both read scopes retain geometry, activity, rules and basis through completion.
Moving or sealing a read prevents further view acquisition. Placement validates
the numerical domain and rule request; an optional-rule extension shares the
same geometry and field identity. No rule owns a back-reference to its FV plan.

## Arithmetic viscous penalty distance

Request `facePenaltyDistances` and use the typed metric view's
`GetFacePenaltyDistance(face,point)`. Unstructured views borrow the existing
sample table; Cartesian views calculate the same clamp without a table.
With patch area `A`, active-parent volumes `V0,V1` and normal centroid
separation `delta`, the interior distance is
`clamp(abs(delta dot n), 0.25*s, 2*s)`, where `s=2*min(V0,V1)/A`.
At a physical wall, use the active cell's volume on both sides, reflect its
centroid through the patch, then halve the clamped distance. An inactive raw
neighbor supplies topology, not a fluid volume. A face with no active parent
has no numerical penalty query.

This preserves the existing split-face behavior: a coarse 3D active cell of
side `h` against a half-side wall patch has penalty distance `h`, while the
full-face wall distance is `h/2`. The request flag is a capability precondition,
and hot-loop access follows the usual validated-view bounds contract.

## Shared reconstruction profile

The existing `VariationalReconstructionPlan::ConstructRecCoeff` accepts the
Cartesian metric publication for degree-one through degree-three, Euclidean
Jacobi and ordered SOR reconstruction.
The Euclidean functional supports `Factorial`, `ManualDirWeight`,
`HQM_OPT` and `TEST_OPT`; `GWNone`, `HQM_SD` and `SD_Power`; and
`BaryDiff`, `MeanAACBB` and `CellMax` lengths. Effective HQM overrides and
geometric weighting share the unstructured preparation law. Cubic `TEST_OPT`
retains its special face-span rule and ignores geometric weighting as before.
Finite zone-specific derivative-weight and mirror-policy classes remain shared.
The immutable `sweeps`, `wbap`,
`linearSystem`, `localPreconditioner` and `inverseDiagnostics` capabilities
independently select their prepared shared tables. Every Cartesian basis
uses 12/30 shared face-patch classes in 2D/3D. Both face and volume
tables follow the [fixed Cartesian layout](QuadratureBasis.md#cartesian-reference-tables).
Degrees outside one through three fail explicitly. Raw/precomputed, packed
matrix precision, triangle storage and supported CUDA sweep selectors use
the same public plan; see [sweep storage](CartesianSweepStorage.md). The
Euclidean profile includes retained root translations. Numerical and hardware
qualification of each selector is separate from its presence in this API.

The internal owner is a checked backend variant. Cartesian storage consists
of a shared signature bank, one root-frame Taylor adapter, boundary face IDs,
core/dependent row selections and optional 3D sweep addresses. There are no
per-cell metrics, matrices or moments. Each owned row derives its bounded
face signature from integer topology and selects a shared canonical operator. Inverse
variants retain their logical level because an absolute SVD threshold depends
on the physical face measure. The storage report separates bank tables from
boundary/work addressing. Repeating an existing geometric class does not
allocate another numerical operator. Geometry, halo routes, workspaces and
standard-library metadata retain their existing accounting boundaries.

## Radial integration and reconstruction

`axisymmetric=true` admits two-dimensional Cartesian roots whose represented
corners have nonnegative world `y`. Radius is `y`; measures are `r*dA` and
`r*ds`, with no `2*pi`. A periodic translation must preserve that radius.
Rotated roots remain admissible when they meet these conditions. Three
dimensions and roots crossing the radial axis are rejected during setup.

Cell centers and the `h/2` modal scale stay geometric. Weighted volume,
barycenter and polynomial means are evaluated from the cell key and root.
For an orthonormal square, `V = h*h*r_center` and the barycenter shifts by
`h*h/(12*r_center)` in the radial direction. The implementation evaluates the
represented root covariance, so it also retains its rounded rotation.
Face and optional volume quadrature apply radius at each physical point.
An axis face has zero weighted area and keeps its geometric unit normal;
its penalty-distance calculation uses the existing positive geometric
fallback. Cartesian coefficients therefore keep the agreed root-centered
`h/2` normalization, even where the unstructured plan uses another scalar
normalization about its weighted barycenter.

Radius divided by cell size is a continuous parameter. Radial gradient and
VR operators are consequently assembled in bounded worker-local scratch,
using shared face rows, the derivative-weight law and a finite BC palette.
A rotated radial plan retains the root-frame face derivatives as well as
the physical table. Both allocations depend only on order and rule.
They are not stored in a cell-sized or radius-indexed bank. The raw operator,
filtered inverse, Jacobi/SOR sweep, limited sweep and projected AMG defect
use the same radial row arithmetic. Staged CUDA selectors stage these local
maps into their existing shared-memory pipeline. Raw matrix narrowing and
completed-map narrowing follow the ordinary storage policy. Nonconstant
secondary reconstruction maps are unchanged by the zero-mean correction.

Local inverses use the bounded one-sided Jacobi SVD and the baseline strict
relative/absolute singular-value cuts. Setup checks the host operators before
publication. Every execution still checks factorization success: a CPU check
does not prove GPU convergence under different floating-point evaluation.
Status-bearing operations propagate failure; the existing void gradient
kernel terminates on failure even when optional device assertions are off.
No partial inverse is consumed. The bounded iteration and its failure path
are operational limits, not a theorem about all admissible floating-point
matrices.

The optional unstructured volume-rule path now also multiplies higher-order
weights by radius. Previously its order-one rule used the weighted cell
volume while higher orders omitted that factor. The maintained regression
integrates `1` and `r` over the unit square to obtain `1/2` and `1/3`.
This is a correction to that optional-rule implementation, not a new
axisymmetric equation model. Cauchy has no existing unstructured radial
equation/source configuration to dispatch; this facility remains a CFV
integration/operator contract.

For a self-periodic face, the donor coefficient row is the receiver row.
Preparation folds `B_self` into the effective `A` before SVD truncation; sweeps
and raw linear actions then omit that off-diagonal contribution. Mean jumps
are zero for the same material row. This treatment is independent of whether
coupling tables are retained for another capability.

The polynomial scale stays `h/2` in the root frame. Rotated
`MeanAACBB`/`CellMax` functional lengths use plan-wide world-box factors
derived from the root axes, matching the unstructured length definitions
without changing polynomial normalization. Geometric weights use barycenter
distance independently of the selected derivative length.

`SD_Power` can give different relative face weights at different logical
levels. Its normal path keeps normalized shared face blocks, shared
interaction/level scalars and signature/level raw systems and inverses.
If separate factorization would lose a finite combined weight through
overflow or underflow, a bounded shared face/level fallback evaluates the
combined weights directly. Neither path stores a numerical record per cell.
Capability selection still omits unused coupling, inverse and diagnostic tables.

Relative and absolute SVD cutoffs act on the physical raw system in the
required root basis. Raw equations and full-rank solutions can be compared
to another polynomial representation through a change of basis. A truncated
Euclidean pseudoinverse is not invariant under a general basis change;
its cutoff reference must be evaluated in the chosen root basis.

`ApplyLinearOperator`, `BuildRightHandSide`, `ComputeResidual`, and
`ApplyLocalPreconditioner` use the same public APIs on CPU and CUDA. The first
three use the original physical-scale equation, with no relaxation or inverse
filtering: `A*x-sum(B*x_neighbor)`, affine mean/boundary forcing, and `rhs-L*x`.
The preconditioner separately applies the truncated cell-diagonal inverse.
Consequently, discarding every singular mode zeroes the preconditioner without
zeroing the raw equation. Raw-only preparation retains no inverse; inverse-only
preparation retains no coupling or boundary-injection rule. A diagnostics-only
publication stores four spectrum values per requested class/level, without
inverse matrices. Sampling-only preparation needs no operator tables.

These direct operators preserve the existing component-major modal schema and
accept uniform AoS/SoA layouts with their actual pitches. They write owned rows
only. Raw action/residual require coefficient ghosts and RHS construction
requires mean ghosts; callers refresh those halos. The local preconditioner
declares no input ghost access, so it may run during an input halo transfer.
Field identity, BC identity, layout and alias checks precede mutation. Calls
are synchronous managed CPU/CUDA operations and reject nonfinite computed
results after completion. A numerical failure can leave partial output: discard
that output or replace it with a complete successful rerun. This is distinct
from the guarded temporary/commit contract used by sweeps and WBAP.

`GetInverseDiagnostics` reports globally reduced owned-cell counts and maximum
raw condition from the same shared spectra used for truncation, without ghost
double counting. `GetCellInverseDiagnostics` selects the shared class/level
spectrum for an owned cell and requires retained host payloads, matching the
host diagnostic query contract. No per-cell diagnostic array is created.
Default device placement preserves the prepared raw, inverse and diagnostic
capabilities even after releasing CFV host payloads. Setting `sweeps=false`
disables sweep execution without rebuilding shared bank storage; retained
tables remain truthfully listed in `StorageReport`.

### Ordered SOR execution

`SORInstead=true` selects an ordered two-buffer sweep. The immutable
`sorBlockCells` setting fixes logical blocks of contiguous original owned cell
IDs. Positive values retain exactly that membership on CPU and CUDA,
independently of executor thread count. A zero value selects one rank-local
Cartesian block; unstructured CPU execution keeps its historical worker policy
at zero. One-cell blocks give Jacobi, while a rank-local block gives serial
rank-local SOR with frozen remote inputs. The existing unstructured CUDA path
continues to reject SOR.

A cell reads new coefficients only from earlier cells in its own logical block.
Cross-block and ghost coefficients remain frozen inputs. `All` follows ascending
owned IDs unless `coreFirst` is enabled. Split execution always visits each
block's core cells first, then its dependent cells. Block membership is unchanged
by that filtering. Core holds no input ghost lease; dependent work reserves the
temporary for read/write and consumes completed same-block core predecessors.
The caller must finish core work and the halo before dependent work, and finish
both phases before commit. There is no separate logical phase-completion tracker.

The ordinary plan/workspace facade retains scheduling arrays and their leases
through execution. These integer work-address arrays are reported separately
from the shared numerical bank. The SOR schedule adds no cell metrics, basis
or matrices. CPU workers and CUDA threads execute independent logical blocks.
The initial CUDA path is serial within each block, so the longest block bounds
its sequential work; tree height does not bound that dependency chain. Explicit
block size is a numerical ordering choice as well as a performance control.

A failed cell stops its block. A failed core phase leaves status sticky and
suppresses dependent numerical work, so undefined failed predecessors are not
consumed and coefficient commit is rejected. A fresh `All` or `Core` pass resets
status for recovery. This uses the existing sweep/commit contract and introduces
no solver orchestration.

### Limited sweeps and scalar LVR

`DoReconstructionIterLimitedTo` and `SubmitReconstructionIterLimitedTo` use
the same Cartesian Jacobi/SOR order and shared inverse/coupling bank. For each
owned active cell, they blend the ordinary reconstruction target with a caller-supplied
modal target using `alpha`, then apply the configured relaxation against the
old coefficient. Every owned active penalty must be finite in `[0,1]`, and every owned active
target coefficient must be finite even at `alpha=0`. These checks run before
the selected numerical rows. Target ghosts are neither leased nor consumed.
At `alpha=1`, the ordinary neighbor, mean, boundary and inverse arithmetic is
skipped. Relaxation retains the common settings contract `0 < relaxation < 2`;
zero is rejected. The old self coefficient still participates in the relaxation
expression and must be valid.

A failed validation or numerical row leaves the workspace unusable for commit.
Repairing the input before `HaloDependent` does not clear an earlier failure;
restart with `All` or `Core`. Queued inputs and shared geometry remain retained
through completion. This contract adds no numerical bank or per-cell cache.

`LimitedVRPlan` accepts the same physical-solid Cartesian FV publication. Its seed,
neighbor-maximum and temporal-history operators share scalar CPU/CUDA arithmetic
with the stored unstructured path. Typed topology supplies face counts,
neighbors and boundary adjacency. Cartesian reads Geom's active split-face
incidence directly, including its coarse/fine multiplicity, and allocates no
extra offsets, packed neighbors or boundary mask. Core execution reads owned
fields only; full/dependent execution requires the caller-completed halos.
Queued topology leases retire against the actual launch completion. Inactive
outputs in the interval support are preserved.

Boundary values use one row per owned physical boundary face and reference
quadrature point, addressed by the sorted local face ID and quadrature
ordinal. `GetBoundaryQuadrature` derives points and normals on the host;
no point coordinates are stored per boundary sample. Nonzero derivative
boundary weights retain their baseline meaning of homogeneous derivative
targets. For prescribed-value affine recovery, choose
`boundaryDerivativeWeights={1,0,0,0}`.

The existing field, workspace, boundary-value, placement, halo and managed
submission methods remain the entrypoints on both CPU and CUDA. Core sweeps
acquire no solution ghost leases; refresh halos before the dependent phase.
Both phases write the existing temporary field and publish through the
ordinary commit method. Nonfinite output marks status and prevents commit;
a failure in the core phase survives the dependent phase. Immutable reads
attach the producing launch's completion before retiring.

The existing `DoLimiterWBAP_3OrderTo` and `SubmitLimiterWBAP_3OrderTo` methods
support order-wise scalar and characteristic modal WBAP on CPU and CUDA.
With `wbap=true`, preparation adds one optional shared table of oriented
neighbor polynomial substitutions. Each selected degree uses all donor modes
before selecting its receiver modes; other orders are copied unchanged.
Six scratch matrices belong to each CPU worker or CUDA block, with no
per-cell limiter matrix, basis or template-ID storage. Scalar component count
is unrestricted by the arithmetic kernel; a characteristic block retains the
existing limit of 64 components. Uniform AoS and SoA field layouts use their
actual row/component strides.

`FiniteVolumeMetricOptions::wbapMirrorZones` selects reflected donors at physical
root or solid boundaries; other physical boundaries are skipped by WBAP,
matching the unstructured policy. The sorted zone controls are collectively
agreed and resolved through a finite shared boundary-policy palette. The
shared polynomial substitution reflects geometry;
vector triples declared in `BuildWorkspace` additionally apply physical
reflection before characteristic limiting. No boundary normals or masks are
expanded into per-cell numerical arrays. A solid reflection uses the active
cell's polynomial and reads no inactive donor coefficients. Periodic donors
use the translated polynomial's shared secondary map, including a self image;
root translations do not introduce a physical vector rotation.

Indicators activate limiting at or above the supplied threshold. Core work
does not acquire coefficient ghost leases; dependent work uses the ordinary
halo contract. Characteristic transforms use the existing frozen/queued
publication APIs, including optional stream-ordered inverse diagnostics.
Nonfinite indicators or computed coefficients set sticky workspace status,
and the ordinary commit refuses to publish failed output. Status is preserved
across limiter calls and core/dependent phases; recovery requires the caller's
explicit workspace-status reset. All submissions pin compact geometry,
shared secondary maps and declared field operands through their exact launch
completion.

`Evaluate` and `EvaluateDerivative` use shared Taylor arithmetic directly for
owned and ready ghost cells. Coefficients are in the root frame with `h/2`
normalization; derivative results are along physical Cartesian axes. The
identity-root specialization bypasses rotation. Placing with
`retainHostPayloads=false` keeps device operations and sampling available,
but rejects host boundary geometry queries. Re-placing on the same device
still validates supplied shared metrics. Dropping retained CFV host payloads on
that device publishes a shallow owner sharing the numerical arrays and field
identity; the original plan remains unchanged. Restoring host payloads after
they were dropped requires placement from the original host plan. Host
execution inherently retains its host publication regardless of this flag.
Geom numbering and work-partition metadata may remain host-resident; this
retention flag describes the CFV reconstruction payload, not all mesh memory.
`AcquireBasisRead(context).VisitTyped` selects either the stored unstructured
point basis or `CartesianPointBasisView<2/3>` once outside numerical loops or
kernel launches. The Cartesian view derives its center and half-side from
the cell key and uses one shared root Taylor adapter for analytic cube moments
and physical derivatives through the full degree. `PreparePointInFrame` and
`EvaluateAtPointInFrame` let callers specialize the identity-root case before
entering their loop. Attach the exact submitted completion to the read when
queuing work; retaining the scope without attaching completion is safe but
may wait when the scope retires. Legacy array-shaped resident and basis APIs
remain checked unstructured-only access rather than creating a Cartesian
compatibility cache.

The existing `PolynomialSamplingPlan` also accepts Cartesian reconstruction.
It snapshots query cell IDs and coordinates and supports derivative ordinals,
ghost donors, output scatter maps, field pitches and CPU/CUDA placement through
the same public methods. Its Cartesian backend retains compact FV geometry
and the shared root adapter independently of the reconstruction matrix bank.
It never materializes cell moments, cell centers, cell scales or a per-query
basis table; raw getters for those unstructured arrays reject Cartesian plans.
Owned or ghost hole donors reject at setup, before a sampling publication can
read their field values. Queries retain their activity identity through placement.
Sampling remains available after the reconstruction owner is released. Setup
from a device source explicitly transfers compact geometry when host geometry
was not supplied, and transfers only the shared root adapter when matching
host metrics were supplied. Placement and capture are setup operations, not
implicit work inside numerical kernels. The shared-table `FromSharedBasis`
constructor remains unstructured-only.

Root-translation stencils use the shared CPU/CUDA operators described above.
Their numerical qualification requires independent self-image, split-seam and
periodic-solution tests; topology checks alone do not establish solver accuracy.
Axisymmetric numerical conditions, the remaining operator/storage variants and
complete Cauchy orchestration acceptance are separate integration work.
