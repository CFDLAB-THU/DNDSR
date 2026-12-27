# Immersed walls on a Cartesian tree

Enable `defaults.immersedWall.enabled` on one Cartesian domain. The
[translating and spinning disk](../../cases/cauchy/cartesian/acm_immersed_disk.json)
uses a fixed tree. The [moving pair](../../cases/cauchy/cartesian/acm_immersed_pair.json)
uses two material IDs, ESDIRK2, wall-following resolution and a uniform
co-moving fluid. Run with the ordinary Cauchy executable from the build directory.

```sh
mpiexec -np 4 app/cauchy.exe --no-control ../cases/cauchy/cartesian/acm_immersed_pair.json
```

## Scope

Use one Cartesian domain on the supplied communicator, in fixed
world coordinates. Specify analytical disks or spheres in `mesh.cartesian.solids`.
A single embedded, consistently oriented P1 CGNS wall is also supported
on a fixed tree via `mesh.cartesian.wall`. Use a closed loop or shell,
or a prepared half mesh with logical symmetry. A stationary
import may be nonconvex. Moving imports still require convexity. Assign each body a distinct
resolved wall zone with zero extra prescribed velocity. Reserve
these zones for the immersed bodies. The method is selected by
`immersedWall.method`.

* `auto` selects reconstruction for stationary walls and the projected
  fit for prescribed motion. Even a fixed center with nonzero rotation
  counts as motion. Setup reports the chosen method.
* `reconstruction` uses the active owner polynomial on a stationary tree.
  It supports ACM and perfect gas, direct P1 and relaxation-based
  variational P1 to P3. Select polynomial viscous gradients for diffusion.
  Slip constrains normal momentum. No slip constrains all components.
  For a perfect gas choose an adiabatic wall or a positive temperature.
* `projected` retains the CPU reference fit for stationary or moving no-slip
  walls. Use laminar Newtonian ACM with
constant kinematic viscosity, no volumetric source and unlimited direct
P1 Green–Gauss reconstruction. Set both `limiter` and `p1Limiter` to
`none`. The [static body forcing](CauchyBodyForcing.md) and
[static Cartesian contract](CartesianDomain.md) remain available separately.
FAS, prescribed volumetric sources and simultaneous overset coupling
are outside these profiles. Moving walls require transient single-step
integration on CPU.

For [stationary CUDA](../guides/cauchy_multidomain.md#stationary-cuda-execution)
use `reconstruction` or `auto`. Setup places the same owner rows, wall
sites, projection, basis and station routes as on CPU. The direct gradient
or VR kernel applies the wall contribution. The flux kernel evaluates the
shifted trace at the face. Equilibrium columns exchange candidate states
on the chosen transport. Force and heat diagnostics evaluate the physical
surface sites on device and return a reduced record per rank. An optional
wall dump also returns a compact row for each locally evaluated site.

### Resolved stationary RANS

Use coupled fields, viscous transport and resolved walls with SA,
KOmegaWilcox or KOmegaSST. Perfect-gas CPU also accepts RealizableKE.
For that model with VR, enable `numerics.reconstructionBoundaryFromPolynomial`.
The RANS path excludes DES, wall-function columns, prescribed motion and
chemistry. It uses the ordinary model target at the physical intercept
in the direct fit or the VR wall functional and shifts the trace to the
numerical face for fluxes and their linearization.

Setup computes distances on the final active numbering. Analytical bodies
use radial distance. Imported bodies use distributed nearest searches on
the selected physical facets. All ranks serve requests, even with no local
sampling points. The tree owner keeps the queries local and streams remote
geometry in bounded batches. Periodic translations follow the root axes.
Eligible exterior root walls also participate in the minimum. Surrogate
Cartesian faces and the symmetry plane contribute no physical distance.
The resulting center and quadrature data move to the selected backend once.

An active center can have quadrature points on the solid side of a wall.
Those points and exact contacts use a positive active-parent scale. Two
active parents share the average scale on their common face. When
`numerics.firstLayerCenterWallDistance` is enabled, choose `cellCenter`
or `halfMaxNodal` in `numerics.firstLayerWallDistanceMethod`. The latter
takes half the largest fluid corner distance, with a center fallback.
The model floor is applied separately. Inactive interiors have no solver rows.

### Logical symmetry

For a stationary reconstructed wall set `mesh.cartesian.wall.symmetrySide`
to one nonperiodic root side with its own stationary `slipWall` zone.
Side numbers run in lower/upper pairs in the root frame, starting with 0
and 1 for the first axis. For example side 2 is the low face of the second
axis. The default -1 disables symmetry. An analytical disk or sphere
centered on the plane uses half-surface quadrature.

Supply a consistently oriented BAR_2 or TRI_3 half mesh whose open boundary
already lies on that plane. A complete mesh separated into whole facets
at the seam is also accepted. `mesh.cartesian.wall.symmetryTolerance` is a
physical length. Zero selects a roundoff allowance. Only geometric
predicates treat near-plane vertices as lying exactly on the seam.
Coordinates, IDs, connectivity and integration weights stay physical.
Facets spanning both strict sides, all-seam facets and off-plane openings
require preprocessing. The solver never cuts triangles, caps the opening
or adds a second body. Imported half-wall archives retain the plane and
validation provenance. Reported forces and moments cover the simulated
half only.

## Sizing and clearance

* With `immersedWall.followBand = 0` the initial tree stays fixed. Resolve
  the whole swept region in advance. Disable interior size exclusion if
  fine leaves will be needed later inside the initial body.
* A positive `followBand` is a **length** in world coordinates. It
  requests `mesh.cartesian.wallResolution` across a band that follows
  each analytical wall. Choose at least two requested wall widths. The
  wall request must be the finest one. Check that `minimumSide` and
  `maximumLevel` permit it. A stationary wake patch may request this
  size or a coarser one.
* At setup and at each trial endpoint, take the minimum of the background,
  stationary regions and moving requests. A box certified entirely inside
  a body sees only background sizing. Contact refinement, dyadic siblings
  and 2:1 balance can still leave fine cells on the solid side. A
  solid **center** alone cannot certify interior containment.
* Update distributed leaves by coarsening, refinement and balancing on
  the existing tree. For initial solver placement and moving recuts,
  `immersedWall.activeToInactiveWeight` sets the active cost per inactive
  leaf. The default is 20, so the cost is $20A+I$ for $A$ active rows and
  $I$ inactive leaves. A finite ratio of one restores equal cost. Use
  the stage union for the moving solve. Recut the SFC if the maximum rank
  cost exceeds 1.1 times the mean plus one active leaf. Construction and
  TreeOverset have separate controls. The finest realized width must stay
  constant.
* Keep each body resolved and inside the root, away from periodic seams
  and other surfaces. The initial gap between bounding balls must
  exceed four finest widths plus twice the largest travel bound for the
  step. Each actual projection also checks its local four-width donor
  neighborhood against every other ball. A nonempty center mask alone
  does not establish physical resolution. Narrow gaps and contact can
  fail these guards.

## What the boundary condition means

The equation set consists of leaf centers outside the posed body.
Contact is solid. Numerical state uses compact active rows mapped to leaves. A fluid
row represents a full-box mean of a smooth extension, including in
boxes touching the wall. Two fluid neighbors exchange a common full-face
flux, including across 2:1 subfaces. A solid row needed at a fluid face
has a dependent boundary trace. Solid leaves have no independent
residual, history or donor mean.

The CGNS reader checks closure, orientation, incident vertex links and
local convexity while it has the input connectivity. A non-self-intersecting
shell is an input requirement. Enable `mesh.cartesian.wall.checkSelfIntersections`
to test selected CGNS facets for intersections and overlaps with exact
predicates. The sweep is off by default and runs on the CGNS reader rank.
A native bare-wall archive reuses the imported geometry and body metadata.
Moving imports use
`ImmersedSurface` and its convex exterior-plane test. For stationary imports,
`StationaryWallSupport` retains the static builder's whole-box certificates.
Only band centers require a side decision. Exact closest-feature ties use
the incident facets, with vertex angles as weights in three dimensions.
The center mask has its own occupancy and volume checks and ghost exchange.
The ACM pressure-component calculation still operates on this final mask.

The tree routes wall primitives within seven local cell widths to each
owner during setup. A local spatial index checks visibility of the projected
intercept from its fluid owner and each fitted donor. Interior fluxes use the
whole Cartesian surrogate face. The default interior check requires a clear
segment between the two active cell centers. Set
`mesh.cartesian.wall.requireInteriorFaceVisibility` to `true` for the
additional check that both paths to a face sample are clear or enter the same
wall patch once. Solver setup and targeted wall refinement use the same
setting. A separating sheet between active centers,
ambiguous feature or missing support fails setup. Refine the wall band in that
case. The rank containing the facet centroid assigns its physical quadrature
weight once.

For stationary mesh preparation, `MarkFacesForRefinement` runs the same
interior-face checks and marks the owned incident leaves below a specified
level cap. Each rank checks its own side of a shared face. After refinement
and 2:1 balance, a whole-box certificate still covers any descendants. For
subdivided wall-band leaves, `CertifyRefinedBox` tests the child box against
the retained wall primitives on the original owner. Rebuild the wall support
and check the resulting faces before saving the mesh for solver ingress.
On an exact nonperiodic lattice, the refinement preparation can route
facets to conservative envelopes of owned and face-ghost wall-band leaves.
The solver prepares its usual support when it reads the completed archive.
These sweeps reuse the per-rank OpenMP team for independent facet preparation,
point classification and face checks. Cauchy also prepares the shifted face
traces in parallel. Marked rows, canonical face order and MPI collectives
remain deterministic.

### Stationary reconstruction

Write $B$ for the visible wall projection and $F$ for the Cartesian
flux point. On an analytical sphere a grazing cell may be outside the
body and behind the tangent at the nearest point to $F$. In that case
the radial foot of the owner center supplies a visible projection.
The projection must still lie within two cell widths.

An imported stationary wall also tries the owner center’s nearest wall point
when the face’s nearest point is occluded or points away from the owner.
The alternative requires an unobstructed path to the owner, a positive
outward-normal displacement and a distance of at most two cell widths from
the face sample. A projection query needs a wall point and normal even for
a nearly tangent face sample. Cell classification separately requires a
resolved material side.

Direct P1 switches only affected owners to a scaled least-squares fit
using adjacent means and observations at $B$. Pressure has no wall
observation. Perfect-gas differences are linearized at the mean in
pressure, velocity and temperature, then mapped back to conservative
slopes. A filtered pseudoinverse retains the resolvable combinations
of slopes. `absoluteCutoff` acts on the dimensionless design.

VR removes the immersed faces from the ordinary functional. It adds a
quadrature penalty at physical intercepts, normalized to
`wallPenalty` times $h^{d-1}$ per affected cell. The sweep applies the
prepared local inverse before relaxation and any limiter blending.
For slip the three momentum columns share a normal projection block.
The isothermal target uses the current pressure at $B$ to recompute
density and internal energy. No stored mean is overwritten.

For prescribed components the final shifted trace is
$P(F)+g(B)-P(B)$. The convection pair reflects velocity about that
trace. The viscous penalty uses the trace directly. Isothermal shifting
preserves the one-sided pressure at $F$. At adiabatic walls the temperature
gradient loses its component along the physical normal. All fluxes use
Cartesian subface measure. The physical quadrature rule serves loads.

### Equilibrium wall columns

For stationary isothermal perfect gas, enable
`numerics.wallModel.search.enabled` and set `wallModel.eta` and
`wallModel.lambda` to zero. Use polynomial viscous gradients, set
`execution.overlap` to false and leave `noRsOnWall` false. A list in
`search.zones` selects immersed wall zones. An empty list selects every
eligible stationary immersed wall. Search lengths use
`wallModel.referenceLength`. Each regional override applies to physical
quadrature sites within its bounds.

Setup clips each normal ray to actual leaves in root coordinates.
Only positive-length visits count toward `skipLayers`. A center must have
positive projected height within its interval and satisfy the transverse
offset limit. Each candidate needs two unobstructed segments, one on the
normal starting at the physical wall and one from the wall to the center.
The full prefix is checked even for a positive minimum matching height.
The station budget uses the same adjacent-pair selection as the fitted
wall model. Set `stations` to zero to retain all eligible candidates.

Each residual uses current cell means, including remote rows transferred
through the prepared route. Equilibrium selection prefers the lowest
eligible height in the wall-unit band. The first visible fluid station
can provide the molecular fallback outside the requested matching band.
Without a valid match the resolved flux remains. A physical site has
one assigned Cartesian receiver. Its area contributes once to integrated
shear and heat. Only the modeled fraction of the resolved shear and heat
is replaced. The normal viscous stress, pressure and corresponding work
remain in the numerical flux. The same correction enters both members of
the positivity pair. Physical loads report equilibrium, molecular and
resolved site counts separately. Treat instantaneous startup and shock
interactions as separate accuracy checks for a chosen wall model.

### Reference projected fit

`CFV::ImmersedExtension` fits a quadratic velocity pinned to the no-slip
value at the intercept $b$. The motion center $c$ and derivatives are
absolute in the stationary world frame.

$$
u_w=v+\omega\times(b-c),\qquad
a_w=a+\alpha\times(b-c)+\omega\times(\omega\times(b-c)).
$$

The pressure fit is affine with prescribed normal derivative
$\partial_n p=n\cdot(\nu\Delta u-a_w)$, using the fitted Laplacian.
Here $p$ denotes kinematic pressure. Box moments include the variance
$h_i^2/12$ along each axis for each individual donor or target.
The search radius is four local widths. Up to 20 in-plane or 40
three-dimensional means enter a weighted least squares solve. Rank
loss, excessive condition number, missing projection and excessive
extrapolation fail the step. There is no silent nearest-neighbor fallback.

Cauchy samples the dependent polynomial directly at a face midpoint.
Green–Gauss reconstruction and the viscous penalty use this trace.
For the Riemann pair, reflect velocity about the trace and keep the
one-sided reconstructed pressure. Reflecting an additional imposed
pressure would also drive the dissipative ACM continuity flux.
The solver eliminates ghost values, so a visualization hole is never
a stored ghost solution. This is a full-face extension scheme.
It does **not** clip volumes or integrate flux over the moving physical
boundary. Actual fluid-volume conservation, pressure smoothness at
crossings and a particular coupled convergence order are not guaranteed.
The approximate implicit boundary matrix keeps its ordinary no-slip
linearization and lags the donor dependence. The nonlinear residual
refreshes these values on every evaluation. Inspect momentum and the
independent ACM algebraic-rate tolerance, including cap reports.

## Moving and restarting

For one body, use `immersedWall.motion.center`, `translationVelocity`
and `angularVelocity` for constant motion. Alternatively populate
`immersedWall.bodies` with one `{body, motion}` entry per analytical
solid ID. A table is required for multiple bodies. Leave the singleton
motion at its defaults when using this table. The motion center is the
pivot in the reference geometry. To prescribe a general law use
`SimulationConfig::WithImmersedTrajectory(provider)` for a singleton
or `WithImmersedTrajectory(bodyID, provider)` for a table entry.
Use an immutable `PrescribedTrajectory`. Provide consistent absolute center, unit
quaternion (w, x, y, z), linear and world angular velocities and both
accelerations at every requested time. Provide a nonzero law revision
and an upper bound on material travel over the **whole** interval for
all points in the requested ball. Samples are audited, but the bound
remains a caller obligation. The default travel limit is 0.5 times the
globally finest realized leaf width. Lower it via
`immersedWall.maximumTravelFraction`. Include rotational travel even for
a centered sphere. An excessive step is refused before iteration.

## History and implicit stages

Call `Simulation::Advance` for `bdf1`, `trapz`, `esdirk2`, `esdirk3`,
`esdirk4` or `ditr`. Each sampled time has its own center classification
on the same candidate tree. ESDIRK coefficients are consumed in tableau
order, even when stage times go backwards. A wall can uncover and cover
a center within one step. Only sampled roles enter the discrete equations.

[ImmersedClassification](../../src/Geom/Cartesian/ImmersedGeometry.hpp)
admits the ordered catalog and poses for the candidate tree together.
Analytic bodies classify centers locally. For moving imported surfaces,
Geom packs the in-bounds centers and required fluid probes for all samples
before one call to [BoundaryQueryBatch](../../src/Geom/Boundary/PreparedBoundaryQueries.hpp).
Each sample has a distinct reply buffer. A center on the surface is solid,
and a required fluid probe there rejects the candidate. One packed sum
checks that every sampled body covers a center. Credit rounds can repeat
for large point sets. A new tree partition requires new local center rows.
Stationary imported walls retain the prepared whole-box certificates and
use their separate local center classification in the forcing band.

Geom builds one [numerical space](CartesianDomain.md#numerical-rows-and-material-leaves)
from the union of the required samples. A leaf outside this union needs no
solution slot. A center exposed only at an intermediate sample keeps the
same slot through the interval. Its stage activity and incident faces decide
whether that slot supplies an equation. A dependent ghost trace does not
allocate an additional independent mean.

1. For a method with an initial rate, evaluate the spatial residual at
   the accepted pose on the accepted tree. Check its algebraic RMS there.
   When the tree changes, map old means onto the trial tree at the old
   pose. Use the direct P1 polynomial at child centers and volume-weighted
   restriction. Map rates piecewise constantly on refinement and by
   volume on coarsening. Reject any old-pose overlap of different roles.
2. A row that needs history while its center was solid receives the
   old-pose constrained extension, using only independent fluid rows at
   that time. This includes centers that become fluid temporarily.
   For missing momentum rates, differentiate no slip along the material
   path,
   $$\partial_t u(b,t) = a_w - (\nabla u)(b,t)\,u_w.$$
   Fit same-time donor rates using this intercept constraint. An absent
   pressure equation contributes zero algebraic defect. ACM pressure
   has no physical time derivative.
3. On each implicit stage freeze its geometry for the nonlinear solve.
   Retired rows have no independent equation. Extend a completed DIRK
   rate only where a later stage needs it. In coupled DITR also refresh
   the middle and endpoint rate extensions each sweep, and the endpoint
   means needed by middle-only rows. With different supports, evaluate
   the endpoint integration defect and the middle equation defect
   separately on their own fluid rows. The stopping controller takes
   the larger component norm. With identical supports use the standard
   combined DITR defect. Check each stage's ACM rate on its own volume.
4. Publish the endpoint tree, mask, fields and clock only on acceptance.
   Reacquire domain references after a successful advance. Use
   `LastImmersedUpdate()` for global counts. Refinement, coarsening
   and migration count target leaves. Fresh and retired count role
   changes on the target tree between the two endpoint poses.

ACM enforces continuity on the current fluid rows. For IBM,
`RateHistory::DifferentialOnly` projects the known rates in each
implicit equation with $M=\operatorname{diag}(1,1,1,0)$. In DIRK
the raw pressure defect of a previously checked stage has no physical
time derivative to contribute to the new stage. In DITR this applies
to the initial rate and to the other iterate in each correction.
All cross-stage momentum terms stay intact.

In DITR the simultaneous continuity block for the middle and endpoint
rates has determinant $-w_1c_3$. Enforcing the two individual stage
constraints is equivalent for a nonsingular block with a consistent
initial state. Where only one stage is fluid, only its diagonal
constraint remains. The controller still measures the original coupled
residual from both raw iterates and checks each continuity RMS. The
contractivity restriction on the full-rate pressure sweep remains in
force in fitted moving overset mode. Other solver modes retain their
existing time sources.

Use the momentum components for relative convergence and set
`implicit.algebraicRateTolerance` for the independent spatial continuity
RMS. Adding `p` to `residualComponents` also requires relative or absolute
convergence of the assembled pressure defect. This extra condition can
be expensive for small steps. Enable `rejectUnconvergedStages` for
validation. Choose compatible initial data and check for rejection or
exhausted correction budgets. The time tableau alone gives no order
guarantee across discrete changes of support.

## Output and restart

For steady stationary IBM, steering and field snapshots can run at a
completed nonlinear correction. Other IBM solves process control and
ordinary field output at accepted steps. Use `visualizationIncludeHoles` as desired.
Fixed-mask statistics are unavailable. For a restart use a full-mesh
checkpoint, the same wall file when applicable, the same motion law
and the same callbacks if prescribed. `RestartGeometryFactory` rebuilds
the posed mask at the accepted clock before `ReadCheckpoint`. A same-rank
restart restores the writer’s tree cuts unless `mesh.repartition` is
selected. Other rank counts read an even SFC partition. Revisions,
surface fingerprints and sampled kinematics guard against using a
different body or law. Callback functions are never serialized.
For a stationary wall, `--restart-mode meansOnly` can start a new
numerical configuration from the saved cell averages on that same mesh
and at the accepted clock. The solver rebuilds the immersed reconstruction
constraints for the requested degree.

`Simulation::MeasureImmersedLoads()` integrates pressure and symmetric
viscous stress on the physical surface and reports the moment about
the motion center. ACM values are per unit density. Two-dimensional
values are per unit depth. The rule uses
facet centroids or fixed angular samples for analytical shapes.
Pass a body ID to select a single wall. Without an ID the result sums
individual forces and moments, each taken about its own pivot.

When `output.forceZones` includes an immersed wall, the initial and
selected accepted history rows integrate its physical force in both
steady and transient runs. The separate boundary CSV and
`output.boundaryFacialFluxes` in `_bnd.vtkhdf` sample the numerical flux
on full Cartesian faces at the accepted time. See
[endpoint refresh](CauchyOutput.md#boundary-visualization) for the reuse
conditions and cost.

Set `output.immersedWall=true` to add a separate `_ibm.vtkhdf` artifact to
accepted visualizations. Set `output.implicit.immersedWallInterval` to a
positive iteration interval for wall-only internal output. Both are off
by default. An internal dump samples the observed iterate and its current
pose. DITR selects coupled stage 1, the endpoint. The trial, attempt,
stage, iteration and observation sequence distinguish retries. The
`ObservationProvenance` and `EvaluationTime` fields follow the detached
snapshot through asynchronous output. No internal checkpoint is created.

Each display cell represents one original facet or one deterministic
angular patch. Recombine identity fields with `(High32 << 32) | Low32`.
Use `Area`, the physical quadrature weight, for surface integrals.
Analytical chords can have a different area. `PressureForce` and
`ViscousForce` are **integrated forces on the body** with conventions
$-p n$ and $\tau n$ for body-outward normal $n$. Sum them directly.
`Moment` is about `MomentPivot`. `TangentialTraction` is per area.
`HeatIntoWall` is integrated heating. `MechanicalPower` uses the local
rigid velocity dotted with the force. `UnsignedLeakage` is a velocity
defect. These estimates do not define a conservative mass, species or
energy flux. Inspect the `Available` flags and `StateFallbacks` before
interpreting zero entries. Capturing the wall retains site rows only
for the requested artifact. Accompanying body history uses the same
integration.

The stationary observer reads the direct P1 gradient or finalized
polynomial used in the matching spatial evaluation, including limiting
and positivity adjustments. The physical load observer launches no reconstruction sweeps or RHS.
The solver must publish any startup reconstruction before observation.
Output alone leaves the initialized modes unchanged. All requested
bodies share those inputs. Only integrated results and weak input
identities are cached. The next spatial evaluation, a replacement
workspace or an accepted state edit invalidates reuse on all ranks.

If the current state lacks a matching spatial publication, measurement
uses the accepted cell means and zero slopes. This applies at cold
start, after a means-only restart, or after a state change without a
new spatial evaluation. In this case `stateFallbacks == sites`.
Resolved shear and conductive heat based on those slopes are zero.
Do not interpret those initial values as resolved wall stresses.
Enabled wall-model stations still use the current means. An input
write must finish before measurement.

Each physical site belongs to one visible same-patch Cartesian receiver.
The diagnostics include integrated heat
into the wall, unsigned normal velocity before shifting, pressure extrema
and inadmissible site fallbacks. The ACM normal momentum defect uses a
local gradient-difference fit for P1 or the polynomial Laplacian at the
site for higher orders. Incomplete P1 fits are counted and excluded
from that defect. No wall pressure correction is applied. Checkpoints
include the method, polynomial order and wall fit settings. Older
immersed checkpoints imply the reference projected fit.
