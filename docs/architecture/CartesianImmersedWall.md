# Moving immersed walls on a Cartesian tree

Enable `defaults.immersedWall.enabled` in a transient case. The
[translating and spinning disk](../../cases/cauchy/cartesian/acm_immersed_disk.json)
uses a fixed tree. The [moving pair](../../cases/cauchy/cartesian/acm_immersed_pair.json)
uses two material IDs, ESDIRK2, wall-following resolution and a uniform
co-moving fluid. Run with the ordinary Cauchy executable from the build directory.

```sh
mpiexec -np 4 app/cauchy.exe --no-control ../cases/cauchy/cartesian/acm_immersed_pair.json
```

## Scope

Use one CPU Cartesian domain on the supplied communicator, in fixed
world axes. Specify analytical disks or spheres in `mesh.cartesian.solids`.
A single convex P1 CGNS line loop or triangulated shell is also supported
on a fixed tree via `mesh.cartesian.wall`. Assign each body a distinct
resolved `noSlipWall` zone with zero extra prescribed velocity. Reserve
these zones for the immersed bodies. Use laminar Newtonian ACM with
constant kinematic viscosity, no volumetric source and unlimited direct
P1 Green–Gauss reconstruction. Set both `limiter` and `p1Limiter` to
`none`. The [static body forcing](CauchyBodyForcing.md) and
[static Cartesian contract](CartesianDomain.md) remain available separately.
GPU, FAS, steady or multistep stepping and simultaneous overset coupling
are outside this mode.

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
  the existing tree. This evaluates the field across local leaves. The
  tree can migrate on its SFC when the peak leaf count exceeds 1.1
  times the mean plus one. Keep this candidate order for every stage.
  The finest realized width must stay constant.
* Keep each body resolved and inside the root, away from periodic seams
  and other surfaces. The initial gap between bounding balls must
  exceed four finest widths plus twice the largest travel bound for the
  step. Each actual projection also checks its local four-width donor
  neighborhood against every other ball. A nonempty center mask alone
  does not establish physical resolution. Narrow gaps and contact can
  fail these guards.

## What the boundary condition means

The equation set consists of leaf centers outside the posed body.
Contact is solid. All state arrays keep their tree indexing. A fluid
row represents a full-box mean of a smooth extension, including in
boxes touching the wall. Two fluid neighbors exchange a common full-face
flux, including across 2:1 subfaces. A solid row needed at a fluid face
has dependent ghost data. Other solid rows are unused. Neither kind
of solid row supplies an independent residual, history or donor mean.

`Geom::Cartesian::ImmersedSurface` projects the face center to the
represented wall and returns its outward normal. Imported faces are
checked for consistent orientation and convexity during setup. The
distributed supporting-plane check streams bounded vertex batches past
each local facet. It takes quadratic global work in the number of facets
and is suited to modest shells. The fitted stencil uses only current
active centers strictly on the exterior side of this plane. The dyadic
tree routes local box intersections to candidate ranks. A sparse transfer
pulls selected independent means on each residual evaluation.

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

Use accepted-step output, with `visualizationIncludeHoles` as desired.
Control requests are processed at step boundaries. Fixed-mask statistics
and internal snapshots are unavailable. For a restart use a full-mesh
checkpoint, the same wall file when applicable, the same motion law
and the same callbacks if prescribed. `RestartGeometryFactory` rebuilds
the posed mask at the accepted clock before `ReadCheckpoint`. A same-rank
restart restores the writer’s tree cuts unless `mesh.repartition` is
selected. Other rank counts read an even SFC partition. Revisions,
surface fingerprints and sampled kinematics guard against using a
different body or law. Callback functions are never serialized.

`Simulation::MeasureImmersedLoads()` integrates pressure and symmetric
viscous stress on the physical surface and reports the moment about
the motion center per unit density, per unit depth in 2D. The rule uses
facet centroids or fixed angular samples for analytical shapes.
Pass a body ID to select a single wall. Without an ID the result sums
individual forces and moments, each taken about its own pivot. Zones
in `output.forceZones` use the corresponding physical wall forces. Numerical boundary
flux records still refer to full Cartesian faces.
