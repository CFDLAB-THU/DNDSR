# A moving immersed wall on a fixed Cartesian tree

Enable `defaults.immersedWall.enabled` in a transient case. See the
[translating and spinning disk](../../cases/cauchy/cartesian/acm_immersed_disk.json).
Run from the build directory with the ordinary Cauchy executable.

```sh
mpiexec -np 4 app/cauchy.exe --no-control ../cases/cauchy/cartesian/acm_immersed_disk.json
```

## Scope

One stationary CPU Cartesian domain on the supplied communicator supports
one closed convex body. Use an analytical disk or sphere in
`mesh.cartesian.solids`, or a selected P1 CGNS line or triangulated shell
in `mesh.cartesian.wall`. Give it a unique resolved `noSlipWall` zone
without an additional prescribed velocity. The equation is laminar
Newtonian ACM with constant kinematic viscosity, no volumetric source
and unlimited direct P1 Green–Gauss reconstruction. Set both `limiter`
and `p1Limiter` to `none`. The [static body forcing](CauchyBodyForcing.md)
and [separate static contract](CartesianDomain.md) remain available when
this option is off.

The tree comes from the usual sizing and balancing pipeline. Select
resolution for the whole swept region before starting. Topology and
ownership stay fixed. The initial material surface is also used by
the static sizing pipeline. Disable interior size exclusion when a
fine zone initially inside the solid will become fluid. Keep the wall
resolved, well inside the root and away from periodic seams. A convex
support check and a nonempty solid mask cannot determine whether a thin
feature is physically resolved. There is no automatic refinement,
redistribution, GPU path or simultaneous overset coupling in this mode.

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

Use `immersedWall.motion.center`, `translationVelocity` and
`angularVelocity` for constant motion. For other trajectories supply
`SimulationConfig::WithImmersedTrajectory` with an immutable
`PrescribedTrajectory`. Provide consistent absolute center, unit
quaternion (w, x, y, z), linear and world angular velocities and both
accelerations at every requested time. Provide a nonzero law revision
and an upper bound on material travel over the **whole** interval for
all points in the requested ball. Samples are audited, but the bound
remains a caller obligation. The default travel limit is 0.5 times the
globally finest realized leaf width. Lower it via
`immersedWall.maximumTravelFraction`. Include rotational travel even for
a centered sphere. An excessive step is refused before iteration.

Call `Simulation::Advance` for BDF1. At the endpoint a surviving row
keeps its old mean. A fresh one gets an old-pose full-box extension
from old fluid donors. A retired one leaves the equations. The endpoint
mask stays fixed during nonlinear correction. When roles change, a
provisional Domain reuses the tree, rebuilds activity-dependent operators
and inherits accepted controls. Rejection retains the previous accepted
fields, mask and clock. Reacquire domain references after each successful
advance. Use `LastImmersedUpdate()` for global counts.

Trapezoidal, ESDIRK2/3/4 and DITR require fixed geometry throughout the
step. They can handle spin about a stationary analytical sphere or disk
center. For a supplied spin, certify zero center motion via
`travelUpper(begin,end,0)`. Endpoint coincidence alone is insufficient.
The travel guard checks stage samples as well as the midpoint and endpoint.
An inconsistent initial ACM rate is rejected. For DIRK tests, include
`p` in `implicit.residualComponents` along with momentum. The pressure
defect contains earlier stage rates. Satisfying a spatial RMS threshold
at an early stage alone can leave later stages unable to satisfy that
same threshold. Keep `rejectUnconvergedStages` enabled for validation.
A moving surface would
need consistent historical and intermediate rates for fresh rows.
This version refuses that case, explicit stepping and BDF2.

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
The wall zone in `output.forceZones` uses these forces. Numerical boundary
flux records still refer to full Cartesian faces.
