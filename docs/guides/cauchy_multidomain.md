# Cauchy multidomain configuration and restart

Each domain owns prepared unstructured or Cartesian geometry, equation state
and numerical operators. `Simulation` owns placement, the shared clock,
directed interface connections and any rank-local coupled linear system.
Initial conditions, boundaries, numerics and implicit controls belong to each
domain. See [mesh and coupling modes](../architecture/Cauchy.md#mesh-and-coupling-modes)
for the lifecycle of each geometry.

## Configuration shape

Resolution applies schema defaults, the domain's selected root profiles, root
`defaults`, domain `overrides`, then CLI JSON-pointer overlays. The expanded
root has `domains[i].settings`; maintained input uses `overrides` instead.
Named boundary IDs are local to each mesh/domain.

The following illustrates four control ranks split into two domain groups. It
assumes the two CGNS files contain a boundary named `SLIDE` and have no other
unmapped physical boundaries. Supply all names/zones required by real inputs.

```json
{
  "defaults": {
    "equation": {"system": "compressible", "eos": "perfectGas"},
    "initialPrimitive": [1, 0.1, 0.2, 0, 1],
    "mesh": {"dimension": 2, "boundaryIds": {"SLIDE": 101}},
    "boundaries": {"101": {"kind": "interface"}},
    "numerics": {"reconstruction": "variational", "cfv": {"maxOrder": 3}}
  },
  "domains": [
    {"name": "outer", "ranks": [0, 1],
     "overrides": {"mesh": {"file": "outer.cgns"}}},
    {"name": "disk", "ranks": [2, 3],
     "overrides": {"mesh": {"file": "disk.cgns"},
                   "motion": {"angularVelocity": [0, 0, 0.02], "center": [5, 5, 0]}}}
  ],
  "interfaces": [
    {"donor": "outer", "receiver": "disk", "donorZone": 101, "receiverZone": 101, "maxGap": 0.02},
    {"donor": "disk", "receiver": "outer", "donorZone": 101, "receiverZone": 101, "maxGap": 0.02}
  ],
  "time": {"method": "ssprk3", "dt": 0.002, "steps": 1000},
  "output": {"prefix": "output/vortex"}
}
```

Omitting `ranks` assigns all control ranks to that domain. Shared-rank domains
execute their local phases in the agreed domain order; disjoint groups may run
concurrently. Python supplies one mesh slot per configured domain, using `None`
exactly on ranks outside that domain. Mesh communicators must have the same
membership and order as the configured domain group. Keep every control rank
in the same `Simulation` collective call sequence.

Surface interfaces are directed point-interpolation connections. Use two
entries for a two-way connection. The donor and receiver zone numbers need
not be equal. All entries must select the same `refreshCadence`. The default
`stageFrozen` retains the stage packets. Set `nonlinearIteration` on every
connection to resample during each implicit round and permit a rank-local
correction on compatible stationary patches.
Connected domains must agree on the equation, material properties and code-unit
scales. ACM resolves pressure references on the active-cell graph. A pressure
outlet or pressure-fixing farfield must reach every island in its connected
component through the directed samples. Closed components require strong
connectivity and receive one independent target each. Reference mesh coordinates
stay fixed. At an interface, absolute momentum (compressible) or absolute
velocity (ACM) is rotated into the receiver axes. Pressure and turbulence
variables transfer as scalars. See the [ACM qualification cases](../architecture/CauchyACM.md).

For SA and SST, each mesh supplies its own nodal wall-distance field. When
that field is absent, setup searches for no-slip walls on the domain
communicator. In a fluid region whose nearest wall belongs to a different
domain, this search misses that wall. Relative motion can also change which
wall is nearest. Include this limitation when interpreting turbulence sources
near a moving interface. The moving-disk SA/SST qualification covers wall-free transport.

## TreeOverset on the CPU

Multidomain execution requires CPU kernels on every domain. Supply the
simulation communicator and give each domain its ordered subset of ranks.
Use the root `treeOverset` object for one Cartesian BG and one or more P1
unstructured FGs. A zero `motionInterval` (the default) selects stationary
assembly. A positive interval enables [prescribed fitted motion](#prescribed-rigid-motion-with-fitted-walls).
The following stationary settings
refer to two domain names and the FG's physical wall and outer boundary zones.

```json
{
  "linearCoupling": "rankLocal",
  "treeOverset": {
    "background": "fluid",
    "foreground": [
      {"domain": "collar", "wallZones": [101], "farZones": [102],
       "solidPoint": [0, 0, 0], "nodalDistanceError": 0}
    ],
    "placement": "weightedSFC",
    "foregroundPolicy": "B",
    "overlap": 0.08
  }
}
```

Use `retain` for independent, partially shared or disjoint rank lists. Joint
`weightedSFC` requires identical ordered groups covering the entire supplied
simulation communicator. It uses the BG ordering,
active weights and configured load and locality thresholds. `forceCuts`
applies the proposed initial cuts unconditionally. The final owner map,
holes and entity indices stay fixed until reassembly. A moving interval
updates point locations and donor addresses at each requested physical stage.

The default FG policy B uses the repaired shared distance interpolation.
Policy A makes staircase decisions and is limited to stationary assembly.
`backgroundMinActiveIntervals` defaults to zero. A positive value delays
optional BG deactivation. Loss of a hole certificate activates a BG cell
immediately. See the [geometric rules](../architecture/TreeOverset.md).

At an idle accepted boundary, every control rank can call
`Simulation::UpdateTreeOverset` with an `OversetUpdateRequest` from
`Cauchy/Geometry/TreeOversetRuntime.hpp`. A size update supplies the
complete physical size field, version and refinement limits. Only joint
placement permits new joint partition controls. Distributed refinement
redistribution requires every rank to participate in the BG. Reacquire
domain references after publication. The accepted clock does not advance.

Old active means are copied on equal cells and volume-weighted on complete
coarsening pieces. Strict children and activations sample the old accepted
polynomial using `treeOverset.transferOrder` (default 2). Use a positive
interior rule. Setting `reconstruct=false` requests piecewise constants.
For Cartesian degree two or three use order 2 or higher. Each contribution
must pass the receiver's physical admissibility policy. The final means
must pass too. On failure, `allowConstantFallback` retries the whole transfer
at constant order to preserve complete sibling averages. Missing donors and
disagreements with the FV volume reject the transaction. There is no promise
of conservation across different domains. A pure ownership change can
preserve compatible VR guesses. Changed supports start with zero modes.
`localRowSeed` adds one frozen-neighbor sweep before ordinary reconstruction,
and `refreshReconstruction` requests an extra limiter and reconstruction
pass with updated traces. Reassembly requires one complete overset group,
single-step history and disabled fixed-mesh statistics.

Use closed, consistently oriented, star-shaped walls with a supplied interior
point visible from all wall facets. Configure those zones as slip or no-slip
walls. A single filled interpolation patch can use an empty wall list. With
multiple foregrounds, all need distance data. Supply the additional nodal
distance uncertainty in mesh units. The setup also bounds interpolation over
each P1 cell. Choose overlap and clearance in the same units. Setup rejects
an unresolved active BG center in a solid, a missing donor or a mixed
solid/fluid receiver face. The optional `exposedWallZone` selects a physical
wall condition for fully exposed solid patches. The default BG receiver zone
is 10001. Setup assigns interface conditions to receiver zones.

Use the [implicit controls](../architecture/CauchyImplicit.md) for assembled
ILU, SGS or Jacobi. The default `linearCoupling` value `auto` resolves to
`rankLocal` for supported implicit interface systems. It adds directed
receiver-to-donor matrix blocks. Check the resolved root for the selected
scope. Use explicit `rankLocal` to reject an incompatible setup, or
`perDomain` for independent linear solves. Both choices retain nonlinear
interface refresh on TreeOverset. Observe per-domain linear work with `Domain::LocalLinearWork`
and the combined solve once with `Simulation::RankLinearWork`. Both return
local snapshots for the current solver instance. Matrix and ILU bytes count
numeric tables, including both native ILU value buffers. Increment and frozen
mean bytes count logical incoming halo values. The collective
`GetInterfaceDiagnostics` reports cumulative remote sample bytes separately.
These counts exclude MPI protocol overhead.

### Equation fields and interface reconstruction

All members use the same physical equation, material, species order and
reference units. CPU domains can use different AoS/SoA layouts and group
their fields as `coupled` or `equationBlocks`. During reassembly the solver
checks a complete logical row. A rigid transform rotates momentum for gas
and velocity for ACM. Pressure, energy, turbulence and species are scalars.

Use the same CPU reconstruction and limiter combinations as on an individual
unstructured domain. In particular, ACM uses unlimited modal VR or the
admitted direct P1 controls. Perfect gas supports degree 2 and 3 LVR with
v1, v2 or v3 and a P1 reference limiter. Cantera mixtures use Rusanov and
the ordinary non-LVR limiters. For reacting mixtures specify the mechanism
and scales and select coupled chemistry or Strang splitting. Enable
positivity controls when a species can approach zero.

An overset sample may fall outside the points tested by the cell limiter.
For RANS, mixtures or positivity-controlled donors the sender checks the
reconstructed logical row. If it is inadmissible, every field at that point
comes from the same donor mean. The receiver still validates the packet.
`GetInterfaceDiagnostics().meanFallbacks` counts replacements across ranks
since this interface object was created. This is separate from a Riemann
flux fallback or a whole reassembly retry.

ACM supports SA, Wilcox and SST. Compressible RANS also supports realizable
k-epsilon. On reassembly the Cartesian wall-distance search incorporates
posed no-slip facets from the fitted grids. Those background distances stay
fixed over the interval. Choose the interval with wall travel in mind.
When DES dissipation is selected, enable it on both sides. The receiver uses
the donor cell's shielding value at the same query as the flow packet.
The first predictor uses the shielded RANS limit until gradients exist.
DITR stores each stage's donor and receiver addresses separately, including
the rows used for admissibility and auxiliary fields.

### Prescribed rigid motion with fitted walls

Set `treeOverset.motionInterval` to a positive physical duration. Each FG
entry needs a reference ball radius `motionRadius` about its motion center
and a fixed upper bound `displacement` on the travel of any material point
in the ball over one interval. Include rotation in this bound. The root and
the BG stay fixed. A zero interval selects stationary operation.

For instance, these settings apply to a foreground named `collar` whose
material mesh fits inside a ball of radius 2 about the origin. Provide its
mesh, rank group, wall conditions and the BG in the usual domain inputs.

```json
{
  "time": {"method": "bdf1", "dt": 0.005, "steps": 40},
  "treeOverset": {
    "background": "fluid",
    "motionInterval": 0.01,
    "foregroundPolicy": "B",
    "foreground": [
      {"domain": "collar", "wallZones": [101], "farZones": [102],
       "solidPoint": [0, 0, 0], "motionRadius": 2, "displacement": 0.006}
    ],
    "overlap": 0.08
  }
}
```

On that domain use `overrides.motion.center = [0,0,0]`,
`translationVelocity = [0.1,0,0]` and `angularVelocity = [0,0,0.2]`.
The speed bound is 0.5 and the travel is at most 0.005. The margin and
mesh must also admit the complete swept geometry. Keep fitted walls active,
keep the body clear of periodic image crossings, and leave
`exposedWallZone` zero. A swept solid touching unsupported active BG fluid
or an exposed fitted face fails admission. Reduce the interval or change
the mesh before starting. A standalone moving IBM case uses its own
immersed wall settings. It does not supply exposed walls in a fitted group.

### Analytical motion in cauchy.exe

The normal JSON entry point can evaluate prescribed poses and derivatives
at arbitrary absolute times, including retries and repeated DITR stages.
Use the same motion object for a fitted domain's `overrides.motion`, a
single `immersedWall.motion`, or an entry of `immersedWall.bodies[].motion`.
An immersed domain itself remains stationary. For example, this wall
translates sinusoidally and rotates at 0.3 radians per unit time.

```json
{
  "center": [1, 0, 0],
  "exprtk": {
    "maxTranslationSpeed": 0.2,
    "maxAngularSpeed": 0.3,
    "exprs": [
      "x := x0 + 0.2*sin(t); vx := 0.2*cos(t); ax := -0.2*sin(t);",
      "qw := cos(0.15*t); qz := sin(0.15*t); wz := 0.3;",
      "0;"
    ]
  }
}
```

Each evaluation starts with reference center `x0,y0,z0`, position
`x,y,z` equal to that center, unit orientation `qw,qx,qy,qz = 1,0,0,0`
and zero derivatives. Supply the world components `vx,vy,vz`, `wx,wy,wz`,
`ax,ay,az` and `alphax,alphay,alphaz` for translation and rotation.
Finish with a zero result. The program supplies the derivatives explicitly.
Leave the constant velocity settings zero. Use only trusted expressions
and ensure the derivatives match the pose throughout the motion.

The two speed bounds must cover the **whole** time horizon. A point at
radius at most R can travel at most Δt times (maxTranslationSpeed + R
times maxAngularSpeed). The solver rejects contradictory samples.
Sampling alone cannot prove that a user-supplied bound holds between
samples. Keep the same law and reference geometry for restart.

For a fitted moving grid, each entry in `treeOverset.foreground` may
specify `sizeRegions` and `sizingExclusions`. The first uses the same
region and side-length pairs as the Cartesian background. The second
is an array of bare region objects. Both use **reference mesh coordinates**
and move with the foreground frame. Stationary background regions stay
in world coordinates. For a radius 0.5 collar centered at [1,0,0], an
example fragment is

```json
{
  "sizeRegions": [
    {"region": {"kind": "sphere", "center": [1,0,0], "radius": 0.58}, "size": 0.015625}
  ],
  "sizingExclusions": [
    {"kind": "sphere", "center": [1,0,0], "radius": 0.499}
  ]
}
```

Only exclude a region known to be inside the represented solid. The
background base size replaces regional caps only for a fully contained
box. Balance can still refine such boxes. Exclusions never set a hole or
impose a wall BC. Initial assembly and each subsequent stationary update
combine the posed and stationary caps through the same regional sizing
function. Existing explicit API updates remain caller-controlled.

The ordinary C++ application owns the time loop, HTTP steering,
per-domain history, checkpointing and visualization for all these modes.
Change the nonlinear limit on every rank-coupled domain in a single
patch to `/domains/i/settings/implicit/iterations`. For DITR, leave
`time.ditr.iterations`, `minIterations`, `relativeTolerance` and
`absoluteTolerance` unset for the corresponding domain controls to be
steerable. A patch to a shadowed field is rejected. Other patches preserve
the method overrides. Live linear controls follow the rank-local graph
through donor rematching and reassembly. IBM defers steering to the
boundary where the candidate mask and state commit.

For ACM with moving support, all participating domains enforce
[continuity at the current stage](../architecture/DITR.md#moving-acm-constraints).
An accepted step at the iteration limit is still flagged as capped.
Nonfinite states and invalid residuals remain fatal.

On accepted history rows, `overset_repartitioned` records whether the
published assembly repartitioned. `overset_migrated_fg_cells` counts the
foreground cells whose owner changed, summed over all bodies and ranks.
These values describe the assembly identified by `overset_epoch`. Count
each epoch once across domains and physical steps. Epoch zero can include
the initial partition. A later nonzero count verifies live migration.

### Programmatic motion and update requests

For a general trajectory, attach a `PrescribedTrajectory` from
`Cauchy/Motion/RigidMotion.hpp` to the resolved configuration with
`WithTrajectory(domainName, provider)`. Use a deterministic function of
physical time on every rank. Return the world center, unit quaternion
(scalar first), translational and angular velocities and optional
accelerations. Provide `travelUpper(begin,end,radius)` for the entire path
and a stable revision. Endpoint or stage checks cannot establish a valid
continuous bound on an arbitrary callback. Retain absolute fluid velocities
or momenta in each domain's axes. The flux accounts for grid velocity.

The driver uses the same `Simulation` clock and nonlinear loop as ordinary
domains. At a pending endpoint call `UpdateTreeOverset(request)` if the next
interval needs new sizing or placement controls. Otherwise
`PreparePhysicalInterval()` reassembles it automatically. Cap the next
whole step by the returned budget. `Advance(dt, acceptedTime)` also checks
the limit. A rejected trial can be retried with a shorter step on the
published assembly. A failed remap leaves the old epoch in place. Query
`GetOversetDiagnostics()` for local transfer, guard and phase counters.
Stage timing includes rejected work. Interface payload counters are global
and restart with the new interface object.

Use BDF1 as the baseline. Trapezoidal (`trapz`), `esdirk2`, `esdirk3`,
`esdirk4` and `ditr` have separate time and initial-rate checks. With
`rankLocal`, DITR uses one solve for the intermediate stage and another for the
endpoint on each correction round. Moving overset donors and rotations
are matched at both times. Enable
`implicit.rejectUnconvergedStages` to make an iteration cap a failed step.
Moving multistep methods, steady and explicit stepping, simultaneous
surface groups, multigrid, GPU multidomain and fixed-support
statistics are outside this path.

For moving fitted ACM with DITR, setup retains a conservative coefficient
screen based on the unprojected sequential pressure equations. It is
neither a stability proof nor a necessary condition for the projected
stage constraints. With intermediate fraction `a` the endpoint weight is
`w2 = 1/2 - 1/(6*(1-a))`. Require `abs(1+c3/(theta*w2)) < 1`, where
`c3 = -a*(1-a)` for U2R1 and `c3 = -a*a*(1-a)` for U2R2. At `a=0.55`
and `theta=0.9146` this admits U2R2 and rejects U2R1. For U2R1,
`theta=1.25` passes this algebraic screen. A rotating ACM solve can
still diverge at high pseudo-CFL and produce a nonfinite momentum flux.
Check nonlinear convergence and both continuity residuals.

A useful U2R1 starting point for moving ACM is
`time.ditr = {"variant":"U2R1","fraction":0.3333333333333333,"theta":0.8888888888888888}`.
This is an explicit choice. At one third the two simultaneous equations
reduce to [two-stage Radau IIA](https://assets.cambridge.org/97805218/06152/excerpt/9780521806152_excerpt.pdf#page=6).
The middle row has weights 5/12 and −1/12
and the endpoint row has weights 3/4 and 1/4. The weight 8/9 cancels the
lagged endpoint rate in the transformed middle equation.
Inexact corrections and interface coupling still affect the result.
Cauchy evaluates the initial rate to seed both stage guesses even though
the U2R1 interpolation and integration weights on it vanish at this fraction.

ACM pressure has no physical time derivative. If an explicit initial rate
is needed, Cauchy measures the discrete continuity RMS after remapping
and before publishing the new mesh. Relative-only control has no current
stage reference yet and records this value without a pressure repair.
To require a static repair above a physical threshold, supply a positive
`implicit.algebraicRateTolerance` and select a repair mode. The default
`treeOverset.initialRate.mode = "check"` rejects an over-limit transfer.
`traceSweeps` (default 1) controls reconstructed
exchanges following the predictor. The optional `pressure`, `coupled`
and `pressureThenCoupled` policies are bounded direct-gradient experiments.
They hold velocity fixed first in the pressure solve or allow a scaled
momentum response in the coupled solve. Set physical limits on
`maxPressure`, `maxVelocity` and `maxMomentumRate`. The computation
rejects excessive corrections or an unresolved constraint. Trial
correction is confined to setup or reassembly. Explicit initial rates
at intervening steps still have to pass the ordinary algebraic check.

The accepted endpoint uses freshly reconstructed interface values. Those
can differ from the traces in the last nonlinear residual. To test the
endpoint too, set `treeOverset.initialRate.checkEndpoint=true` for moving
ACM. This adds one spatial evaluation after the configured trace sweeps
and before committing the step. The refreshed RMS uses the endpoint's
observed reference without increasing it. A domain above its budget
rejects the trial collectively unless the relative-only solve reached
the allowed cap. An explicit absolute admission check remains in force.
Diagnostics report maximum RMS, maximum normalized error and number
of attempted checks in this assembly. Increasing
`traceSweeps` can improve consistency. Verify the ratio for each case.
If it stops improving, check convergence of the nonlinear solve itself.
An extra trace exchange leaves the candidate means fixed. The final
clock alone can hide an earlier over-budget step.

Policy B checks the old BG for every proposed FG activation. Missing
support defers that FG cell. The local `deferrals` list in
`GetOversetDiagnostics()` identifies each deferred cell by simulation
domain and material ID. A second consecutive deferral rejects the next
assembly by default. Set `treeOverset.rejectRepeatedDeferral=false` for
explicit review of repeated flags. The previous mask reproduces the
first deferral on restart. The ID join follows ownership changes.
Set `treeOverset.suppressCompetition=true` to protect BG cells near
possible changes of winner. Without a supplied `nextGapError` the test
treats any reachable competing body as a risk. A supplied finite bound
must include all pairwise score uncertainty in distance units. A loose
bound can keep too much BG active near a wall. The swept-wall safety
check and the actual old-donor check remain mandatory.

## Single-domain CUDA halo exchanges and reductions

Each domain selects its halo transport with `execution.communication` and its
numerical reduction backend with `execution.nonlinearReduction`. Set both to
`"nccl"` for CUDA halo payloads and device all-reductions through NCCL.
This setting requires a build with NCCL support. The reduction setting applies
to residual norms, linear products, positivity statistics and state extrema.
MPI remains available with `nonlinearReduction: "mpi"`.

Numerical operators bind resident results through `NumericalReductions::Bind`
and submit on the producing stream or a dependent communication stream. The
NCCL binding reduces device buffers directly. The MPI binding stages CUDA
operands in pinned host buffers. Host decisions use the same domain interface
through `Value` and `Reduce`. Mesh and communicator setup, inter-domain
coordination and output can still call MPI. Transfer preflight and collective
checks can also issue MPI calls when enabled.

## Mesh input and HDF archives

The C++ `Simulation` loader reads one CGNS or native distributed H5 mesh per domain
from `mesh.file`, distributes owned data and prepares native topology/ghosts.
CGNS boundary names require explicit `mesh.boundaryIds`; periodic translations
use `mesh.periodicLengths`, expressed in the input file's coordinate system.
Periodic matching happens before `mesh.scale`/rotation; the later geometry
transform updates both coordinates and periodic frames. For a unit-cube mesh
scaled by `2*pi`, specify periodic lengths `[1,1,1]`, not `[2*pi,2*pi,2*pi]`.
A shared multi-zone CGNS file is not automatically
split into fluid domains. Paths resolve relative to the executable's working
directory.

An injected C++ `Simulation::MeshFactory`, or Python's preloaded mesh list, may
supply prepared meshes without a file path. The rotating-vortex evidence driver
uses this path to generate its deterministic Delaunay outer/disk meshes.

Geom provides native HDF mesh archive readers:
`ReadNativeMeshArchiveOwned` restores owned arrays before preparation, while
`ReadNativeMeshArchive` also rebuilds ghost closure. Matching-rank or explicit
contiguous repartition reads are supported; a later mesh transition can apply
the desired computing partition. These readers can feed the mesh factory.
Set `time.partitionMeshOnly=true` or pass `--partition-mesh-only` to
`cauchy.exe` to prepare each domain's mesh and exit before FV setup.
For [Cartesian input](../architecture/CartesianDomain.md#generate-a-static-mesh),
including bare-BC CGNS, this writes the compact tree and solid snapshot to
`<output.prefix>-D<domain index>.dnds.h5` or `mesh.partitionOutput`.
The geometry archive contains no solution state. The following partition
and wall-distance controls apply to unstructured meshes.

For unstructured CGNS, the default filename follows Euler, for example
`cylinder.cgns_part_2.dnds.h5` on two ranks. Set `mesh.partitionOutput` to
choose another archive path. Domains writing the same source with the same
rank count need distinct destinations.

Partition-only archives store cell-to-node and boundary-to-node connectivity,
coordinates, element and boundary tags, and persistent cell, node and boundary
IDs. Periodic cones retain their ordered image labels and transforms. The
reader reconstructs the relations needed for partitioning from these cones.
Faces and optional edges are rebuilt for the final ownership. Older full
mesh archives remain readable. The partition-only HDF5 writer uses deflate
level 5 and chunks of 65,536 entries (64 KiB for array payload bytes).

Set `mesh.partitionWallDistance=true` to store the three-component nodal
distance vectors to the configured no-slip walls. The archive contains the
input-frame geometry, including requested elevation and bisection. To solve
from it, set `mesh.file` to the resulting `.dnds.h5`, disable partition-only
mode. Elevation and bisection apply on CGNS import only. The solver applies the usual
scale and rotation once to coordinates and archived vectors. RANS reuses
saved wall distance and computes it when absent. Rebuild the archive if the
set of no-slip zones changes. A matching rank count restores ownership by
default. Set `mesh.repartition=true` for a new computing partition, including
when the domain communicator size changes.

Partitioning uses the per-domain `mesh.partition` settings. The default
`metisUfactor=20` requests a maximum cell count of 1.02 times the mean.
`metisNcuts=3` tries three cuts. Distributed ParMETIS uses successive seeds
starting at `metisSeed=0` and retains the smallest edge cut. The default
`metisType="KWAY"` supports both serial and distributed input graphs.
`"RB"` requires a single input cell-owning rank. `edgeWeightMethod=0` counts
cut graph edges equally; `1` weights them by scaled face diameter.
Library diagnostics and the selected cut are written to stdout during
partitioning and appear in captured job logs. Restoring saved partitions
without repartitioning bypasses both libraries.

## Solution restart shape

For multiple domains, `Simulation::WriteCheckpoint("restart.h5")` creates:

```text
restart.h5                         small HDF simulation manifest
restart.h5.parts/<generation>/
  domain0.h5                       ordinary native Domain checkpoint
  domain1.h5
```

The manifest stores its format version, accepted time/step and JSON mapping of
ordered domain names to relative child paths. Each child stores the complete
resolved root config, domain name, physical/equation/frame metadata, persistent
`cell_ids`, owned means, compatible time history and the mesh-validation
envelope (topology, coordinates and periodic transforms). Extended states retain
all flow/RANS/species fields. Runtime Array I/O preserves native layouts rather
than constructing a full AoS normalization buffer.

Reconstruction is omitted by default. Missing coefficients or an incompatible
reconstruction degree cold-start to zero; saving compatible coefficients and
method history permits exact warm continuation for supported profiles. Derived
property/diagnostic buffers are rebuilt. A single domain covering the whole
control communicator retains the existing single-file Domain format.

The write publishes the new manifest only after every child succeeds. Existing
children stay immutable; old generations are retained, and cleanup is an
explicit user operation. During reading, all domains validate and reserve
destinations before any accepted states are published. Interface packets are
refreshed at the restored physical time. This is coordinated software failure
handling, not recovery from a lost MPI process.

For an overset restart use `ResolveRestartConfiguration` and
`Simulation::RestartGeometryFactory` before constructing the simulation,
then call `ReadCheckpoint` before scheduling. The accepted checkpoint
carries the Cartesian tree, active masks, BG age when enabled, accepted
interval and placement history. Retain the FG source files unless the full
geometry is archived. Supply the same external trajectory revision and
semantics again. A custom material factory needs identity preprocessing.
File-backed transformed FG geometry may be read from the input or the full
archive. Internal nonlinear checkpoints are separate from this path.

For ordinary restarts construct the destination meshes first, then call `ReadCheckpoint`. Persistent
cell IDs allow a different MPI count, partition/order and supported field layout.
Domain names/order, physical model and validated mesh identity must remain
compatible; this is not arbitrary remeshing interpolation. The default solution checkpoint stores mesh fingerprints. Enable
`output.checkpointFullMesh` to include a native Geom archive. Keep the manifest and its `.parts` directory together
when moving a restart. Visualization instead writes one `<prefix>_domainN.vtkhdf`
per domain, in reference coordinates; a renderer applies the recorded rigid pose
when displaying the ground-frame geometry.
