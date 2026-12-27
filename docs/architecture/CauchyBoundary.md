# Cauchy boundary conventions and Euler correspondence

Boundary physics is resolved by `Cauchy/Boundary/BoundarySystem`; FV preparation,
RHS and implicit operators consume the same resolved condition. EOS evaluation
stays outside Riemann solvers. Boundary quadrature arrays contain explicit
targets, not callbacks, and interface packets remain externally provided values.

## Three different states

Do not interchange the exterior, the conservative gradient trace and a physical
wall value:

| Consumer | Input/convention |
|---|---|
| VR boundary equation | Configured `physicalTrace` or `physicalMirrored` target at each face quadrature point |
| Convective numerical flux | Interior and Euler exterior states |
| Direct conservative gradients | Independent physical face trace at the mapped face center; never mirrored |
| Polynomial viscous flux | Average gradient plus a normal jump correction. At a boundary the jump runs from the viscous interior state to the physical face over the one-sided normal distance |
| `noRsOnWall=true` | Replace both convective states by the physical no-slip wall state after forming the viscous jump gradient; use that wall state for flux thermodynamics |
| Mean auxiliary spectral preparation | Duplicate the owned mean at a physical boundary, as Euler `EvaluateDt` does; interface input is a separate extension |
| Exact `ExteriorJacobian` | Derivative of the physical exterior map with branch frozen |
| Approximate Roe/LU-SGS BC derivative | Euler `linMode=1`: homogeneous wall reflection before thermal/scalar adjustments, zero for open/prescribed boundaries |

`FaceValue` describes a physical wall value. It is useful for diagnostics and
the `noRsOnWall` option, and it is the common VR/direct-gradient reconstruction
trace. In particular, removing wall-normal momentum while retaining pressure
changes kinetic/total energy; the trace is intentionally distinct from the
reflected exterior pair used for convection. This distinction
matters on the coarse pMG levels.

Both ACM and compressible VR use `numerics.cfv.boundaryDerivativeWeights=[1,0,0,0]`
by default. Each physical boundary face contributes a value equation, including
walls, symmetry, open boundaries and explicitly supplied interface traces.
An input may set different weights globally or per zone with
`boundaryZoneWeights`. A nonzero higher-order entry penalizes all Cartesian
derivatives of that order against zero, including tangential derivatives.
Interior and mesh-periodic faces use their ordinary two-sided jump equations.

## Wall states

For interior `rho,u,p`, prescribed wall velocity `uw`, and outward unit normal n:

- Slip exterior: `uR = u - 2*((u-uw).n)*n`; retain rho, pressure, composition and
  internal energy. No viscous flux is evaluated on a slip boundary.
- Adiabatic no-slip exterior: `uR = 2*uw-u`; retain rho, pressure and composition.
  Heat conduction through the wall is disabled; species diffusion is impermeable.
- Isothermal no-slip exterior: prescribe `TR=Tw`, `uR=2*uw-u`, `pR=p` and unchanged
  mass fractions. The EOS determines rhoR and total energy. For a perfect/ideal
  mixture gas, `rhoR=p/(R(Y)*Tw)`. The viscous penalty uses the EOS wall trace
  `u=uw`, `T=Tw`, `p=p_inside`, evaluated from the viscous interior state.

At a stationary no-slip wall the penalty targets zero velocity for both
compressible flow and ACM. ACM uses the prescribed velocity at a moving wall
or velocity inlet, the prescribed pressure at a pressure outlet, and its incoming
characteristic state at farfield. For a supplied interface row the penalty target
is the componentwise mean of the interior viscous trace and the received row.
The one-sided normal distance is half the clamped virtual center-to-center
distance. The midpoint and half-distance recover the full two-sided jump per
unit length at an interface.

There is no extrapolated negative ghost temperature and no unit fallback.
For an isothermal wall, the arithmetic mean of the two conservative states
need not itself have temperature Tw; this is Euler's default flux linearization.
The `noRsOnWall` option instead uses the physical wall state for thermodynamics.
`noGRPOnWall` suppresses the polynomial jump penalty while retaining the gradient.
Neither option changes the prescribed wall temperature or silently changes dt.

With `isothermalWallInviscidMirror=true`, the convective left state is
formed from the isothermal exterior by reflecting its velocity about the
wall velocity at fixed density and internal energy. The same pairing is
used for the mean states that drive rotation and wave-speed estimates.
The viscous flux and reconstruction retain their own wall states.
`noRsOnWall` takes precedence if both options are enabled.

RANS follows the active Euler policy: SA's `USE_FIX_ZERO_SA_NUT_AT_WALL` zero
target is honored in reconstruction and RHS. Two-equation wall values use
the cell mean and nodal-distance-derived mean distance. Molecular viscosity is
evaluated at the wall temperature for isothermal walls and the cell mean for
adiabatic walls. Isothermal primitive/conservative conversion rescales SA/k
with density; the prescribed omega/epsilon expression reflects the original
interior conservative second scalar, matching the legacy ordering.

Approved exception: Euler's source-gradient GG loop reuses a mutable state copy
across faces; its zero-SA wall fix can therefore change later face increments.
Cauchy retains immutable cell means and applies the zero-SA target independently
per face. It does not reproduce that cross-face mutation. This preserves the
explicit operator contract and avoids face-order-dependent source gradients.

Rigid-frame boundary inputs use the documented Cauchy `wallVelocityFrame`
choice and absolute flow velocity represented in mesh axes. These explicit
kinematics retain the moving-frame extension; they do not copy Euler's known
limitations for arbitrary moving/deforming walls. Mesh geometry remains in its
mesh-bound reference frame.

## Wall-column closure

Set `numerics.wallModel.search.enabled` to build wall-normal sampling columns
in memory after mesh partitioning and before the first RHS evaluation. CPU
setup computes the column tables once for the prepared mesh. CUDA placement
uploads them and retains the admitted donor route. The closure supports
stationary body-fitted 3-D perfect-gas
Navier–Stokes on linear unstructured cells, with conservative viscous
reconstruction, the isothermal inviscid mirror, and overlap and polynomial
FAS disabled. The mixed closure with variational reconstruction uses the
physical P1 target gradient published by LVR. Fitted Fu columns use cell means.
Stationary Cartesian IBM also supports [fixed wall-normal stations](CartesianImmersedWall.md#fixed-wall-normal-stations)
with bounded interpolation or finalized variational polynomials.

For example, the following section selects two wall zones and gives zone 23
a shorter reach. Lengths and region coordinates in `search` are fractions
of `referenceLength` in solver coordinates.

```json
"wallModel": {
  "referenceLength": 10,
  "eta": 0,
  "lambda": 0,
  "search": {
    "enabled": true,
    "zones": [23, 24],
    "minHeight": 0.0003,
    "maxHeight": 0.0075,
    "maxCenterOffset": 0.007,
    "skipLayers": 0,
    "stations": 5,
    "regions": [{"zone": 23, "minHeight": 0.0003, "maxHeight": 0.002}]
  }
}
```

The wall owner launches one ray per selected face along its inward mean
normal from its vertex center. The search intersects triangles and
four-triangle center fans on quadrilaterals, walks adjacent cells and
exchanges unfinished rays in batches at partition boundaries. A physical
or periodic boundary ends the column. A missing geometric exit produces
an error with the originating ray and cell. A cell contributes a station
when its center projects into its traversed interval and satisfies the
height and transverse offset limits. An empty region list uses the global
height interval. Otherwise the first matching region takes precedence.
Zero stations requests dense sampling. Sparse sampling keeps up to three
near stations, then favors adjacent pairs in uncovered log-height intervals.
The setup summary counts empty columns, boundary stops and partition crossings.

The spatial controller binds the ordered donor intervals with the cell
halos in one Runtime batch. Each domain keeps its own route and row order.
A one-rank mesh needs only the local tables. Each RHS evaluation samples
current donor values using that retained schedule. Native setup does
not read or write ray files. Existing cases can explicitly select a
partition-specific `DNDSWMP1` directory with `wallModel.archive`. The two
input modes are mutually exclusive. Omitting both leaves the wall model off.

The equilibrium column uses semi-local mixing-length damping and total
energy including viscous work. Each Picard iteration integrates 48 intervals
with lagged transport coefficients and solves for shear and heat flux from the
outer matching conditions. The equilibrium and forced columns first try a full
Picard update, then restart from the original estimate with relaxation 0.65 if
that attempt fails. Both use a relative convergence tolerance of $10^{-8}$.
The mixed route compares neighboring
equilibrium estimates, plus signed short forced columns and a first-cell
molecular column. The optional `eta` overrides instantaneous forcing
weight. The optional `lambda` supplies the molecular/intermittency weight,
which otherwise stays at zero. The current implementation has no
time-history estimate of intermittency. `referenceLength` scales the
height taper and `heatFluxFloor` sets its forcing-indicator reference
scale. Setting both weights explicitly to zero selects the Fu equations
at the lowest eligible station in the preferred $y^*$ band, or the
closest physical out-of-band station. The equilibrium-only dispatch
reads no gradient or forced-column payload. An interval sends seven
scalars on that route and 38 scalars on the mixed route.

The wall column replaces tangential momentum and energy flux once per face
after RHS quadrature. CUDA applies the change before the conservative cell
gather. CPU evaluates columns in parallel and adds the same integrated change
to the face flux and its parent residual in wall-face order. For a
multi-point face the tangential projection and first-cell fallback use
the mean normal and reference center. The momentum increment is distributed
across the wall-force samples in quadrature-weight proportions. The
positivity low-order flux receives the same wall-model increment, while
mass and normal momentum retain their face-operator contributions. The
implicit Jacobian uses the underlying physical boundary approximation.
A missing admissible station uses the first-cell molecular column. A face
without a usable molecular column retains its existing resolved flux.

## Far field and open boundaries

Let `s=(u-vgrid).n`, with interior sound speed a. Euler's strict branch boundaries
are preserved, including the sonic equalities:

| Branch | Exterior |
|---|---|
| `s > a` | Entire interior state |
| `0 < s <= a` | Interior rho/velocity/composition, prescribed pressure |
| `-a < s <= 0` | Prescribed rho/velocity/composition, interior pressure |
| `s <= -a` | Entire prescribed state |

Species and RANS follow the same incoming/outgoing selection. Energy is rebuilt
through the equation EOS; no perfect-gas equivalent gamma enters the Riemann API.
Compressible farfield, extrapolation and analytic physical boundaries have zero
viscous flux, matching Euler's active wall/open-boundary dispatch. Extrapolation returns the
interior exterior state; its approximate implicit BC derivative is nevertheless
zero under Euler's `linMode=1` convention.

## Scope and validation

The shared conventions apply to the connected flow5 and logical RANS/species
profiles. `viscousGradient="polynomial"` is the Euler conservative-gradient
baseline; `"primitive"` retains the existing alternative interior discretization
while sharing wall states and boundary flux suppression. This is not a promise
that the two gradient algorithms produce identical solutions.

Unconnected Euler BC families (anchor/profile pressure outlets, total-condition
inlets and additional built-in special profiles) remain explicit unsupported
configurations, not aliases of a loosely similar boundary. Inter-domain traces
are Cauchy extensions and stay prescribed point values rather than reflected
ghosts. No BC routine performs MPI or silently refreshes a halo.

## Explicit interface packet

`FiniteVolume::BuildBoundaryInputs()` allocates two small boundary tables in
receiver mesh axes. Center-only midpoint consumers omit the quadrature payload.
For high-order consumers the quadrature table follows `BoundaryPoints()` and contains
complete canonical equation rows at RHS/VR quadrature points. The face-center
table follows `BoundaryFaces()` and contains independently sampled complete
rows at maintained face centers; these descriptors have `quadrature=-1`.
Gradients and approximate Roe/BC Jacobians read the face-center table without selecting a
quadrature row or averaging quadrature states. Physical BCs compute their
states directly and need no incoming rows.

The coupling controller owns both sampling and transfer. It batches face-center
and quadrature queries into the same distributed match/sample operation, then
routes each result to its explicit packet table and rotates momentum into
receiver axes. Physical field grouping is private to the donor; qualified
schema/component identities produce an explicit donor-to-receiver mapping,
including species names and every declared vector triple. It does not change
the mesh reference geometry. A domain does not communicate either table
independently.

Call `BeginBoundaryUpdate`, fill both interface sets, then publish once with
their shared physical time and donor epoch. Missing required rows fail at
publication. Mutating either table invalidates the publication, including its
aliases on compatible pMG levels. Layout/geometry matching and both allocation
versions are checked before reuse. Each controller publication additionally
retains the exact poses, matching-route generation and distributed route owner,
so a packet cannot outlive the resources that define its sampled rows. The
caller must release write views before publishing or launching readers; the
packet does not perform hidden refreshes.

For queued interface refreshes, `RefreshOperation::PendingInputs(domain)`
exposes stable receiver allocations before completion. Each begun update owns
a new publication slot. Pending copies share that slot; publication installs
immutable time/epoch/version metadata once. Copies of an older completed round
never follow the next update, even when the same allocations are reused.
`Time()`, `Epoch()` and publication validation reject an unfinished slot.

Receiver component mapping and momentum rotation are declared queued Array
operations, included in `CompletionEvent()`. A consumer may reserve reads at
submission, then import that event and run the publication callback before
using the packet. Publication performs validation and metadata installation,
not a late immediate write into arrays already reserved by consumers. The
interface uses the receiver's `execution.checkAccess` policy for its payload
operations, with shared checked/unchecked lane pairs; mixed domain settings
do not require a host wait to switch an allocation's access policy.
Current interface transport/mapping remains CPU-side. This contract does not
claim that device interface sampling/publication is already implemented.

Focused tests cover prescribed isothermal pressure/temperature/velocity, exact
physical versus approximate implicit derivatives, sonic farfield branches,
flow5/logical residual agreement, mixture wall conduction/species isolation,
RANS wall targets and distributed pMG. Physical endpoint/timing claims require
their separate source/config/binary receipts in the plan repository.
