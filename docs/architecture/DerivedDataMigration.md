# Derived data and live redistribution

Geom owns mesh redistribution. CFV and Cauchy prepare their own replacement
owners against the same detached `Geom::PreparedMeshTransition`, then publish
them together at a quiescent solver boundary. Neither layer reimplements mesh
partitioning, face construction, connectivity remapping or ghost assembly.

## Geometry ownership

`CFV::FiniteVolumePlan` owns cell and face metrics, the cell-face prefix,
optional face-normal penalty distances, requested volume quadrature and sampled
wall distance. Gradient, VR, LVR and Cauchy borrow these attributes. A consumer
retains the plan and obtains a read lease or const accessor; it does not keep a
second named array member for the same data.

`CellQuadratureRequest` selects a rule, owned or full-local rows, coordinates
and weights. Requests for the same rule are merged. `WithCellQuadratures` can
extend a publication at a quiescent setup point while retaining unchanged
allocations. Wall samples use the corresponding quadrature layout when their
rule agrees. Values are flat point-major arrays; their prefixes are owned once
by `QuadratureLayout`. Prefix values are local addresses, not persistent IDs.

`CellPolynomialSampling` owns optional cached basis values and derivatives.
Volume RHS and reconstruction positivity retain this same owner. Face basis
data belong to VR. Cauchy retains physical boundary conditions, packet layout,
zone routing and equation state. Boundary layout owns the boundary-face list.
Geometry construction follows the requested operators and their ordinary setup
dependencies, rather than a separate prerequisite-registration framework.

## Setup policy

The managed domain control `execution.redistributionSetup` selects:

| Value | Migrated derived values | Rebuilt work |
| --- | --- | --- |
| `rebuild` (default) | None | All geometry and operators |
| `rebuildOperators` | Eligible cell geometry, volume rules and wall samples | Gradient weights, VR blocks, basis caches and execution setup |
| `migrate` | The above, plus eligible VR numerical blocks and volume basis caches | Partition-dependent indices, routes and execution setup |

Required solution and time-method state moves in **every** mode. Standalone
CFV callers use `DerivedDataPolicy` without a Cauchy config. The current scope
is the same physical mesh and numerical rules under redistribution or local
reordering. Refinement, a changed basis or changed physical geometry requires
its own projection or cold setup.

Faces and their parent connectivity always follow Geom's transition. The
exported `ParentTransfers()` map is not a list of all destination mesh families:
an unchanged ownership family may have no exported entry. `Recreated(kind)`
distinguishes an explicitly destroyed/reconstructed family from that case.
`ParentRows(kind)` supplies the authoritative owned route, including the
identity route for an unchanged family, so a coupled handoff can leave one
domain's ownership unchanged without inventing mappings in CFV/Cauchy.
Geom publishes new entity spaces and rebuilt closure; it never leaves stale
local face indices for CFV to repair.

`ParentRangeTransfer` borrows an authoritative parent route, transfers child
counts once, and reuses it for typed fixed-width payloads. Logical child order
is preserved. Dense point-major records use temporary grouped shape views of
their existing storage. Other layouts pack one payload at a time and preserve
the destination layout. No persistent point-global numbering is needed.

VR incidence blocks move with their cell, identified by persistent face ID and
parent side. Boundary injections additionally identify the quadrature ordinal.
Local neighbor indices are rebuilt. Face basis values are rebuilt so newly
active parent sides are initialized. Face-coupled operator storage, unavailable
resident numeric exports and explicitly recreated faces currently rebuild the
operator blocks, with a recorded reason, rather than assuming equal array sizes
prove correspondence.

Derived ghost geometry is rebuilt locally from the same mesh inputs and rule.
Only authoritative owned rows are transferred. Cauchy requests Geom's
`CellFlux()` plus `allFaceCellsLocal` closure: every interior/periodic face has
both parents in the local owned-plus-ghost cell space; a physical boundary has
one local parent and the exterior sentinel. An outer ghost cell need not have
a complete operator stencil. Existing input halos, first-layer flags, smoothing
exchanges and evolving field halos retain their respective roles.

## Live Cauchy handoff

`Simulation::QueueRedistribution(request, afterIteration, ghostLayers)` is a
collective request on the simulation control communicator. Supply a
`GeometryRedistributionRequest` with one slot per configured domain, including
on ranks outside that domain. Use `Geom::ReorderInput` for unstructured meshes
and `CartesianSfcRedistribution` with explicit cuts or owned weights for a
Cartesian recut. Rank numbers follow the domain communicator. Cartesian
recuts require one ghost layer. An all-unstructured call can still pass a
vector of reorder inputs. Only one request may be pending.

This queue applies to independent linear systems at steady or implicit
iteration boundaries. A `rankLocal` graph retains its placement. TreeOverset
and immersed ownership changes use their own accepted-step protocols.
See [Cartesian placement and motion](MeshConnectivity.md#cartesian-placement-and-motion).

[MixedMeshTransition](../../src/Geom/Transition/MixedMeshTransition.hpp)
starts changed Cartesian leaf transfers before the unstructured transition.
The key buffers, tags and requests remain live through that transition.
Once the new spaces exist, a single admission checks native and compact
parent routes. If the native transition rejects its input, the pending
tree round drains its matched traffic before the caller can retry.

The request is honored after a complete finest nonlinear iteration group has
been published. All participating domains, pMG work, DITR stage corrections,
interface refresh and pressure projection finish first. Streams are drained.
The replacement preserves:

- accepted/current cell states, active BDF/DIRK/DITR state and stage rates;
- paired DITR source derivatives, warm/final VR coefficients, LVR temporal
  history and live rollback copies;
- the nonlinear cursor, CFL, convergence references, held-session state and
  pressure gauge;
- frozen and accepted interface packet values, time and epoch, including their
  distinct refresh/rollback roles.

Interface packets migrate by physical boundary parent and matched point/center
geometry. New numerical workspaces bind the retained frozen packet immediately.
Interface search routes are rebuilt on the next normal refresh without changing
the configured cadence. Old donor allocations are not retained by provenance.

Jacobian sparsity/values, linear providers, preconditioners, coarse pMG state,
temporary gradients, limiter scratch, execution partitions and output routing
are rebuilt. The existing nonlinear session retains its controller state while
its numerical callbacks are rebound. Preparation uses detached owners; a
recoverable preparation failure leaves the live publication available.
Reacquire `Domain` and state references from `Simulation` after a handoff.
Retained immutable mesh/metric publications still describe their old partition.

`Simulation::RedistributionRecords()` reports effective per-domain actions,
owned logical payload bytes and rebuild reasons. These are payload sizes, not
network counters: a local reorder can report migrated bytes without network
traffic. Temporary host staging is allowed during CUDA setup migration; no
such staging is added to normal nonlinear kernels.

For a numerical neutrality check, use pure VR Jacobi and mean-system Jacobi
with `jacobiLocalSweeps=1`. Partition-local ILU, AMG or SOR may legitimately
change a finite-count trajectory when the partition changes. Compare by
persistent entity identity, not rank-local row number.
