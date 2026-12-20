# Cartesian tree mesh and conforming faces

`Geom/Cartesian/CartesianTreeMesh.hpp` prepares a Cartesian mesh from one
`DistributedDyadicTree<d>` publication and a fixed `CartesianRoot<d>`.
The root contains an origin, orthonormal axes and side length. The mesh also
retains an optional `PeriodicAxes<d>` policy identifying opposite root sides.
Tree keys remain
integer geometric identities, independent of physical placement or SFC order.
Tree construction, search and adaptation use CPU data. Explicit placement of
the compact mesh publication supplies CPU/CUDA topology and analytic geometry
queries; it does not move tree preparation or geometric search onto a device.

## Downstream read contract

Retain `mesh.AcquireRead()` through every use of its borrowed `HostView()`.
The scope owns the immutable publication and Runtime read leases. The descriptor
contains views and root parameters, with no per-face ownership/controller.
Mesh copies share the same publication; preparing a different mesh leaves old
read scopes valid. A borrowed descriptor alone does not extend lifetime.

`mesh.Placed(device, context)` returns an immutable placement of its integer
keys, incidence, parent maps, ownership and zones. It introduces no per-cell
metric, coordinate or quadrature arrays. Logical `Publication()` identity and
tree generation survive placement; another independently built mesh has a
different identity. Repeating a placement on the same device shares buffers.
`CartesianCellSpace::Placed` also retains the existing entity numbering and
halo associations. Field placement remains a separate Runtime operation.

Acquire a placed mesh with `AcquireRead(context)`. `View()` returns a borrowed
`CartesianMeshKernelView`, with allocation-free, device-callable arithmetic;
`DeviceView()` additionally requires a device acquisition. The historical
`HostView()` retains checked CPU argument handling and rejects device pointers.
Read acquisition checks residency and extents, but never uploads buffers or
creates mirrors. Runtime Arrays own values and any required device CSR metadata.
Call `Complete(completion)` after the last kernel submission, then `Wait()`;
the completion must cover every stream using the descriptor. Completion seals
the read against further view acquisition. Destruction waits for the attached
completion, or records and waits for the acquisition stream when none was
attached. CPU worker tasks must retain their read until their work returns.
Archive and visualization APIs continue to require a host mesh publication.

`MeshFacade::AcquireRead` always requests face data, even for a primary-only
request. Direct `MeshFacadeView` construction requires a face-enabled host
read with complete owned incidence. Generic access checks cell, face and slot
ranges before indexing. Cell geometry accepts local rows, while cell-to-face
queries require owned cells. `VisitTyped` exposes the original borrowed view
for specialized operators.
For either mesh kind, `MeshFacade::AcquireRead(requirements, context)` uses an
already prepared placement. `VisitKernelTyped` selects the concrete borrowed
kernel view once on the host, allowing specialized CPU/CUDA submission beneath
the common facade. It does not dispatch through a variant inside a cell loop.
The facade read forwards the same `Complete`/`Wait` lifetime contract.

The view separates an unsplit **box side**, numbered `2*axis + upper`, from a
**conforming integration face**. A coarse box side has two subfaces in 2D or
four in 3D when its opposite leaves are finer. With face 2:1, a cell has at most
8/24 integration faces; point/edge-only contacts are excluded. The cell-face
slot is never an Elements local-face number.

Owned cells have complete CSR `CellFaces` grouped by box side, with byte-sized
`2*d+1` side offsets. Required ghost neighbors carry keys and owner rows for
derived cell metrics. Ghost cell-face rows are not implicitly promised; reconstruction that
needs wider closure must request it separately. Face parents are two-slot
tables. A physical root face has the owned cell in slot zero and `UnInitIndex`
in slot one. Ordinary interior slot zero is the negative-axis-side parent and
slot one the positive-axis-side parent. Periodic seam ordering is defined below.
Orientation is explicit in the parent maps. Preserve raw cell-face slots:
a self-periodic face occurs twice in one cell's incidence row.

Ghost cells follow ascending `(owner rank, owner local row)` order; owned rows
retain the tree's SFC order. `CartesianCellSpace::Build(mesh)` creates an
ordinary native `EntitySpace` with exactly this owned/ghost order and the
retained coupling context. It uses O(P) offsets and requested ghost IDs. Its
`BuildField<T>` produces a host `EntityField`, including an explicit physical
stride when requested; the existing field halo route supplies ghost values
without another storage or MPI abstraction. The descriptor validates against
the exact Cartesian publication, including its root geometry.

`CellActivity(space.Cells(), flags)` copies one binary flag per owned cell
into an immutable publication. A set bit denotes an active cell. Copies of
that handle retain the same flags, numbering and identity. Construct a new
handle to change the mask. Pass the handles used at construction to
`CartesianClosure::ValidateFor` and `CartesianTransition::ValidateFor`.
An omitted mask means all active. A retained closure or overlap map stays
valid for its original handles after a mask-only update.

`OwnedRouteCellId` uses a leaf's SFC interval begin, unique within that tree
publication. It is stable for an unchanged leaf across redistribution, but a
parent and its first descendant can share that number. Retain the full
`(level, anchor)` key and explicit transition provenance for adaptation history;
the route identifier alone is not an AMR identity or prolongation map.

Face identity is its axis/level/integer-anchor `FaceKey`. Its authoritative
owner is the owner of the incident leaf with the first SFC code. Owned faces
precede requested ghost faces. Shared parents construct the same geometric key
and small reference-map code. Subface zero means a full side; codes 1..2/4
identify half-scale tangential patches in geometric axis-bit order.

The raw queries include `CellFaces`, `FacesOnBoxSide`, `FaceCells`, `OtherCell`,
`FaceInCell`, `CellKey`, `IntegrationFaceKey`, `CellCenter`, `CellVolume`,
`FaceGeometry` and `BoxSideGeometry`. These perform local bounded work, with
no tree traversal, dynamic allocation or MPI. `Incidence()` projects the same
buffers into the existing `Geom::CellFaceIncidenceView`, with configured root
BC zones, internal-face zones and optional periodic incidence bits. Those bits
occupy one byte per owned incidence only when a periodic policy is enabled;
they distinguish the two parents of a self-periodic face. It does not fabricate
an Unstructured mesh publication. Metric/reference adapters and active selection
for an overset solver remain separate integration responsibilities.

`Build` requests actual face neighbors and validates complete 2:1 side
partitions and reciprocal parents before constructing Arrays. It rejects
unbalanced inputs, inconsistent roots or boundary-zone settings collectively.
Mesh construction and both sizing paths use the same numeric agreement
for the root. The published mesh normalizes signed zeros to positive zero
so its archived frame is identical on all ranks.
Temporary cell/face maps and final compaction scale with locally owned/requested
entities. Local maps currently use sorted associative containers; their
O(N_local log N_local) preparation cost is distinct from constant-time FV loops.

Pass a `DyadicTree::LeafFaceContacts<dim>*` after the periodic argument of
`InitializeTree` or `PrepareSizeUpdate`, then pass that result after the
periodic argument of `Build` to reuse the final balance contacts. The object
pins a tree publication, including its SFC cuts. All balance modes construct
the same face relation. If any rank lacks matching publication identity or
periodic axes, all ranks discover contacts again. Release the scratch after
assembly. The published mesh owns its compact topology independently.

Set `DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP=1` on all ranks for a
`CartesianSetupMax` JSON line. Each value is a separate rank maximum.
Times cover sizing, refinement repartition, balance outside contact discovery,
contacts across all rounds, assembly, cell space and mask preparation.
The counters include locally issued and remotely routed probes, serviced
queries, peak buffered remote rows, sent record bytes and world-box counts.
The byte counts exclude transport overhead. Successful reuse gives zero
`assembly_probes`. Bare-wall preparation has its own setup stage.

## Periodic root sides and material frames

`Build(tree, root, queries, zones, periodic)` retains the supplied policy;
existing four-argument calls remain nonperiodic. Set `periodic.enabled[axis]`
to pair both ends of that root axis. This is a translation by a complete root
side, including for rotated/reflected roots; it never rotates vector fields.
Root BC labels apply only to unpaired sides. Body and size providers are not
implicitly wrapped or replicated.

The Cauchy geometry factory reads `mesh.cartesian.periodicAxes`, a three-Boolean
array whose last entry must be false in 2D. It passes the same policy to initial
size adaptation and mesh publication. Configured zone IDs on paired sides are
unused and normalize to zero in the resulting mesh; unpaired side IDs retain
their physical-boundary meaning. This geometry-factory contract does not by
itself admit a full Cartesian Domain simulation or cyclic rotational pairs.

Each periodic integration patch has one canonical `FaceKey` on the lower root
plane and a normal along the positive root axis. Parent zero is the upper-side
material cell, and parent one the lower-side material cell. Its owner follows
the existing SFC rule. Ghost rows contain unique material cells, not copies for
each periodic image. Even a one-cell periodic root has one face per paired
axis and two distinct incidences of that face.

| Query | Coordinate or incidence contract |
|---|---|
| `FacePoint`, `IntegrationFaceKey`, `FaceGeometry` | Canonical face frame; periodic seams lie on the lower plane |
| `FaceParentSlot(cell, rawSlot)` | Selects parent zero/one, including self incidences |
| `FaceInParent(face, parent)`, `FaceReferenceInParent` | Whole/half patch in that parent's reference cell |
| `FacePointInParent`, `IntegrationFaceKeyInParent` | Actual physical/material face frame; the latter preserves exact integer coordinates |
| `NeighborImage`, `NeighborLatticeShift` | Signed root periods or finest-lattice shift taking the other parent into the receiver frame |
| `NeighborTranslation`, `MapNeighborPoint` | Corresponding world-space translation and mapped point |
| `NeighborCenterDisplacement(cell, rawSlot)` | Relative center vector after exact signed-lattice image correction |

The neighbor image is +axis for parent zero and -axis for parent one.
`FaceInCell`, `FaceReferenceInCell` and `OutwardNormal` have raw-slot overloads;
the cell/face-only variants reject ambiguous self incidences. `OtherCell` and
`NormalDistance` are side-independent and remain usable for a self face.
`BoxSideGeometry` still describes each actual box side, not a paired integration
patch. The common CPU facade's `FaceMap` is canonical, while `IncidenceMap`
returns the incident material-frame point and outward normal.

`CartesianClosure` inherits the mesh policy and preserves distinct image paths;
it does not add the first-layer periodic faces twice. An explicit nonzero
policy differing from a periodic base is rejected. `CartesianBoundary` exposes
each canonical owned seam once. Its explicit periodic overlay on a nonperiodic
base remains a compatibility/query facility and does not alter that base's
numerical topology.

`mesh.Rebuilt(replacementTree)` retains root, zones and periodic policy across
adaptation/repartition, checks compatible context/lattice/SFC, and creates a new
geometry publication. Fields and masks still need their explicit transitions.
An ordinary `CartesianTransition` requires equal periodic policies. Extracting
a raw tree does not retain Cartesian policy: pass `mesh.Periodic()` to the
periodic argument of the tree-only size-update APIs. `InitializeTree`
places this argument after the existing optional final-evaluation pointer.

Periodic coarsening checks candidate parents against seam neighbors as well as
ordinary neighbors. Final balancing unions both refinement conditions in each
round, honors the configured face/face-edge/full mode and round budget, and
runs before final size-support preparation. The directed contact pass covers
wrapped and interior probes in the same scan. Coarsening retains the separate
virtual-parent queries.

## Size providers and updates

`SizeField.hpp` defines a local callback returning `SizeEnvelope{lower, upper,
version}` over an entire world query box. Providers must prepare distributed
support before evaluation; callbacks cannot perform MPI. A point sample is
not a certified box bound. Constant, box-region and minimum-composition
providers are available. `DistributedSizeField.hpp` supplies a separate
collective route for partitioned native mesh and box contributions.

`Sizing::ConstantEnvelope` recognizes constants constructed by the factory
and minima made exclusively of these constants. Unprepared constant sizing
records `localConstantEvaluations` and skips per-key world geometry in full
scans. Opaque and prepared callbacks receive the conservative world box.
Dirty scans keep selected enclosures for evaluation. `localProviderCalls`
counts actual callback calls. Level-wise initialization preserves the
first-crossing partition and the publication generation at each refinement.
An empty solid set still publishes the all-fluid mask and its volume checks
while skipping per-cell world enclosures. Both fast paths check the entire
root enclosure once to reject unrepresentable transformed extents. The
per-cell box counters exclude this admission check.

Distributed cap evaluation uses the complete tree-box route, then applies the
closed world-box predicate at the contribution owner. A deterministic map
caches bounds and the minimum cap for each requested `(rank, local leaf)`.
Only one two-word leaf/cap record per target and source is sent; the receiver
takes the minimum again. Associativity and commutativity of minimum preserve
the lower envelope, including closed contacts. Valid caps no smaller than the
background cap cannot affect the result and do not issue queries.
For I routed incidences and K distinct requested leaves, the local reduction
cost is O(I log(K+1)), with O(K) cached bounds and O(K) scalar records. Tree
query costs and rounds remain separate. `routedCandidates`/`boxTests` count
pre-reduction work, `issuedMinima`/`receivedCandidates` count reduced records;
exchange byte counters exclude the separately recorded tree queries.

`PrepareSizeUpdate` refines until each affected leaf side is no greater than
the lower endpoint, while enforcing a prescribed positive minimum side and
maximum level. Incompatible requested sizes are rejected. Coarsening requires
all immediate sibling votes, provider permission over the complete parent,
any caller-supplied BC/stencil eligibility, and no adjacent leaf more than one
level finer than the candidate parent in `SizeUpdateSettings::balanceMode`.
The mode defaults to `Face`; `FaceEdge` and `Full` also apply during initial
construction, coarsening admission, and final repair. In 2D the latter two
select the same face/vertex relation. This check avoids repeatedly
coarsening and recreating balance-required leaves on an unchanged field.

The [independent analytical sizing facility](AnalyticSizing.md) provides box,
disk/sphere and capped-cylinder regions with whole-box envelopes and minimum
composition. The historical Cartesian provider names remain compatibility
wrappers; the adaptation protocol is unchanged. Analytical geometry can be
reused separately by solid classification, without making every size region
a solid. The [static solid-mask service](CartesianSolid.md) prepares independent
body/zone activity and physical staircase walls without a foreground domain.

Both providers require `maximumLevel` within the tree height and
`root.side * 2^(-maximumLevel) >= minimumSide > 0`. The analytic path
accepts a finer starting tree when coarsening brings every leaf within
the new limit. If any leaf remains too fine after balance, the update
fails collectively. This includes cases where coarsening is disabled,
vetoed or skipped by dirty-region selection.

Full mode evaluates every local leaf. With `fullScan=false` and retained
placement, each owner supplies dirty regions covering every affected leaf
and candidate parent query on that rank. Include the old and new supports
of a moving primitive. With `redistributeRefinement=true`, the analytic
path always evaluates the full local field. Children can move to ranks that
received no dirty boxes, so the provider must serve every new owner. This
implementation still scans local leaves and runs complete balance queries;
the counters charge those scans explicitly. Refinement/coarsening returns a
new tree, followed by the configured 2:1 repair. It does not transfer solver fields or
publish a partially prepared Cartesian/overset state.

Runtime tests exercise both dimensions and both SFC codecs at np1/2/4/8.
Checks include box-side area/first moments, opposing normals, closed-cell
constant/linear flux identities, root boundary area, whole-root volume,
subface counts, ghost metrics, source lifetime and the canonical incidence
projection. Size-update tests compare a moving refinement region with a full
rebuild through finest-cell point locations, and check unchanged-field
stability, empty dirty supports and incompatible size/version rejection.

`InitializeTree` starts from one root and enables unit-weight redistribution
after every refinement and balance round. It does not build the whole final
tree on rank zero first. Each expansion has at most `2^d` times the preceding
balanced local leaf count; counters report peak owned-leaf count and migration
payload separately from other scratch/storage. Initialization currently needs
the callback to cover every visited region on each new owner, as the analytic
providers do. Distributed contributions use the collective preparation below
instead of treating a partition-local FG cache as globally available.
Ordinary `PrepareSizeUpdate`
retains its placement unless `redistributeRefinement` is explicitly enabled;
TreeOverset's later weighted load/locality policy remains a separate decision.

## Distributed native size contributions

`NativeSizeContributions` reads owned P1 unstructured cells and a one-column
positive size-cap `EntityField` with the exact cell-space association. Complete
nodal boxes, optionally padded, become owned `SizeContribution` records. All
P1 registry shapes have valid convex nodal bounds; this use does not require
their volume-clipping adapters. P2 is refused. Two-dimensional support must
lie in the XY plane. Domain nonmembers omit native capture and submit an empty
contribution list on the coupling communicator.

`EvaluateDistributedSize` routes every complete contribution box to affected
BG owners through the tree. The source prunes candidates against certified
world boxes and sends one target leaf and minimum cap per source and target.
The owner takes the minimum over sources. Analytic sizing, dirty-region tests
and prospective parent checks use the same `RootQueryGeometry` affine
enclosures as distributed sizing. Rank placement may change between evaluations;
no global size-field object or global FG list is needed. Outside-root support
is clipped from the routing region, and duplicate contributions simply take
the same minimum again.

`PrepareDistributedSizeUpdate` requires all source leaves to satisfy the
depth limit on entry and checks it again after balance. It repeats the size
collective after leaf transitions. It supports refinement, complete-sibling coarsening, parent-contact
balance admission and optional per-round redistribution. Every sibling must
allow the proposed parent side according to its whole-child cap; the union of
child domains covers the parent. Supplied local BC/stencil eligibility may
veto coarsening and must not perform MPI. Background and contribution caps,
maximum level and the prescribed side floor must be compatible. Coarsening
and refinement prepare detached geometry; final solver-field remap is separate.

`AdaptationRequests::Bind` collectively verifies the source tree publication,
root, epoch, version, owned row count, votes and level limits. Use the
source epoch supplied when constructing the request, or omit it for a
standalone request. The binding retains the original tree and lower level
targets, including vetoes. Its `Apply` checks current cap extents and lattice
compatibility before routing targets through each intermediate partition.
`PrepareDistributedSizeUpdate` creates the binding once per operation.
All ranks participate, including owners with zero rows.

The current collective path requires `fullScan=true`: it refreshes local size
support and scans local leaves each round. This is incremental **tree
adaptation**, not a claim of changed-region-only communication or work. It
reports contribution evaluations, received candidates, box tests, tree visits,
exchange bytes, scanned leaves, transitions and migration separately. For
rotated roots, containing world boxes can over-refine; no least-refined-tree
claim is made. Service/memory bounds require the same local size/incidence
regularity assumptions as other FG/BG queries.

To initialize from native sources, pass a distributed root to
`PrepareDistributedSizeUpdate` with coarsening disabled and
`redistributeRefinement=true`. Each new owner receives fresh support before
the next decision, avoiding root-rank construction of the full final tree.

These are mesh geometry and setup facilities. They do not implement an
embedded wall BC, active/hole selection, FG field interpolation or an ALE
Cauchy update by themselves.

## Tree storage and visualization

Include `CartesianTreeMesh.hpp` and link the Geom library. The library
provides the 2D and 3D archive and visualization implementations.

The distributed runtime array stores owned **leaves** in increasing order of
their first finest-lattice Morton or Hilbert code, using the curve selected for
the tree. Rank intervals concatenate in communicator order. Internal nodes are
implicit. The native HDF archive writes these same key rows and hole flags through
Runtime Array I/O. Its metadata identifies the curve, and the arrays retain the
writer's row counts. Reading the original partition restores those intervals;
an even-split read of the collective archive takes contiguous ranges of the same
sequence on the reader communicator.

Archive heights extend through 31 in 2D and 21 in 3D, even for a shallow tree.
`WriteVTKHDF` exports explicit Quad4 or Hex8 cells. A reflected root reverses
the first logical corner direction to keep a positive signed Jacobian while
preserving cell order and scalar associations. To retain the hierarchy
in visualization, call `WriteHyperTreeGridVTKHDF` with the same filename stem,
series, time, owned cell arrays, hole flags and visibility arguments. It writes
one VTKHDF 2.4 HyperTreeGrid per snapshot, with a single axis-aligned root.
Permutations and reversals of world axes are supported. A root at a general angle
requires the explicit-cell writer. Each HTG snapshot embeds its hierarchy.

VTK indexes nodes breadth first. Each refined parent contributes its four or
eight children in x-fast geometric order. One packed descriptor bit gives
the refinement decision for each node before the deepest level. Optional
packed mask bits hide hole leaves. The root coordinates and level counts suffice
to reconstruct the geometry. Every node has a cell-data tuple. Leaves carry
`Hole`, the original `OwnerRank` and the supplied fields. Ancestors have
`Hole=0`, `OwnerRank=-1` and NaN for user field components. With
`includeHoles=true` all leaves remain visible and the `Hole` field is retained.
VTK depth can be obtained from its tree cursor. A separate per-node level
dataset is unnecessary.

Export creates each implicit ancestor once on the rank owning the leaf at its
native lower corner. Integer keys order the occupied nodes by depth and child
path. A reduction computes level counts. Distributed order-statistic searches
use one count per output cut per round to assign balanced, byte-aligned file
ranges (at most 64 rounds for 64-bit keys). A sparse exchange moves records
and fields to their output ranges. Each rank writes contiguous HDF5 hyperslabs.
The writer visits occupied nodes and keeps the compute partition intact. With
one VTK piece the reader sees one logical root, while the `OwnerRank` field
preserves the compute partition for display.

[VTKHDF HyperTreeGrid specification](https://docs.vtk.org/en/v9.6.1/vtk_file_formats/vtkhdf_file_format/vtkhdf_specifications.html#hypertreegrid)
