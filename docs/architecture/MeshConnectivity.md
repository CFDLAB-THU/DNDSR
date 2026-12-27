# Native mesh connectivity and ghost closure {#mesh_connectivity}

`UnstructuredMesh` owns a published `UnstructuredMeshState`
(`NativeMeshState` remains a source alias). Mesh values, topology and
row metadata live in Runtime Arrays; the facade has no legacy construction
workspace. Readonly compatibility spellings such as `cell2node` resolve native
rows. They are not mutable adjacency arrays.

## Rank-local core and dependent work sets

`Geom/Access/EntityWorkPartition.hpp` classifies owned output entities through
explicit adjacency paths. `CellNodeCell(mesh)` uses the canonical node-star
`Cell2Cell` adjacency, matching the conservative cell halo policy. Generic
`Build(mesh, outputKind, paths)` can describe nodal inputs or multiple dependency
paths. A terminal ghost input makes the output dependent; unavailable mappings
or missing intermediate rows throw without fetching data. Physical boundary
sentinels contribute no input. The producer must publish complete rows: a short
but otherwise valid row cannot reveal an accidentally omitted incidence.

The overload `Build(outputs, dependencies, retainedState, validateRetained)`
accepts an `EntitySpace` and explicit `DependencyRows`, independent of the mesh
implementation. Each input family shares the output mesh identity and supplies
one vector of local input indices per owned output. Different sibling entity
kinds are permitted. Duplicates do not affect classification; negative sentinels,
out-of-range inputs, different mesh identities and missing rows are rejected.
The producer supplies the complete dependencies of the actual operator: a
Cartesian face-neighbor list certifies that face stencil only, not a node-star
or wider VR stencil. Empty ranks and empty dependency lists are valid.

Explicit rows are consumed during rank-local CPU setup and are not retained.
The result stores `O(owned outputs + input families)` classification/descriptor
data and retains the supplied immutable producer state, whose storage is charged
separately. Construction scans each supplied incidence once and communicates
nothing. The mandatory validation callback checks the producer's publication
or generations locally; it must not communicate. The caller coordinates setup
failure across ranks and holds the usual read leases during execution. Use
`ValidateFor(expectedOutputs)` to reject a different canonical order even when
row counts match. Keeping an older immutable publication alive is valid; it
does not make that partition applicable to a replacement publication.

The adjacency-path lists retain entity order and topology/distribution/layout/interface
stamps; explicit dependencies additionally retain the producer's validator.
They do not block mutation. Call `Validate()` and retain the normal mesh
and field read scopes through computation; topology classification cannot prove
the caller's actual kernel I/O, freshness of BC values or safety of writes to
owned rows that are active direct MPI sends. Pure geometry changes preserve the
adjacency-path work sets; an explicit producer may declare geometry-dependent
stencils through its validator. No per-element generation checks are needed in
the numerical loop.

The ordinary `Cell2Cell(Node)` facade shares the node-star composition’s
owned and ghost rows. Transitions retain the composition’s ordering by current
global target ID. An explicit neighbor-slot permutation through `MeshEdit`
can give the facade a separately ordered payload.

## Explicit local ordering

`LocalCellOrderingSettings` selects subregions, optional conservative node-star
core splitting and optional send-region aggregation. The settings overload of
`ReorderLocalCells` uses subregion -> core/noncore -> destination-set groups ->
RCM, retaining subregion boundaries. Its default has no split or sender grouping.
The historical integer overload keeps its previous setup ordering for consumer
compatibility. Python exposes the new choice as `reorder_local_cells` with
`core_split` and `aggregate_send_regions` keyword arguments.

Cauchy's owned-mesh setup resolves `execution.coreFirstCellOrdering` from
`execution.overlap` unless explicitly set. When enabled, all workers' core
cells precede all workers' halo-dependent cells in rank-local numbering.
Both groups retain the relative order established within each worker. The
core uses the complete cell–node–cell star, including vertex-only neighbors
across ranks. An application that supplies an already prepared mesh keeps its
published order.

Use `mesh.LocalPartRanges(worker)` for ordered forward or reverse traversal
and for same-worker neighbor tests. A worker can own two disjoint intervals.
`LocalPartStart/End` report a single interval and reject a disjoint worker.
Symbolic factorization packs each worker into a contiguous interval in factor
numbering and records the permutation back to physical cells.

Sender groups derive from canonical halo send lists. A multi-peer row has one
authoritative location, so one contiguous interval per destination is not
guaranteed. Core dependencies and export destinations remain separate contracts;
in-place computation must not overwrite active send inputs. The permutation
result exposes subregion starts and core ends for independent work scheduling.

`MeshLocalityOrdering::Build(mesh,anchorKind,adjacencies)` plans first-touch
owned target order for arbitrary anchor kinds. Cell anchors can reorder nodes
and faces; node anchors can reorder boundary/cell entities through the specified
adjacency. Untouched targets append stably. `Input()` feeds ordinary
`NativeMeshTransition` local permutations, preserving ownership and remapping
all fixed/named references, IDs, metadata and companion arrays. External fields
use the returned transfer maps. Element-local node order and cell-face slots
retain their physical meaning. Caches and old bindings follow the existing
transition invalidation contract.

## Ownership and setup

**Construction correction, 2026-10-28:** primary and face/edge builders now
produce owned topology; finalization belongs to the assembler and takes an
explicit GhostSpec. Owned ingress, partition, local permutation and refinement
operations are available. The [semantic audit](https://github.com/harryzhou2000/DNDSR/blob/cfab6865f30aa8ec21a31cbbdeada70e12d9d15b/docs/dev/mesh_construction_semantics_2026-10-28.md)
and [fixture/purpose ledger](https://github.com/harryzhou2000/DNDSR/blob/cfab6865f30aa8ec21a31cbbdeada70e12d9d15b/docs/dev/mesh_connectivity_test_port_2026-10-28.md)
record regression coverage and the explicit legacy periodic-frame exception.

```mermaid
flowchart LR
    input[Owned Runtime arrays / file decoder] --> builder[NativeMeshBuilder]
    builder --> primary[Owned primary topology]
    primary --> placement[Owned partition / redistribution]
    placement --> derivation[Optional owned elevation / bisection]
    derivation --> permutation[Owned local permutation]
    permutation --> topology[NativeMeshTopology: faces / 3D edges]
    topology --> owned[Owned face/edge topology]
    recipe[Explicit GhostSpec from setup caller] --> assembler
    owned --> assembler[NativeMeshAssembler: final ghosts and companions]
    assembler --> state[Immutable UnstructuredMeshState]
    facade[UnstructuredMesh] --> state
    state --> spaces[Canonical EntitySpaces and persistent IDs]
    state --> registry[Full-key named relations]
    state --> arrays[Runtime owned / ghost buffers]
    read[MeshReadAccess] --> state
    read --> view[Borrowed HostView / DeviceView]
    view -. pointers .-> arrays
```

`NativeMeshBuilder` consumes sibling owned Cell, Node and Boundary spaces,
global-index cell/boundary node cones, coordinates and typed companions. It
returns `NativeOwnedMeshData`, not a finalized mesh state. Primary denotes the
node/cell topology; owned versus ghost is a separate distinction applying to
all families, including generated faces and edges.

`ReadSerialMeshesOwned` accepts CGNS paths or raw serial rows per slot.
Each reader validates and canonicalizes its own records. The controller
publishes counts, layouts and persistent identity metadata together.
Reader-owned placement preserves the local arrays and empty prototypes.
Even placement distributes consecutive rows by entity family in shared
typed transfers. The offsets from these counts also define the sibling
spaces. Only an explicit reader holds a global input mesh.

`BuildPrimaryMeshes` inverts the cell and boundary cones together.
In 1D a separate endpoint incidence keeps the midpoint of a quadratic
line out of the neighbor test. The builder fetches temporary node stars,
composes the containment candidates and requests their cones, types and
periodic images together. Ordered replies retain both physical occurrences
of a periodic pair even when they share one cell. This temporary closure
is discarded before the result is returned. The one-mesh builder and
serial file frontends use a single slot in the same schedule.

`NativeMeshAssembler::CaptureOwned` exports native owned rows in global
numbering; `Build` executes the supplied GhostSpec, routes payloads and creates
local-index compute data. Neither needs a legacy mesh candidate.

## Construction, closure and finalization

| Operation | Inputs | Outputs and effects |
| --- | --- | --- |
| Owned primary construction | Owned CellNodes/BoundaryNodes in current global numbering, metadata and coordinates | Inverse node supports, cell neighbors, physical boundary incidence, IDs and owned arrays. Temporary remote support may be fetched. No final ghost state. |
| Owned face/edge construction | Authoritative owned global cones and companions | Owned generated families, parent/subentity relations, physical face slots, periodic companions and IDs. Construction closure is independent of compute ghosts. |
| Owned partition/permutation | Authoritative owned global cones and companions | Exact temporary facial graph, placement/permutation maps and transferred owned payload. No intermediate mesh state or persistent Face family for the graph. |
| Owned elevation/bisection | Authoritative owned primary arrays | New namespace, owned higher/lower-order topology and durable source-ID ancestry. Shared spans/coordinates are fetched sparsely as construction inputs. |
| Traversal compilation | Declarative GhostSpec paths | Validated prefix forest, collect flags, node/parent IDs and breadth-first lists. No adjacency lookup or MPI. |
| Traversal evaluation | Compiled paths and registered distributed relations | Required ghost-ID sets per family. Reads local rows and fetches remote intermediate rows as scratch. Does not construct per-source composed adjacency. |
| Ghost materialization | Selected ghost IDs and registered owned payloads | Owned/appended maps, shared routes and fetched rows/companions. Detached storage. |
| Final assembly | Owned topology and explicit GhostSpec | A validated mesh state with local-index compute views. |
| Live publication | Completed state and coordinated mutation boundary | Installs the state and advances versions after successful construction. |

`ConstructNativeMesh` is a completed-primary-operation frontend for a caller
requesting a state immediately. It constructs owned data and finalizes once.
A pipeline still needing partition, permutation or face construction must keep
owned data and assemble at its end; using that completed frontend as an
intermediate would reintroduce premature assembly. `PrepareNativeMeshTopology`
is a completed operation on an existing publication; the underlying
`NativeMeshTopology::Build` consumes and returns owned data.

For multiple meshes, use `NativeMeshTopology::BuildBatch` on their common
control group. Each slot retains its own communicator, numbering, generated
ID floors and requested families. The scalar entry forms a one-slot batch.
The builder enumerates faces and edges from the same cell closure. It
resolves remote parents, routes boundary associations to their owners and
recovers surviving identities by periodic incidence keys. Named relations
and ancestry use separate source and target remap rounds after identity
recovery. A local phase can request several columns via `Setup::MeshPulls`.
These columns share one row selection and replies restore request order,
including repeated rows. Column destinations must outlive completion.
All members of a mesh declare the same ordered columns even with zero
requests. Ranks outside a mesh leave its slot empty and still enter the
common schedule.

`PartitionNativeMeshesOwned` builds the exact graph supports and transfers
owned rows for the full set of mesh slots. Each graph keeps its own weights,
target ranks and numbering. A single reader can compute its cut locally with
METIS. For a graph distributed over several owners, the external ParMETIS
provider still blocks on that graph's participating ranks during setup.
The grouped migration accepts explicit target ranks independently of this
provider. In particular, moving TreeOverset supplies its joint space-filling
curve cut directly. The scalar `PartitionOwned` wraps the same grouped path.

`PreparedMeshTransition::Batch::PrepareParentRows` retains the sender
offsets computed during migration and checks the corresponding cell and
boundary routes together. Call it while the source and detached destination
are both valid. `CellRows(slot)` then lends the admitted route to the
numerical migration controller. Peers are numbered in the mesh group,
including when that group reverses the order of the control ranks.
Unchanged families still need a valid identity or local permutation.
A recreated parent without a one-to-one correspondence cannot be replayed
with this operation.

For an entire construction pipeline use `ReadNativeCGNSOwned` or
`ReadNativeOpenFOAMOwned`, `NativeMeshPreparation::PartitionOwned`, optional
`NativeMeshRefinement::{ElevateOwned,BisectOwned}`,
`NativeMeshTransition::ReorderOwnedCells`, then `NativeMeshTopology::Build`.
All intermediate EntitySpaces are owned-only; global relation entries may refer
to another rank. Partition and permutation use exact temporary face incidence
without creating a persistent Face family. The assembler is the first stage
that creates the final compute ghosts and publishes a read state. Local cell
worker intervals travel in `NativeOwnedMeshData::localPartRanges`. Final
assembly publishes both exact intervals for each worker. Redistribution clears
the old membership because rows may move between ranks.

`PrepareNativeMeshesForSolverOwned` runs the independent permutations,
topology builds and final assemblies in phase order. Primary-only inputs
request the new numbers of remote cells they reference. Inputs with faces
use the retained transition for the full set of families. Both paths retain
the original rank offsets. The permutation uses cached facial rows when
available. Otherwise one temporary closure can supply both facial graph
construction and core classification. The solver recipe preserves custom
ghost chains and appends them to the default coverage before assembly.

Cauchy passes unstructured file sources to `ReadDomainMeshes`, including
the foregrounds of a partition-only sized background. File ingress timings
are per input. Each member's mesh preparation timing includes the shared
batch wall time and its own conversion to the solver frame. These intervals
overlap and cannot be summed for total startup time. The rotation and
positive scale are agreed before transforming owned and ghost coordinates,
periodic frames and any wall vectors on the detached state. Partition
archives stay in the file frame. Injected geometry and restored publications
are admitted separately to avoid a second read or transform.

The completed C++ read helper retains owned data through partition/refinement
before returning its requested readable mesh. `PrepareMesh` similarly captures
owned data once, permutes, constructs faces and assembles once. Separate calls
to completed-state APIs are separate operations: the Python debugging interface
can request a readable intermediate mesh, but that is not an owned construction
stage or a prerequisite for the native builders. Native and compatible archive
decoders also expose owned-only reads; legacy-primary import calls the owned
builder directly. File loading with repartition keeps that owned result through
redistribution before its one final assembly. The completed partition API keeps
any required face completion owned as well, while retaining original external
field source associations.

Temporary construction closure provides algorithm inputs. Final compute closure
promises which rows applications can dereference after finalization. They share
sparse routing machinery, but temporary fetched rows do not automatically become
canonical mesh ghosts. Primary construction inverts CellNodes/BoundaryNodes,
fetches inverse support for referenced remote nodes, composes neighbors and
containment, and resolves physical boundary sides. Face construction obtains
Cell→Node→Cell support and complete parent cones from authoritative owned rows;
it cannot rely on an earlier solver ghost ring being sufficient.

`MeshAdjacencyRead::AcquireAliases` acquires distinct named descriptors over one
explicit owned/ghost storage pair, source/target spaces and index state. The
adjacency layer validates each descriptor, association, row extent and lease.
It first scans an available strict descriptor, then reuses only the content
constraints already proved under those retained leases. Sorted-unique and
remove-self constraints are separate; if neither implies the other, the
unproved constraint is scanned as well. Names, provenance and mathematical
derivations remain distinct. This is not a way to claim two independently
stored adjacencies are equivalent.

Transition groups candidate aliases by exact complete ArrayStorage identities
for both owned and ghost rows, endpoint families and index state, using its
canonical source/target spaces. It asks the adjacency layer for read scopes;
it does not interpret descriptor constraints itself. Every returned scope has
its own normal read/order leases and can outlive the others. Acquisition is
local work; distributed callers must agree on failures before entering their
next MPI operation. This local proof does not replace rank-wide agreement for
reusing an actual transferred payload or EntityGhostMapping.

Construction closure also runs a compiled GhostSpec. `BuildNativeCellClosures`
accepts one ordered slot per mesh on the supplied control communicator.
The single-mesh entry uses the same driver. Each mesh can select a different
support recipe. When a complete owned
Cell2Cell adjacency is available, the registry traverses that precomputed
composition; otherwise it traverses Cell2Node and authoritative Node2Cell
support (building the inverse if absent). The complete-graph recipe explicitly
collects owned cells' nodes as well as neighbor cells' nodes, so isolated cells
retain their remote node cones. It does not use a separate hand-written ghost
discovery loop. `BuildGhosted(discovery, payloads)` can materialize only the
Cell2Node adjacency needed by construction while preserving all discovered
entity mappings. Traversal supports remain registered and validated. The
default overload still publishes every registered adjacency; an explicit empty
payload list builds mappings only. Selection must agree across ranks.

The construction and final assembly drivers request the detached sender
lists from `AdjacencyRegistry::PublishBatch`. Both use the same lists for
cell types and periodic images, preserving peer and incidence order. The
typed transfer provider posts all required columns before waiting for
completion. The lists live only through setup. Standalone `BuildGhosted`
continues to export reusable per-family transfer mappings.

Specializations are allowed inside the DSL, tree evaluator, adjacency and
EntityGhostMapping facilities. Those facilities remain responsible for
semantics, leases, numbering and routing; a consumer must not substitute its own
unchecked storage walk or transfer policy for them to improve timing.

## Adjacency storage through halo and migration

Generic ghost fetching and named/canonical adjacency publication preserve the
local source's table width/stride, padded capacity, or CSR family by default.
Capture, global/local index conversion and redistribution retain those physical
row contracts; they never compact a fixed-width payload into temporary CSR.
Named descriptors may alias the same owned/ghost allocations without losing
the shared shape. Discovery scratch is reused only if its family and physical
stride/capacity match the required destination contract as well as the mapping
and value version. Otherwise the payload transfers into the final shape.

Rank-local strides/capacities may differ, but every incoming logical row must
fit the receiving rank's declared shape. Incompatible widths/capacities reject
collectively before payload binding or mesh publication. `TransferLayout::Compact()`
is an explicit opt-in for compact scratch. Only logical slots are sent; unused
padding is not payload. Physical face/boundary-to-cell incidence still enforces
its two ordered slots at publication, including empty ranks.

## GhostSpec is a coverage contract

`CompiledGhostTree::compile(spec)` publishes an immutable shared program. Only
const `Roots()`/`Levels()` inspection is exposed; there is no public partially
initialized program. `NodeCount()`/`MaxLevel()` describe that same publication.
Copies share the program, while modifying the input GhostSpec cannot change it.
The collective `Signature()` includes the actual executable entries, parent IDs,
collection flags and complete length-prefixed adjacency descriptors. Diagnostics
from `dump()` are not used as the execution agreement. Recompile a changed recipe.


Each GhostChain names an anchor family, a sequence of full adjacency descriptors,
and the family to collect. Each root starts with this rank's owned entities of
its anchor family. Intermediate entities may belong to any rank; ownership
determines routing, not topology or path membership.

Only the exact endpoint of each input chain is a collection endpoint. It may be
a leaf or may have children contributed by another chain. Evaluation keeps a
separate reached set for every compiled node and expands a child only from that
node's own parent state; sibling frontiers are never merged for propagation.
Endpoint sets of the same entity kind are sorted and unioned only at the final
result. A node can therefore both contribute to the result and feed descendant
branches without changing either role.

An implementation may discard owned targets immediately at a terminal node:
they cannot enter the ghost result and have no descendants to seed. It must
retain them at every node with children, including a node that also collects.
This avoids sorting large local incidence expansions without changing any
branch frontier used for propagation.

```text
owned Bnd --Bnd2Node--> Node --Node2Bnd--> Bnd [collect remote IDs]
```

This is not equivalent to separate Bnd→Node and owned-Node→Bnd requests.
Reached nodes do not join another root's seeds. Compilation merges shared
anchor/hop prefixes, not all positions having the same entity kind. It does not
invent continuations from other registered relations. The boundary default also
requests Bnd→Node→Bnd→Node for the new boundary cones. Final sets union the
collected endpoint results; temporary intermediate fetches need not all
survive. The default cumulative ring policy is expressed explicitly as one
chain per depth from one through `cellLayers`; a single deep chain requests
only its terminal depth.

The assembler accepts the recipe explicitly. Defaults are selected by setup
frontends, not recreated inside assembly. Preserve the declarative policy
through reorder/redistribution and explicitly extend it for requested topology.
Recompile against current definitions; old pointers, local row numbers and MPI
bindings are not a recipe. All ranks must supply matching path semantics and
invoke collective stages in the same order. Missing required relations and
invalid paths are errors, agreed collectively before the next communication.

The exact assembler never edits its supplied recipe. The completed-operation
helper `AssembleNativeMesh(..., 0)` preserves a retained policy, selecting a
one-ring default only if none exists. A positive explicit depth replaces standard
Cell2Cell prefixes with explicit endpoint chains for every depth from one
through the requested value. If no Cell2Cell-rooted cell chain exists, it adds
cumulative cell and cell-node chains while retaining other custom paths. This
allows a restart/preparation request to change cell depth without dropping
boundary or named traversals. All ranks agree on this option even when it would
not otherwise change the resulting tree.

## Composition versus distributed traversal

### CPU setup work sharing

With both OpenMP build switches enabled, native setup uses independent row
teams under the same explicit `DNDS_DIST_OMP_NUM_THREADS` policy as numerical
operators. Leases, registry changes, route construction, MPI and publication
remain on the controller. Workers use retained immutable views and disjoint
unpublished outputs; allocating/validating setup work joins before a captured
exception reaches the collective failure boundary.

Ghost evaluation expands the rows of each exact branch, rather than relying
only on concurrency between branches. Its count/prefix/fill scratch is bounded
by that branch's local requested source rows. Output keeps source-row order,
then applies the existing sorted-set union. Siblings retain separate frontiers;
there is no global-entity-sized scratch or worker MPI. A fetched-row validation
failure cannot escape an OpenMP worker or let another rank continue publication.

Ordinary Any/All composition can process output rows independently. Custom
predicates and frame matchers keep serial callback invocation because the public
callback contract does not require thread safety. Likewise, first-occurrence
subentity numbering, periodic frame selection, ownership resolution and per-peer
message appends retain their prescribed order. Their independent input/output
fills may use teams without changing entity IDs or physical incidence slots.

`Compose(AB, BC)` returns one adjacency row per owned A. Its current local
interface requires the necessary BC rows to be available and throws if a row is
missing; it does not fetch them automatically. `ComposeAll` selects candidates
containing every intermediate incidence. Custom/exact filters retain full
named/versioned semantics.

`Evaluate(tree)` discovers unions of reachable entities and automatically
fetches remote intermediate rows along the declared paths. It does not retain
separate final neighbor rows per starting entity. A correct ghost set therefore
does not establish that a composed relation was constructed. An AdjacencyDescriptor
descriptor alone is not a materialized adjacency array.

Final ghost publication constructs one immutable `EntityGhostMapping` per
source entity space. It records the source owned/ghost order and reusable
`RowTransferPlan`, not adjacency semantics or a route tree. `BuildGhosted`
resolves descriptor aliases only after those mappings exist. Its O(1) payload
identity includes source/target kinds, global/local state, exact owned
view/layout and the `EntityGhostMapping` identity. Across ranks, each descriptor
must agree on the same earlier descriptor ordinal through the adaptive optional
integer agreement helper. A match shares the completed owned+ghost payload;
the descriptors, spaces and mappings remain distinct objects. Input ghost rows
are not reused. Descriptor ordinals are local to one `BuildGhosted` call and
are recomputed from the current sorted registry.

Separately, the registry retains the last temporary remote-row fetch per
descriptor. Publication may reuse that scratch only when its exact ordered
global row-ID list equals the final canonical source ghost list and its value
version is unchanged under a newly acquired read lease. All ranks agree on
that decision before choosing reuse or the ordinary EntityGhostMapping transfer.
An active writer, a completed alias write, a different branch frontier or a
larger endpoint union causes a miss. Scratch is bounded by locally requested
rows; comparing those sparse ID lists does not allocate global-sized data.
Successful reuse consumes the scratch entry into one publication. Separate
publications therefore own independent ghost values; semantic descriptor
aliases inside one publication still share its payload. Writes to an earlier
publication cannot change a later publication's ghosts.
This check is separate from the O(1) mapping-identity key used for descriptor
aliases. Arbitrary ghost buffers from an input mesh are still not reused.

## Semantic validation requirements

The default setup policy matches legacy coverage: the configured cell ring,
the connected owned-boundary ring, and optionally complete owned-node stars.
It does not include every boundary incident to every reached cell's nodes. Such
a broader request must be an explicit chain; it can otherwise add a second
boundary ring and conceal the coverage contract in inflated ghost sets.

Periodic `Adj::Bnd2Cell` follows the legacy owning-cell/self convention; an
external nonperiodic boundary keeps an absent second slot. The distinct
`Adj::Bnd2CellCoupled` definition stores the physical owning/partner slots. The
physical-frame containment relation remains a separate sorted-set definition.
An operator requiring local partner cells requests the coupled traversal in
its GhostSpec rather than relying on registration to fetch more ghosts.

Owned-node stars provide all incident cell/boundary candidates and their node
cones. A node-centered algorithm needing additional faces/edges must declare
those traversals too; the cell-centered default does not promise every face of
every remote incident cell. Inverses have sorted entity-set semantics. Recover
multiple periodic occurrences from each parent's ordered cone and image bits,
rather than interpreting one support entry as one physical occurrence.

Independently derive expected per-rank reachability from authoritative global
topology, then compare IDs and local dereferenceability after construction,
topology completion, permutation and redistribution. Include remotely owned
intermediate nodes and empty ranks. Periodic node images and physical face slots
are part of the answer; canonical node equality alone is insufficient.

Periodic cell-to-face flags are relative to the generated face owner's stored
node frame. Ownership exchange must transfer that transform together with the
face ID. A peer's local first-parent frame may differ, so its provisional XOR
cannot be retained after installing the owner's face ID. The frozen legacy
interpolation exchanged only ID triplets and produced two inconsistent flags
on the two-rank periodic 32-cube probe. Native interpolation exchanges the owner
transform as a fourth word; tests compare the complete image-labeled face at
each parent slot, including remotely owned faces. The semantic audit records
this legacy defect explicitly rather than reporting byte identity.

Owned geometry/numerical comparisons exclude duplicate ghost storage and cannot
prove local coverage. Explain count differences with exact expected sets and
the recipe. Preserve legacy test purposes and independent oracles rather than
weakening assertions to reproduce a passing case count.

Cell-node cones always have local coordinates. The builder's `cellLayers`
controls cell rings; `completeNodeStar` includes all cells and boundaries
incident to owned nodes. Empty ranks participate. Native topology rebuilds
shared-parent support from authoritative owned cones before interpolating faces
or edges, so incomplete incoming ghosts cannot create duplicate entities.

## Relation identity and the setup DSL

An `AdjacencyDescriptor` is a full semantic key: source/target families, path, selection,
self policy, ordering, periodic policy and named/versioned definition. Endpoint
pairs alone do not identify a relation. Direct FaceCells, FaceNodes followed by
NodeCells with any-node selection, and all-node containment can coexist.

```mermaid
flowchart TD
    key[Full AdjacencyDescriptor descriptor] --> access[MeshAdjacencyRead + canonical spaces]
    access --> inverse[AdjacencyRegistry::Inverse]
    access --> compose[Compose / ComposeAll / ComposeFiltered]
    access --> tree[Compiled ghost traversal]
    tree --> discover[Evaluate: sparse owner row requests]
    discover --> publish[BuildGhosted: shared routes and typed payloads]
    inverse --> named[Distinct named MeshAdjacency]
    compose --> named
```

`AdjacencyRegistry` supplies native inverse, composition, interpolation and
sparse ghost evaluation. `MeshConnectivity` retains compatibility spellings for
the setup mathematics, forwarding to this native implementation. It does not
own mesh storage. `RegisterMesh` uses the explicitly requested native groups;
additional full-key relations can be registered with retained read access.

Inverse always has its own descriptor and sorted-set semantics; it does not
silently become a physical fixed-slot relation. `Compose` selects a union,
`ComposeAll` requires all intermediate incidences, and custom selection requires
an explicit stable definition. Callers must supply the needed intermediate
support rows; composition does not invent missing support.

Registration retains immutable relation reads. Repeated traversal shares native
global payloads or caches one local-to-global conversion per relation, rather
than recreating every owned row at each hop. Serialize operations on a registry.

Topological relations preserve element slots, orientation, periodic companions
and permitted absence. `SortedUnique` requires strictly increasing **decoded
global** targets, even when their local indices are not numerically sorted.
Named variants never overwrite a fixed solver-facing slot merely because their
endpoints match. Hash IDs accelerate lookup; full signatures establish identity
and collective agreement.

## Local compute, detached conversion

Published compute relations stay local. There are no `adjPrimaryState` group
variables or in-place `AdjGlobal2Local*` / `AdjLocal2Global*` mesh operations.
For setup inspection or independent transformation, convert a detached relation:

```cpp
auto relation = mesh->ReadAdjacency(Adj::Cell2Node);
auto global = MeshAdjacency::Convert(relation, Adj_PointToGlobal);
auto local = MeshAdjacency::Convert(global.Read(), Adj_PointToLocal);
// The source publication and its generations have not changed.
```

`MeshAdjacencyRead` retains its values, row metadata and source/target
association. Conversion preserves row shape and slots; it uses the explicit
canonical target space rather than guessing a map from endpoints. See
[the conversion contract](../dev/geom_native_index_conversion.md).

An EntitySpace describes current owned rows followed by ghosts. Current globals
are rank-offset addresses. Persistent `(namespace, kind, ID)` identity is
separate and is never used as an adjacency subscript. Maps must be refreshed
when numbering changes; equal counts do not prove the same order.

## Coordinated owned refinement

The solver's [owned derivation](../../src/Geom/Unstructured/SolverMeshPreparation.cpp)
collects all inputs requiring the same refinement round. At a given depth
it runs [ElevateOwnedBatch and BisectOwnedBatch](../../src/Geom/Refinement/OwnedRefinement.hpp)
in dependency order. Bisection consumes elevated cones. Ranks outside a
mesh supply empty slots. Empty owners inside the mesh participate in
numbering and can still serve neighboring rows. The scalar interfaces
drive these same operations for one mesh.

Elevation uses the temporary cell closure for shared spans, nodal
coordinates and original IDs. The local ownership resolver picks the
lowest incident mesh rank. A grouped sparse pull supplies remote boundary
parents. Node, cell and boundary prefixes follow each mesh's own rank
order. `BuildPrimaryMeshes` builds the owned relations before final ghost
assembly. Scratch span IDs never become published mesh edges.

## Coordinated placement and remapping

Single-mesh callers keep the synchronous transition APIs. Cauchy submits
an ordered slot list through `PreparedMeshTransition::PrepareBatch`. Each
rank omits the slots for groups it does not belong to. A member that owns
zero rows still participates. The retained path shares the same owned
transition code with `NativeMeshTransition::BuildOwned`.

1. `NativeMeshAssembler::CaptureLocal` pins the source, validates its
   published ordering and converts owned incidences to global numbering.
   The caller agrees the exact inventory before consuming it. Ownership
   here excludes all ghost suffixes throughout the group. It is safe to
   construct an empty push and pull schedule locally. An empty pull list
   on one rank alone would be insufficient.
2. `NativeMeshTransition::RunOwned` resolves explicit and default follow
   specifications by dependency depth. Each local builder identifies
   remote leader rows. It coalesces references from all followers of
   the same leader. The controller submits a combined lookup across mesh
   groups, waits and returns results to the corresponding local builders.
   The rank numbers in those results are in the mesh communicator.
3. The numbering phase packs counts for all entity families. Its provider
   posts independent reductions, inclusive prefix scans and incoming counts
   on member communicators before waiting. The resulting offsets also
   define the new owned spaces. A combined lookup resolves remote references.
4. The payload phase groups relations and companions by element type.
   Runtime binds the joint routes and starts one transfer group. The local
   finish restores each storage layout, attaches aliases and sorts only the
   required relations. The final assembler builds the ghost closure. All
   destination handles and field attachments are reserved before publication.

`Setup::RunMeshPhases` expands a fixed sequence of `MeshPhase` types.
The mesh list and dependency depth are runtime inputs. For each phase the
driver runs the named local preparation over the members, calls the
phase provider's `Submit(batch)` once, waits for that round, then runs the
optional local completion over the members. The provider knows the protocol
and can combine compatible requests or post independent ones. It owns any
requests and buffer leases through completion. A control rank with an empty
member list still enters the provider. The driver can use a blocking
agreement across the complete batch at a dependency boundary. A per-mesh
preflight inside the local loop would violate this ordering.

The default follow list moves nodes and boundary records with cells.
An explicit list replaces that default. TreeOverset includes both and
also follows retained faces and edges through their cell incidences. A
shared entity goes to the smallest target rank among its incident cells.
A physical periodic boundary follows its own side. This preserves
persistent IDs and ordered topology across an ownership change. Explicit
destruction and recreation allocates new identities.

Missing inverse supports use a shared sparse incidence exchange. During
closure, each tree depth has one request phase and one reply phase across
all participating meshes. Shorter trees return empty work. Publication
uses the resolved ghost maps again for coordinates, IDs, element metadata
and periodic data. Traversals have independent registry scratch per slot.
The standalone ghost API also returns reusable per-family Runtime routes.

State publication compares the mesh inventories and all audit switches
before exchanging ID evidence. Each ghost sends its claimed persistent ID
to the owning row. An optional global uniqueness check sends owned IDs to
hash buckets in the same exchange. Buckets are scoped to a mesh and an
entity family. Mesh leaders supply missing namespaces and all owners
contribute their maximum IDs to a single metadata reduction. Validation
finishes before the detached states can be published.

Native host scalar attachments use the same sender offsets as the retained
mesh. A registered adapter describes local storage and constructs an
unpublished result. The controller groups active columns by scalar type
and initiates all the transfers before waiting. The numerical field layout
can differ from the application's wire layout. Table stride, padded capacity
and column ordering are reconstructed from the requested destination
policy. The compatibility Runtime Field moves its full stride. A field on
an unchanged family can be rebound without moving the owned values.

The multi-mesh route accepts native host scalar attachments on surviving
families. A slot may explicitly recreate faces or edges. A field on a
destroyed family has no automatic transfer. Only the missing families
enter the grouped topology builder, before final ghost assembly.
Application-defined collective callbacks and device attachments still
use the single-mesh API. For `RebuildOutput`, the controller passes all
requested destination meshes to [NativeMeshOutput::BuildBatch](../../src/Geom/IO/NativeMeshOutput.cpp)
before publication. Periodic image requests, counts and label replies
use the same slot order. An invalidated cache occupies an empty slot.

### Grouped input and archive restoration

[ReadMeshArchivesOwned](../../src/Geom/IO/NativeArchiveRows.cpp) reads
each file on the specified membership. Once all files are closed,
[OwnedSpaces](../../src/Geom/Setup/OwnedSpaces.cpp) collects family sizes
in one table. Prefixes follow mesh rank order, even for a reversed subset
of the control ranks. A full archive restores its saved incidence and
persistent namespace. A primary archive supplies node cones for grouped
incidence construction. Legacy primary rows receive a fresh namespace.
The resulting owned rows can enter graph partitioning before ghost assembly.
Writers use the captured rank lengths for each entity family. They compare
the combined metadata before entering the file protocol.

[ReadBoundaryFiles](../../src/Geom/IO/BoundaryIngress.cpp) accepts a mix
of bare CGNS and HDF5 walls. A designated CGNS reader loads the source.
Every participating rank receives the label and body inventory. Restored
or newly constructed cells carry their six-column labels through the same
permutation as the geometry. Grouped assembly imports the referenced nodes.
The controller checks primitive identity, body selections and symmetry
provenance before returning any wall. For partition-only output it captures
all requested primary meshes and labels before opening the output files.

For fitted wall-distance archives, [MaterialWallDistance](../../src/Geom/TreeOverset/MaterialWallDistance.cpp)
matches saved node and facet IDs in separate slots of a common directory.
Both families transfer together after route admission. A slot doing a
fresh search does not consume archived values. A nonmember contributes
neither IDs nor values but still participates in control decisions.

### Initial Cartesian construction

[ReadCartesianDomains](../../src/Cauchy/Core/DomainMesh.cpp) supplies
one ordered table to [StaticMeshBatch](../../src/Geom/Cartesian/StaticMesh.cpp).
Control ranks outside a membership supply empty slots. A member without
leaves still participates in its tree's rounds. Each tree keeps its own
dimension, root, periodic axes, ordering and refinement limits.

1. [StaticTreeSizing](../../src/Geom/Cartesian/StaticTreeSizing.cpp)
   marks local leaves. [ConstructionBatch](../../src/Geom/DyadicTree/ConstructionBatch.cpp)
   collects the row and split counts for all participating trees. When
   necessary, a first recut moves whole parents and their marks before
   expansion. A second recut can place the children. A settled tree drops
   out while others complete their dependent rounds.
2. [LeafContacts](../../src/Geom/DyadicTree/LeafContacts.cpp) batches credit
   offers, grants, probes and replies. The contact budget applies per tree
   and rank. On the final balanced round, retain the oriented face contacts.
   [BuildFresh](../../src/Geom/Cartesian/CartesianSpaceBatch.cpp) checks the
   publication and periodic axes, builds the local faces and exchanges
   ghost requests across the batch.
3. [CartesianSolidBatch](../../src/Geom/Cartesian/CartesianSolidBatch.cpp)
   sums counts and exact volume units in separate slots of one reduction.
   One record exchange supplies both ghost activity and solid labels for
   local face classification. Center masks and whole-box certificates use
   different validation rules.

[Imported walls](PreparedBoundaryQueries.md) publish their directories in
one round. A contact-only seed can supply certified SFC intervals for
later rounds. After each recut, route these intervals to their new owners
before applying interior exclusions. The seed and final classification
each use [CartesianWallBatch](../../src/Geom/Cartesian/PreparedCartesianWall.cpp).
The two stages have different leaf sets.

[Passive sources](../../src/Geom/Cartesian/MaterialSizing.cpp) occupy
ordered (tree, source) slots for assembly, neighbor smoothing, radius and
revision. Each scan of the current leaves combines material caps and wall
bands with the regional field. The source and background-owner routes
share the same physical and normalized closed-box tests. The last scan
checks the balanced publication. A source pose callback must be local.

[Stationary repair](../../src/Geom/Cartesian/StationaryWallRefinement.cpp)
advances the unresolved trees by support and refinement round.
[Archive restoration](../../src/Geom/Cartesian/CartesianArchiveBatch.cpp)
rebuilds ownership, contacts and solid data after file access. Collective
file protocols and distributed ParMETIS calls can still block overlapping
memberships. `PrepareGroups` coordinates failure across those calls.

### Cartesian placement and motion

A pure SFC recut preserves global leaf ordinals. `CartesianRecut` first
agrees the cut policy and ownership across the participating slots. An
unchanged slot keeps its publication. For a changed cut,
`LeafRepartition` moves the keys. `CartesianSpaceBatch` moves each
oriented side's neighbor keys and ordinals with the same leaf permutation.
It reconstructs owned and ghost indices and uses the ordinary local face
builder. Incidence slots distinguish the two images of a self-periodic
face. A separate sparse request round publishes the new halo. Solid
snapshot routing and numerical support numbering use the resulting
spaces. Adaptation can change the leaf set and needs new contacts.

Two controllers schedule the work around these dependencies.

1. During [queued redistribution](DerivedDataMigration.md#live-cauchy-handoff),
   `MixedMeshTransition` posts the changed tree keys before starting the
   independent native remap. The first consumer is `AssembleSpaces`.
   Both mesh kinds submit their parent routes together.
2. During joint fitted placement, [UnifiedMigration](../../src/Geom/TreeOverset/NativeMigration.cpp)
   posts the BG counts while preparing all FG requests. Once counts
   arrive it posts solid records and any changed leaf keys, runs the
   batched FG transition, then joins the payloads. The tree manager
   reassembles activity and checks the motion interval on the candidate
   partition before publication. Retained placement skips this recut.
   All domains in a weighted SFC cut share the same ordered ranks.

A fitted overset epoch uses the BG owners as an ordered prefix of the
coupling communicator. The numerical BG can share the epoch's immutable
geometry when any omitted ranks own no leaves and have no halo rows.
`OwnerPrefix` validates that condition and publishes fresh identities and
the BG communicator. The material mask is all fluid. Overset activity and
physical interface zones are projected separately using the mask halo
already obtained in the joint FG and BG assembly. These projections
are local. The controller coordinates the compact numbering exchange.

## Closure and sentinels

`NumCell()` counts owned cells; `NumCellProc()` includes ghosts. An entry in a
local relation can still be an explicitly encoded unavailable global
(`-1-global`) in outer support. `UnInitIndex` is a distinct permitted absence,
such as the second cell on an exterior face. Check both cases before indexing.

Owned-cell face stencils provide their required face/node/cell closure.
`allFaceCellsLocal=true`, together with facial requirements, additionally
requires adjacent cells on every captured face to be local, apart from exterior
absence. Do not infer this stronger promise from ordinary `CellFlux()`.

Inverse node support and outer ghost rows may require wider closure than an
operator requested. Ghost construction stores local/requested/served rows and
rank metadata, not global-sized lookup vectors. Reader-only serial input and
explicit wall/smoothing surface datasets are separate scaling limits.

## Physical faces, edges and periodicity

`AdjacencyRegistry::InterpolateBatch` requires a complete parent closure.
The query callbacks enumerate local incidences and resolve ownership.
They must perform no communication. The driver gathers one count per
slot and rank, then reconstructs offsets in each mesh's communicator
order. The first transfer carries the parent ID, generated entity ID,
incidence slot and owner's periodic transform. The second transfers
completed parent rows and periodic images to the parent ghosts. The
single-mesh `Interpolate` entry runs the same two phases.

Physical FaceCells has two ordered incidence slots. A self-periodic face may
contain the same cell twice in different slots; a mathematical inverse retains
one unique cell. Use the actual cell-to-face slot with `CellIsFaceBack` and
`CellFaceOther` to distinguish these occurrences.

Periodic node-image bits belong to ordered incidences, not just canonical nodes.
Preserve them with node/face/edge slots and use the captured periodic transforms
for physical coordinates. Shared high-order faces must agree on every node ID,
including midside nodes; geometric coincidence alone is insufficient.

Faces are available in 2D and 3D; distinct edge construction is 3D. Boundary
entities retain zone labels separately from physical faces. Boundary extraction
creates a new lower-dimensional native mesh with durable source-ID ancestry.

## Callers and field transfers

`MeshAuditOptions` controls per-publication diagnostics separately from
`MeshReadRequirements`. Both `persistentIdentity` and `closure` default to true.
The identity switch controls duplicate-ID audits and owner/ghost-ID comparisons.
The closure switch controls the diagnostic owned CellFaces-to-FaceCells
reciprocity pass. It does not disable required ghost construction, local
dereference validation, shape/type/index/sentinel checks, periodic side-bit
validation, higher-order node matching, or collective schedule agreement.

Disabling an audit is an explicit caller assertion that the immutable producer
has established that invariant. It can admit duplicate IDs or inconsistent
incidence, so it is not an alternative validity test. The effective policy is
retained by a state and propagated through capture, assembly, transitions,
geometry replacement, topology construction and derivation. Fresh
`NativeMeshBuildOptions::audit` defaults to full when unset; derivation inherits
the source policy when unset, or honors an explicitly supplied override. Archive
decoding starts with full audits; audit settings are not checkpoint metadata.

At a checkpoint, `state.Audit()` collectively reruns full identity and incidence
audits of that exact immutable publication without rebuilding, reordering or
changing its retained policy. `state.Audit(options)` selects diagnostic passes
explicitly. All ranks must supply matching flags, including empty ranks.

Construction, ghost evaluation and publication are setup collectives. All ranks
use the same communicator, options, relation signatures and call order, including
empty ranks. Keep communicators alive and complete asynchronous producers before
host setup. A callback must not enter collectives or mutate the source.

`EntityGhostMapping::TransferRows` and `BeginRows` retain the source's published
shape through payload binding. Both use the mapping context's optional safety
policy. `BeginRows` creates an isolated message namespace so several companion
transfers can be active together; that namespace inherits the policy rather
than restoring default-on checks. Context-policy, schema and routing agreement
remain required. With checks disabled, invalid source/order/shape aborts the
communicator instead of permitting a rank-local retry. Keep each returned
`PendingRows` and its operation alive until completion before reading ghosts.

`NativeMeshTransition` carries full-family row transfers and the exact input
`sourceSpaces`. Validate fields against those descriptors before applying a
transfer; topology completion can add families with an intermediate source
space. `PreparedMeshTransition` stages mesh and registered field changes as one
publication. Raw buffer size is not a field-association proof.

A plain view or row span is borrowed. Retain its access owner until all CPU,
worker and GPU use completes; join all consuming streams before declaring
completion. Readonly Python rows retain their leases after a scope closes.
Tracked publication rejects active facade readers. See [MeshFacade](MeshFacade.md),
[publication](NativeMeshPublication.md), and [managed edits](ManagedMeshEdit.md).

`Geom/Access/CellFaceIncidence.hpp` provides a minimal canonical incidence
publication for numerical operators that need only cell-to-face slots,
ordered face parents, face zones and periodic side bits. Host capture shares
the native arrays. Explicit `Placed` copies only those owned/ghost buffers and
their existing row layouts; it does not upload coordinates, node cones or
unrelated metadata. `AcquireRead` validates numbering generations and pins the
source through operator completion without performing an upload or device
fence. Keep the returned `CellFaceIncidenceRead` through every asynchronous
use. The cache owner alone does not prevent source replacement: topology,
distribution, layout or interface changes reject a subsequent acquisition;
geometry-only edits leave this purely topological publication valid. CFV's
finite-volume geometry uses this facility instead of a full device mesh
snapshot for its gradient/RHS/linear incidence consumers.

This page describes current contracts. Historical `AdjPairTracked`,
`AdjIndexInfo`, mutable SerialRW ingress and legacy global/local build chains
belong to migration records, not the current construction API. Test definitions
and documentation do not establish a successful runtime validation gate.

## Nodal wall-distance vectors

`BuildNodeWallDist` returns the vector from the nearest selected wall patch to
each mesh node, in mesh coordinates. Selected wall nodes have zero distance.
For a 2-D mesh, method 1 evaluates the Line2 or Line3 shape functions at the
configured line quadrature points and searches the finite segments joining
successive points and endpoints. Its error on a curved wall therefore depends
on the subdivision. In 3-D, method 1 searches the triangulated surface patches.
Methods 0 and 20 retain the endpoint-chord approximation for line elements.

## Line partitions and surface closure

For Line2 and Line3 the first two cell slots are endpoints. The native
`LineEndpointNeighbors()` relation uses shared endpoints, including
branches. A quadratic midpoint alone never creates a partition edge.
General cell-to-node incidence and the resulting all-node star still
include the midpoint. Keep the two queries distinct when choosing a ghost
recipe. No artificial faces are required to partition a line mesh.

For shells, shared edges determine the partition graph. Two patches
touching only at a vertex can still appear together in a node star.
The [boundary snapshot](BoundaryGeometry.md) requests cell-to-node closure.
Its native read view can report neighbors outside this limited closure as
unavailable. An operator requiring a complete star must prepare it before
taking the read lease. A physical absence and an unavailable remote row
have different encodings.

## Coordinating surface queries and foreground handoff

`DistributedInterfacePointMap::MatchBatch` accepts ordered patches on
one coupling communicator. A process can supply an empty point table
and can omit a nonlocal donor. Query IDs need only be unique within their
local slot. Sparse slots share the coarse-box gather and receiver credits.
The smallest requested budgets apply to the shared sparse exchange.
Explicit all-gather slots retain their replicated geometry behavior.
The receiver arbitrates all proposals within each slot before requesting
the selected elements' metadata. `DistributedDonorPointRoute::FromSurfaces`
then verifies donor identities and prepares a return route per patch.
The single-map entry points run the same sequence with one slot.

For a native foreground recut, retain the sender order and translate peers
to the coupling rank order while the source and destination are both alive.
This provides the material row map for activity handoff. A replacement
without that provenance needs the sparse join on body and persistent cell
ID. An unchanged order can use a local map once identity is established.
The resulting activity transfer carries bits for the participating bodies.
It precedes the decision that can admit a new active row. Solver mean and
history transfers consume the finalized support separately.

For restart, [`Setup::BuildIdRows`](../../src/Geom/Setup/IdRowBatch.hpp)
first routes source and target records to a directory within each member
group. It compares full IDs within a slot. A hash selects the directory
rank and has no bearing on equality. Each ID must have exactly one source.
The default bijection also requires one target. Gather mode allows unused
source rows and repeated target requests, including legacy dense archives.
The second round replies to each pair in the same order at both ends.
Runtime then binds the resulting per-group schedules. A nonmember passes
an absent slot. A member without rows passes typed empty arrays.
