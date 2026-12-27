# Single-root dyadic tree geometry

`Geom/DyadicTree/Node.hpp` and `Sfc.hpp` provide CPU integer topology and
Morton/Hilbert ordering for one quadtree or octree root. Geometric identity is
`DyadicNodeKey<d>{anchor, level}` on a fixed finest lattice. It is independent
of traversal order, MPI owner and current local row numbering.

`DyadicTopology<d>` validates depth, alignment and extent, and supplies parent,
geometric children, siblings, ancestry and same-level face/edge/corner node
queries. Missing root neighbors return `std::nullopt`. These are virtual-node
queries; they do not discover refined leaf neighbors or perform communication.
Geometric child bit `axis` selects the upper half on that axis. A box-side axis
and direction are separate from Elements face numbering.

`SfcCodec<d>` uses a 64-bit code with `d*height <= 63`, so the root's exclusive
end remains representable. Its point domain is the half-open integer root.
Encode/decode take O(d*height) bit operations. Morton interleaves axis zero
first (the most significant axis bit). Hilbert uses the full n-dimensional
transpose/Gray transformation of John Skilling, *Programming the Hilbert
curve*, AIP Conference Proceedings **707**, 381–387 (2004),
[doi:10.1063/1.1751381](https://doi.org/10.1063/1.1751381).
Both 2D and 3D use the complete transformation. No Hilbert child ordering is
substituted for a geometric octant.

`Interval(node)` gives the complete half-open range of finest codes in the
node. `NodeAt(code, level)` reconstructs its geometric ancestor. `CurveChild`
and `GeometricChild` convert the two child-number conventions in the parent's
orientation. Changing the codec never changes the geometric tree hierarchy.

`SfcPartition` stores P+1 ordered cut codes, including empty intervals. Its
owner lookup is O(log P), with O(P) storage; the exclusive root end has no owner.
The directory itself does not validate that a cut falls between actual leaves;
the distributed leaf producer must establish that additional invariant.

Depth, malformed keys, invalid child indices and out-of-domain queries are
recoverable input errors. The maximum heights are 31 in 2D and 21 in 3D.
Code arithmetic uses unsigned 64-bit values; integer box endpoints must also
retain that width. A node key alone is not a versioned mesh handle: consumers
must retain the relevant publication identity across topology changes.

Maintained tests exercise pinned Hilbert orientations, exhaustive small trees,
geometric subtree coverage and curve adjacency, random maximal-depth inverses,
virtual-neighbor reciprocity and empty-rank partition cuts. Distributed mesh,
Cartesian face and overset acceptance are separate from these pure queries.

## Distributed leaf publication

`DistributedDyadicTree<d>` stores owned, curve-sorted leaf keys in immutable
Runtime host Arrays. Each rank owns one contiguous curve interval, which can
be empty. `FromOwned`/`FromOwnedArray` collectively validate local tiling,
cross-rank continuity, complete root coverage and matching codec/generation.
The retained publication pins storage; shallow Array aliases cannot mutate it.
`Uniform` constructs only the caller's share of a uniform level.

Native leaf keys use `FixedRows<d+1,d+1>`. The host-only
`FromOwnedArray` entry also accepts an external table with extra physical
pitch. It pins that table in place and retains its original stride.
[Cartesian numerical views](CartesianTreeMesh.md#storage-of-geometry-and-topology)
always publish compact keys for their own material and projected row spaces.

The replicated directory contains P+1 cut codes and O(P) rank extents/counts.
`LocateLeaves` uses half-open integer point ownership. `IntersectBoxes` uses
closed lattice boxes, including edge/corner contacts and the root boundary.
`FaceLeafNeighbors` returns only positive-measure opposite-face neighbors.
All batch methods are collective, including empty query/owner ranks. Local
`OwnedNode` and integer algebra perform no MPI.

Box routing descends the dyadic hierarchy until a subtree belongs to one rank,
deduplicating its owners in curve order. Each owner searches only its sorted
local leaf intervals. Query and reply records use `Geom/Setup/RecordBatch.hpp`
over Runtime `SparseBatchExchange`. Every queried peer returns an explicit
completion record with a checked match count. Requests carry publication and
query identities; phase disagreement is checked before payload preparation.
No replicated entity directory, finest-level raster or volume BVH is built.

The finest lattice is an integer address space, not an allocated grid.
`LocateLeaves` encodes one point in O(dH) bit operations, finds its rank in
O(log P), and searches that owner's stored leaf starts in O(log N_local).
It does not walk the point through every tree level. Box routing splits only
intersected subtrees that straddle rank cuts; local search splits only
intersected ranges containing multiple stored leaves. A single stored leaf
terminates that branch, and a wholly contained range emits its existing
leaves directly. `FaceLeafNeighbors` uses this closed-box search and filters
to positive-measure face contacts. None of these operations enumerates the
2^(dH) possible finest cells.

Query cost still includes visited hierarchy nodes, SFC bit operations,
binary searches, candidate owners and returned leaves. A broad box can
return the whole actual mesh; a deeply refined, unbalanced face can have
many neighbors. Ordinary face 2:1 limits accepted opposite-face leaves,
but does not by itself bound all edge/corner candidates of the closed-box
broad phase. Retain the overset local-size and incidence assumptions for
those bounds. Increasing H with unchanged physical leaves and queries
changes code arithmetic, not the number of visited query nodes. Maintained
2D/3D MPI regressions compare this count at H=4 and the maximal H for both
Morton and Hilbert, including sparse adaptive trees and empty issuers.

Results contain actual leaf keys, authoritative ranks and source local rows.
They retain the source publication and generation; `ValidateFor` checks exact
publication identity, including separate trees with the same generation. A
result cannot supply local rows to a different transition result. Issued/served query work, hierarchy
visits and remote logical payload bytes are reported separately. Payload bytes
exclude loopback, transport headers and control metadata. Count discovery is
O(P) per phase; broad query/output size and service skew remain explicit costs.

`VisitIntersectingRanks` and `VisitOwnedLeaves` are synchronous, noncollective
raw queries for a caller-supplied closed-node predicate. The first uses the
existing rank-cut directory and emits candidate ranks once in increasing order;
the second emits owned row indices once in SFC order. Both retain their source
publication through callbacks, propagate callback failures, and allocate no
global leaf list. The caller must return false only when the represented node
cannot intersect its query. A true result means possible intersection, not
permission to accept every descendant.

These queries share the existing hierarchy traversal. A predicate query never
uses the box-containment shortcut to emit a whole span: its leaves are tested
individually, while rejected ancestors prune actual stored spans. Thus an
oblique surface whose AABB fills the root can prune against exact surface/box
tests without enumerating all finest addresses or returning a global volume
candidate list. `TreePredicateQueryCounters` separates routing/local node
visits, predicate calls and rank/leaf emissions. The predicate's own geometric
cost and possible rank fanout remain explicit; this is not a constant-cost
surface-search guarantee. Callbacks perform no communication. Any later facet
routing, bounded receive buffers, distributed sign reduction and wall-support
publication belong to a prepared consumer, not these raw query operations.

## Prepared topology and distribution changes

`RefineOwned` splits each selected leaf once. `CoarsenOwned` sends eligible
children to the owner of the parent's first curve code. A parent is created
only when all immediate siblings agree, including siblings owned by other
ranks. Incomplete families stay unchanged. Returned `TreeCellProvenance`
retains the source publication and lists one source for retention/refinement,
or all children for coarsening. The caller supplies numerical prolongation,
restriction and any additional size/BC/stencil eligibility.

`Balance(BalanceMode, ...)` refines coarse neighbors until an all-rank 2:1
convergence test passes. `Face` constrains face contacts, `FaceEdge` also
constrains edge contacts in 3D, and `Full` includes corners. In 2D `FaceEdge`
and `Full` have the same contact relation (faces and vertices). The overload
without a mode preserves the `Face` default. `IsBalanced` collectively checks
the selected relation. `BoundaryLeafNeighbors` returns unique incident leaves
up to that contact codimension; source queries may be virtual parents, whose
contained descendants are excluded. It uses closed surface queries, without
searching a virtual parent's entire interior.

For actual leaves, balance and validation use a directed point probe per
eligible direction. For a leaf with half-open bounds `[a,b)`, each axis uses
`a-1`, `a` or `b` for a negative, tangential or positive direction. Periodic
exits wrap modulo the root extent. A coarser neighbor contains the entire
overlapping fine interval on each tangent by dyadic alignment. The finer
leaf therefore finds the pair, even across a large level jump. Each contacting
axis must match the target boundary exactly, which excludes diagonal probes
inside a coarse face. Equal-level pairs use the positive first contacting
axis. Both incidences retain their own oriented side, including self-periods.

Each round has at most 4 or 8 probes per leaf in 2D and 6, 18 or 26 in 3D.
Routing costs O(dH + log P) per probe and predecessor lookup costs
O(log(1 + N_local)) per served point. Receiver credits cap simultaneous
pending and incoming remote rows at `probeBudget` each (default 65,536).
Count served work and collective rounds separately under skew. A level jump
above one sets a coarse-owner flag immediately. Only admissible face pairs
need reverse replies when a caller requests `LeafFaceContacts`. The optional
output is replaced on convergence and holds at most 2 or 4 patches per side.

The explicit round cap rejects an incomplete repair. This implementation
scans all local leaves/boundary incidences per round; charge that O(N_local)
scan as well as closure and remote service work. A stronger contact mode
does not promise a strict changed-only cost or a physical-radius size bound.
Within a complete Cartesian root, face 2:1 gives a direct edge-contact span
of at most two levels in 3D; selecting `FaceEdge` reduces it to one.

Initialization may enable redistribution between balance rounds. This uses
unit leaf weights and reports its migration payload separately from geometry
queries. Incremental/solver callers retain placement by default and decide
their final weighted distribution through the higher update policy.

`WeightedCuts` takes positive finite indivisible leaf weights, gathers rank
totals and resolves cuts at actual leaf edges through reductions. The default
`CutRule::FirstCrossing` chooses the first prefix at or above each target.
`CutRule::NearestPrefix` chooses the closer of the two surrounding prefixes,
breaking midpoint ties toward the earlier edge. The nonempty rank owning
the target in its half-open weight interval resolves both edges locally.
Repeated cuts represent empty ranks. With exact prefix sums, each nearest
cut misses its target by at most half the largest weight. Consequently a
rank's work differs from the mean by at most one largest weight. Floating
accumulation and quantization require checking the actual placement.
`Repartition`
rejects cuts that split a leaf, migrates keys through Runtime and optionally
returns the exact old-to-new `RowTransferPlan`. Companion Arrays can reuse that
route and retain their physical layouts. A heavy indivisible leaf can prevent
a desired load target; policy must check the achieved balance independently.
No-op changes retain the old publication and Array identity.

All methods prepare a new immutable result; they do not mutate a Cartesian
mesh or solver fields. The higher coordinator decides when the whole mesh,
fields and interface plans are ready to publish. Collective preflight protects
local preparation rejection; transport failures retain Runtime's fail-fast
contract. The tests include np1/2/4/8, rank-asymmetric bad input, empty ranks,
independent lattice oracles, cross-rank families and stride-preserving fields.
