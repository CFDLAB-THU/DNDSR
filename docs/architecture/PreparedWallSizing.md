# Prepared wall sizing and adaptation refresh

`Geom/Cartesian/PreparedWallSizing.hpp` turns distributed selected boundary
facets into conservative wall-proximity size caps. It is independent of CFV,
Cauchy and the overset controller. The existing `PrepareSizeUpdate` and
`InitializeTree` loops consume it through a preparation hook; there is no
second refinement or coarsening controller.

```cpp
auto wall = Cartesian::PreparedWallSizing<dim>::Prepare(
    boundary, context, bodyRules, wallSettings);
std::optional<Cartesian::SizeEvaluation<dim>> finalSize;
auto tree = Cartesian::InitializeTree<dim>(
    context, height, ordering, root, backgroundAndAnalyticField, version,
    adaptationSettings, &counters, wall.Preparation(), &finalSize);
finalSize->ValidateFor(tree, root, version);
```

The boundary source must be a distributed `BoundaryGeometry` publication on
the same ordered rank set. Every selected rule names a body in that source and
provides a positive size cap and a nonnegative physical distance band. Bodies
without rules do not influence sizing. Small rule descriptions agree exactly
across ranks. Rule order does not affect the mathematical minimum.

## Whole-box envelope

For a body with cap `c` and band `b`, the intended pointwise request is at most
`c` within distance `b` of its selected surface, and the independent base
field elsewhere. A rule refines geometry; it does not declare a solid body,
classify fluid, or create a hole.

For a query box `B`, test represented boundary facets against `B` expanded
outward by `b + facetRepresentationError`. The sum and expansion are outward
rounded. Euclidean distance at most `b` implies contact with this expanded
box, so no such point can be omitted. Axis-aligned expansion may also admit
diagonal false contacts: conservative extra refinement is intentional. At
zero band the rule is a closed surface-contact cap, including tangencies.

Starting from the base envelope `[lower, upper]`, each admitted cap replaces
`lower` by `min(lower, c)`. The base `upper` remains a valid upper bound; the
adapter does not assert that a partially contacted box lies wholly within the
distance band. This can leave a wide but valid interval. Multiple bodies and
the independent analytic field compose through the same minimum.

Relations refer to represented facets. A supplied discrepancy bounds the
proximity uncertainty used here; it does not prove that source and represented
closed surfaces have the same topology. Unlike solid classification, sizing
does not need an interior/exterior topology claim. Physical-solid preparation
and its representation assumptions remain separate.

## Preparation boundary in the existing loop

`SizePreparation<dim>` receives the current immutable tree/root, a phase, the
deduplicated rank-local keys that will be evaluated, the base field and its
mathematical version. It is a matching collective and coordinates its own
internal errors through the tree communication context. It runs **outside**
`LocalStage`; its returned `SizeField` is pure local and may not enter MPI.
The adapter validates every requested base envelope before publishing support.

The phases are:

1. `CandidateParents`: actual parents of eligible local leaves, deduplicated
   before local size evaluation. Every sibling still contributes its ordinary
   admission vote, including cross-rank families.
2. `Leaves`: the local leaf keys selected by the ordinary full/dirty scan.
3. `FinalLeaves`: every owned leaf after final balance and any redistribution.
   The loop checks that its side satisfies the final lower size bound.

Each changed tree/ownership publication gets fresh requested support. The hook
presence and phase controls agree collectively, including ranks with no keys.
Analytic-only callers keep their direct local path with unchanged signatures
through trailing default arguments. Initialization forwards the same hook to
the existing update loop.

An optional final `SizeEvaluation` retains the immutable final tree, root,
provider version and field. `ValidateFor` rejects another publication, root or
version. Final output and counters replace caller values only after the whole
operation succeeds. A failed refresh or infeasible depth/floor leaves the old
input tree, final evaluation and counters intact. The prepared field rejects
unknown query boxes; it never treats missing local surface records as absence
of a wall.

## Complete parent support and rotated roots

The shared `BoundaryTreeContacts` pass uses exact facet/box contacts with raw
`VisitIntersectingRanks` and `VisitOwnedLeaves` traversal. The source caches
only its owned exact facets. Receivers consume credited facet packets and
immediately reduce contacts into requested key entries; no remote surface
replica or global leaf table is retained.

For leaf queries the predicate uses the node's outward world AABB. For parent
queries it uses `parent(node)` and falls back to the root for a root node.
An ancestor-parent box contains each descendant's queried parent box, so
traversal pruning is conservative. Consequently a sibling owner receives a
parent contact even when the facet crosses another sibling. Duplicate emitted
parents reduce into one requested envelope. Parent support is never inferred
from local child contacts or sampled centers.

The pass starts from the full logical root. Rotated affine cells lie inside
their world AABBs; those boxes can have overhanging corners. Clipping traversal
to only a facet's logical preimage can incorrectly discard such admitted
contacts. The world-box policy preserves them and may widen refinement near
rotated boundaries.

Initial construction and `PreparedCartesianWall` use
[WallContactBatch](../../src/Geom/Cartesian/WallContactBatch.cpp) for
current leaves across memberships. The independent adaptation API retains
its candidate-parent traversal. Both use the closed contact predicate and
per-receiver limits. Adaptation does not build a Cartesian face mesh or run
sign/nearest queries every round. The final mesh's solid and face data are prepared afterward
with [prepared wall certificates](PreparedCartesianWall.md).

## Cost and diagnostics

The reusable exact cache requires O(local owned boundary facets). A refresh
scans local leaves once to admit leaf or parent keys and retains O(requested
local keys) envelopes. Map construction/lookups have logarithmic local-key
cost. There is O(P) request-directory metadata and O(P + K) routing scratch,
where K bounds both sender pending facets and total received facets per round.
Received geometry is released after its round. No constant bound is claimed
for facet/rank fanout, contacted leaves, predicate traversal or exact arithmetic.

`WallSizingCounters` reports requested keys, local leaves scanned, capped keys,
routed/served facets, rounds and credit peaks, exact predicates and actual-tree
visits. Parent queries may emit the same parent for several owned children;
traversal counters count that work, while `requestedKeys` and `cappedKeys` count
deduplicated keys. `rankRequestMetadataBytes` counts the gathered one-count-per-
rank directory, including the local record. Facet byte counts are logical
application payloads, and the ordinary route metadata counter is separate.
These counts are not complete MPI wire traffic or process RSS.

The size-update counters additionally report preparation batches and requested
keys accumulated across rounds. A custom hook may retain or reduce per-refresh
wall counters when needed. Maximum depth and minimum side remain hard
admission constraints: an unattainable cap rejects the candidate rather than
silently accepting an unresolved size request. Thin physical solids and
exposed-union wall labels remain separate wall-preparation questions.
