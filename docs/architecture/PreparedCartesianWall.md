# Prepared Cartesian wall certificates

`Geom/Cartesian/PreparedCartesianWall.hpp` adapts an immutable
`CartesianCellSpace` and [prepared distributed boundary queries](PreparedBoundaryQueries.md)
to the existing `CartesianSolidMask` certificate interface. It prepares owned
cell/probe classifications and face-zone lookups. It does not publish a second
mask, construct an adaptation controller, or add numerical orchestration.

```cpp
auto boundary = PreparedBoundaryQueries::Prepare(imported, context);
auto support = Cartesian::PreparedCartesianWall<dim>::Prepare(
    cells, boundary, bodyZones, guard.requiredFluidProbes, settings);
auto mask = Cartesian::CartesianSolidMask<dim>::Prepare(
    cells, support.Certificates(), guard);
```

Preparation is a matching CPU collective, including ranks with no owned leaves
or boundary facets. Each wall and its tree have the same ordered rank
membership. `CartesianWallBatch::Build` accepts different memberships
across slots. A body
zone map is required for every selected body. Stable imported BC labels, or
section labels when no BC label exists, map to positive downstream zones;
unmapped patches explicitly use that body's default zone.

## Complete contact support and classification

Owned Line2/Tri3 boundary representations are streamed to candidate tree ranks.
The source uses `VisitIntersectingRanks`; receivers use `VisitOwnedLeaves`.
Both prune through the exact P1 closed facet/box predicate. They traverse actual
tree spans and their ancestors, never a finest-level raster. Coarse facets may
cross arbitrarily many finer leaves; facet size need not match BG size.

Each leaf certificate concerns the outward **world AABB** returned by
`RootQueryGeometry::CellBounds`. A rotated affine cell lies inside that box.
Therefore the result is conservative for the cell, but the forcing band can be
wider than a test against the affine cell itself. Routing starts with the full
logical root and exact-tests world-node boxes. Using only the logical preimage
of a facet AABB could miss an explicitly admitted contact in the overhanging
corner of a rotated world AABB.

For a facet with source discrepancy delta, contact is tested against the leaf
box expanded outward by delta. The record retains whether nominal contact also
holds, and the maximum padding among its contributing facets. A mere broad
phase AABB overlap never creates the certificate used for bounded nearest
search; the represented facet must actually contact the explicit test box.

For each body, the adapter builds connected components of **owned clear
leaves** through material-space conforming face adjacency. Periodic seam edges
are excluded: numerical periodicity does not certify that a supplied body is
periodic. This may create more local components but still classifies every
owned key. One exact cell center
per local component is classified by the distributed parity service. No
distributed component-label convergence is needed: a partition boundary merely
creates more representatives. Any two adjacent clear closed boxes intersect,
and their connected union avoids the body's boundary. Its parity is therefore
constant. An inside representative certifies the entire component, not just
the sampled centers. An unexpected boundary representative rejects preparation.

Nothing assumes root-boundary cells are exterior. Bodies may cross or surround
the root. Even–odd membership within one body preserves disconnected components
and cavities; results for distinct bodies remain separate. Overlapping body
interiors are supported by the cell-classification contract. The existing mask
still selects any whole-body inside certificate ahead of uncertain cells and
uses its established deterministic body ordering.

Declared fluid probes receive exact point parity queries. With nonzero source
discrepancy, a bounded nearest query within the body's maximum discrepancy adds
conservative probe uncertainty. The resulting callbacks cover only the
prepared owned-cell boxes and probe points. Unknown support rejects; lack of
local facets never implies exterior. The mask can independently certify a query
outside the declared global body support without invoking the callback.

## Bounded face support and patch semantics

Every integration face of a contact leaf is prepared for each contact body.
This intentionally includes extra faces, so face-zone support exists before the
mask performs its own ordinary owned-to-ghost metadata exchange.

For an ordinary material-space active–hole interface assigned to body b, the
hole box is wholly
inside b. Its adjacent active box cannot be clear and outside b, because the
two boxes intersect and their connected clear union would have constant parity.
It therefore has a b-contact record. If x is the exact face center and a
represented facet intersects the record's explicit box E, then x belongs to E
and `distance(x, selected surface b) <= diameter(E)`. Here E is the nominal box
or the explicitly error-expanded box, as recorded. `QueryBox::DiameterUpper`
provides an outward radius. `NearestWithin` supplies the exact nearest witness;
a miss inside this certified radius rejects preparation. Extreme coordinates
whose squared-distance interval overflows may lack a finite supported radius.

At a periodic seam, the adjacent material boxes need not intersect. The body
and zone resolver belong to the inactive neighbor, so the resolver query uses
`IntegrationFaceKeyInParent` for that body's material parent. Physical FV BC
samples still use the active parent's frame. Exact lattice face keys avoid a
rounded world-coordinate translation in either geometric query.

A seam's inactive neighbor may be remote or wholly inside a body, with no
contact record on the active owner. The same nearest-query batch therefore
also prepares each local seam's two material-frame face keys for candidate
selected bodies whose support bounds intersect the face center. The diameter
of the union of body support and the exact center enclosure bounds the search
radius. These queries use the existing distributed credits; they do not create
translated body geometry or add an operator phase. Keys include body identity,
exact center and face bounds. An absent witness or unknown support still fails;
constant default zones must not conceal a missing nonconstant patch resolver.

The selected patch is the nearest **represented selected-body surface**, using
the boundary service's exact distance and stable label/primitive tie ordering.
This is a deliberately partial physical-wall contract:

- It does not certify that the selected patch is exposed on the union of bodies.
- Overlapping bodies may hide a selected surface inside another solid. Even
  interior-disjoint touching bodies can share an internal union interface.
- No separated-body restriction is silently imposed. Cell classifications and
  the selected-surface labels remain available, while
  `CertifiesExposedUnionPatches()` explicitly returns false.

An exposed-union consumer/filter and its acceptance tests remain required for a
general physical-union patch contract. This adapter does not satisfy that gate.

## Representation and unresolved geometry

Inside/outside relations refer to valid closed, non-self-intersecting represented
boundaries. Quad4 ingress provides explicit triangular approximations and
source discrepancies. Expanding the uncertainty band does not by itself prove
that arbitrary source and represented surfaces have the same topology. A
source-surface correctness claim additionally needs the appropriate continuous
representation/topology correspondence. Source discrepancy is retained as
uncertainty; it is not silently folded into a represented distance or discarded.

Nominal crossing and error-band cells stay active under the existing mask's
`ForcingBand` rule. Whole certified inside cells become holes. The adapter's
global per-body summaries count inside and contact leaves.
`HasUnresolvedInterior()` identifies contact with no certified interior leaf;
it is a diagnostic, not proof of a thin body, since a merely tangent or
root-exterior body can have the same counts. A caller requiring a resolved hard
wall must decide whether to refine or reject that case. No center-sample hole
fill is used to manufacture an interior. General sub-grid feature detection and
wall-driven adaptive refresh remain separate work.

## Ownership, publication and cost

The adapter retains source/query owners and the exact target mesh publication.
`ValidateFor` rejects another source or target publication. Certificates carry
`preparedGeometry`, which the existing mask checks before consuming a cache;
analytic providers leave that optional field empty. Retained callback owners
keep their query support alive after the caller releases the adapter. Cached
callbacks perform local lookups only, with no MPI or geometric searches.

`InsideBodies()` and `Contacts()` are frozen ragged Runtime arrays. Their first
rows follow owned leaf order, followed by declared fluid probes in input order.
Multiple bodies per row are supported. Face labels use prepared exact-center
and bounds keys; unknown face support rejects. Masks, halo rows, guard checks,
device placement and physical active-face publication remain owned by
`CartesianSolidMask`.

Facet routing reuses the same `Setup::AllocateReceiverCredits` protocol as the
boundary point service. At most K facet packets are pending per sender and at
most K are received per round, even for all-to-one placement. Received geometry
is consumed immediately into reduced leaf/body contacts; there is no retained
remote surface replica or global leaf list. Local exact contact preparation is
additional O(owned facets) storage alongside the reused boundary query index.
The contact traversal is shared with [prepared wall sizing](PreparedWallSizing.md).
Its gathered rank request directory requires O(P) metadata and is reported by
`rankRequestMetadataBytes`, including the local rank's entry. This is separate
from logical facet payload bytes and per-route count metadata.

Classification scans O(B N_r) local leaves and their bounded face incidences,
processing one body at a time. Retained storage is proportional to local mesh
and boundary data, sparse inside/contact body incidences, prepared contact-face
queries, and the boundary service's O(P B) metadata. Periodic support adds up to
two face queries per local seam and candidate selected body, before deduplication
with contact-face queries. Its candidate work/storage is O(B S_r) for S_r local
seam faces in the worst case, not constant independently of body count. These sparse incidences can
themselves become O(B N_r) with many overlapping bodies. No constant body-density
assumption is hidden. Per-round communication scratch is credited; rank fanout,
candidate predicates and exact arithmetic work are not automatically constant.

Counters expose routed/served facets, credit rounds and peaks, actual-tree
visits, exact contact tests, body/leaf scans, local components, inside/contact
incidences, overlapping-inside and multiple-contact counts, prepared face count,
and the parity/nearest service counters. Face/probe nearest work is combined in
the nearest counter. Payload byte counters are logical application bytes, not
all MPI wire overhead or process RSS.

The maintained MPI test covers both SFCs and dimensions, independent box
classification and patch oracles, rotated AABBs, roots enclosed/crossed by
bodies, cavities, overlapping bodies, height-31 sparse trees, coarse facets,
empty/dislocated ranks, one-facet budgets, probes, stale/unknown support,
callback retention and warped representation bands. These tests do not replace
the open exposed-union, adaptation-refresh or numerical wall acceptance gates.

Periodic resolver coverage additionally requires a nonconstant labeled-body
witness across a seam, including a remote wholly interior inactive neighbor.
Material-frame classifier coverage and active-frame numerical BC evaluation
must be checked separately.
