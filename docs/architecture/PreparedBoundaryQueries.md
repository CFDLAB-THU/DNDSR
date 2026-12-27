# Prepared distributed boundary queries

`Geom/Boundary/PreparedBoundaryQueries.hpp` prepares an immutable CPU query
owner from `BoundaryGeometry`. It supplies matching collective
`ClassifyPoints` and `NearestWithin` operations independently of a Cartesian
mesh, adaptation, solid masks or numerical orchestration. It reuses the
[exact boundary primitives](P1BoundaryQueries.md) and Runtime sparse row and
payload transfers. There is no second MPI transport implementation.

## Ownership and semantics

Preparation accepts only distributed owned rows. Serial or replicated imports
are rejected even at one rank. An explicit common `CommunicationContext`
allows that rejection to be collective; the distributed source communicator
must have the same rank set and ordering. A fresh context isolates subsequent
query protocols. The source's immutable publication and distributed context
remain retained. `ValidateFor` rejects another local publication, including a
second import of the same file. All ranks must select the same collective
source publication: agreement of dimension, body summaries and global row
count cannot detect arbitrary mixing of independent imports with equal
summaries.

`PrepareBatch` accepts a common slot list with absent entries on nonmembers.
It agrees membership, policy and body inventory before creating isolated
query contexts. Each member posts one rank-major directory row containing
its owned count and body bounds. The coordinator joins after all local
posts. Single-source preparation uses the same procedure with one slot.

Only selected owned Line2/Tri3 simplices are prepared and indexed locally.
Original labels, source rows and representation errors remain in the source
arrays. P2 is refused by boundary ingress and primitive preparation. Quad4
ingress supplies declared triangular pieces; the service queries those pieces
and returns the winning piece's separate source-to-representation error.
No source discrepancy is silently added to the represented distance.

`ClassifyPoints` returns `Outside`, `Inside` or exact `Boundary` contact for
one selected body per query. It uses even–odd parity within the body, including
disconnected and nested components, independently of component orientation.
Valid closed, non-self-intersecting represented surfaces are assumed. A union
of distinct body interiors belongs to a consumer; this service does not infer
that union or certify global self-intersection. Two-dimensional queries and
surfaces lie in the XY plane. Every query selects one ray axis, used unchanged
by all contributing ranks.

`NearestWithin` returns the exact clamped nearest represented witness within a
closed finite nonnegative radius, or an empty optional. Exact squared-distance
comparison decides both the radius boundary and ties, even when exported
intervals overlap. Equal distances choose lexicographic
`(BC label, primitive ID, piece)`; the section label substitutes for absent BC
labels. Rank order and BVH traversal do not decide ties. The result includes
owner rank and source row as provenance, and stable primitive identity for
cross-partition comparisons. This is the nearest **selected represented
surface**, not the exposed physical boundary of a union of overlapping or
nested bodies. A future union-boundary policy must qualify or filter witnesses.

## Complete candidate support

Preparation retains the local facet index and rank/body bounding boxes, never
a full remote surface replica. Candidate tests are inclusive coordinate
comparisons on outward boxes. A parity request visits every rank whose selected
body bounds intersect the closed positive-axis ray segment up to that body's
global maximum. The exact point's outward box supplies transverse coordinates.
The formal infinitesimal edge/vertex rule is safe under this inclusive pruning:
every selected crossing lies in the closure of that ray. Points certified
outside the global body box immediately classify outside. No computational
root boundary participates, so an imported surface may cross or enclose a
future tree root.

Nearest queries use the exact point's outward box, expanded outward by the
requested radius. Every simplex with a witness within that radius intersects
this candidate box. Owners perform exact clamped nearest and
`WithinDistance(radius)` tests after local box pruning. Approximate box-gap
distances are never used to discard an exact radius equality.

## Receiver credits and bounded memory

Let `K = maximumRequestsPerRound`, `E = maximumPointBytes`, `P` be ranks,
`B` selected bodies, `F_r` owned facets and `Q_r` local queries. Each round:

1. A rank lazily fills at most K outgoing requests; it never materializes all
   query/rank pairs. Peer proposals contain counts only.
2. Each receiver grants at most K requests in total, with a rotating first
   source rank. Senders retain ungranted packets for later rounds.
3. Granted request headers, radii and capped canonical exact-point encodings
   travel through one sparse Runtime route. An owner receives at most K.
4. Owners return parity contributions or nearest winning row references.
   In the same reply each owner includes the identity, coordinates and error
   for each distinct winning primitive once per requesting peer.
5. Requesters resolve references in issue order and compare exact witnesses.
   No additional geometry exchange is needed.

`BoundaryQueryBatch::Run` issues the ready parity and nearest lists for
all sources together. A rank shares the largest local K across all its
lists and also enforces each list's own cap. Retained packets count before
refilling. Grants share a separate receive window of the same size. Rotate
the first list and first peer so a list can advance even when there are
more lists than credits. Idle ranks still serve their own memberships.
For different point limits use the largest E on this rank. Count metadata
scales with the sum of participating peer counts. The bound on point
payload is O(max K × max E) for each direction, up to fixed protocol copies.

Keeping geometry in the credited reply is essential. Each owner can serve at most one unique winner per
request it just accepted; thus its geometry-send row list is also at most K.
Delaying winner fetches across rounds would lose this bound. Input and output
queries stay local. Retained storage is O(F_r + Q_r + P B), plus source label
metadata and exact-arithmetic storage. Per-round scratch is O(P + K E), up to
fixed protocol copies and bounded exact-arithmetic temporaries. A sender-only
cap would permit P K received rows and is not the implemented protocol.

The encoded point cap is checked before communication and parsing. It bounds
wire strings and per-round parsing input, not the caller's already-retained
exact objects, arbitrary rational arithmetic bit complexity, or the temporary
string needed to measure an over-cap input. Finite representable outward boxes
and radii are required. Calls on one owner must be serialized, with all ranks
participating even when their query list is empty. Recoverable collective
failure/retry follows the supplied context's enabled preflight policy; disabled
preflight retains Runtime's abort-on-local-rejection policy.

## Cost and counters

Preparation builds one local reusable index, O(F_r log F_r) in ordinary index
construction, and O(P B) metadata. Candidate-rank selection currently scans P
bounds per query; it does not promise logarithmic spatial rank lookup. Query
work depends on actual candidate rank requests, local BVH candidates, and exact
primitive tests. Parity rays may cross many ranks and many facets. Arbitrarily
large radius queries or dislocated ownership also remain expensive. Credits
bound memory, not fanout or geometric work; additional spatial regularity and
placement assumptions are needed for stronger cost estimates.

`BoundaryQueryCounters` records local query counts, collective rounds,
candidate-rank requests, served requests, local candidates, exact tests, winner
references and deduplicated winner fetches. Point and winner byte counters are
logical encoded/application payload bytes summed over remote peers, excluding
loopback, MPI envelopes and Runtime discovery internals. `controls` records
proposal/grant record traffic and `headers` records request/reply fields.
Shared route discovery costs are excluded from the per-list counters. They are not a measurement of all MPI wire bytes.

Peak counters bound pending packets, received packets, one outgoing or incoming
point payload buffer, fetched winner rows and served winner rows. The byte peak
is the maximum of either buffer's logical size, not the sum of simultaneous
copies or process RSS. The maintained MPI test checks these against K and K E,
including all-to-one ownership with K=1, empty/dislocated ranks, exact radius
equality and zero, misses, cavities, reversed winding, shared ray vertices and
edges, and collective failure followed by retry. No Cartesian mask/adaptation
consumer or end-to-end wall refinement acceptance is implied by these tests.
