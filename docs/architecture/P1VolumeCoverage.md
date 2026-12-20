# Coverage of original P1 volume patches

`Geom/Elements/Geometry/P1VolumeCoverage.hpp` prepares owning Tet4, Hex8,
Prism6 and Pyramid5 geometry and certifies a closed three-dimensional box
inside a supplied union. Mapped cells retain their original geometry; boundary
triangles are query enclosures only. TreeOverset composes this local primitive
with distributed incidence and fixed-motion contracts. Computing a general
mapped clipped-volume measure remains a separate operation.

## Preparation and exact face identity

Tet4 uses the existing exact simplex validation. Other types require the
[whole-map regularity certificate](MappedP1Geometry.md): positive orientation,
global injectivity and a controlled inverse. Invalid/uncertified cells cannot
participate in a positive coverage result. P2 remains rejected at the borrowed
P1-view boundary.

Extract faces from the Elements registry, orient their node cycles outward in
the reference cell, then apply the exact rigid pose. Canonicalization compares
all cyclic rotations and reversals of the complete exact physical node strings.
It records orientation separately. Triangles and quadrilaterals are different
keys. A quadrilateral key preserves its cycle: merely sorting four nodes would
incorrectly identify different bilinear patches. No rounded coordinate or hash
collision can establish equality.

Equal keys with opposite orientation cancel as **original surfaces**. Their
approximation levels may differ, because approximated facets are not being
matched or made into physical faces. A nonzero residual multiplicity retains
that original face. Same-orientation duplicates do not cancel. Duplicate or
overlapping valid cells do not invalidate a positive result, although extra
uncancelled internal surfaces can make this sufficient test inconclusive.

Each curved bilinear face owns a certified triangle approximation with
pointwise deviation delta. Triangular faces have delta=0. A planar strictly
convex Quad4 uses its exact polygon center fan with zero set-enclosure error,
even if the bilinear parameterization has nonzero pointwise fan deviation.
The query needs a set enclosure, so subdividing that exact planar image would
do unnecessary work. Face subdivision, total
triangles per cell and cells per query have explicit caps; an exhausted cap
returns uncertainty rather than a partial admitted boundary. No mesh IDs,
global entity arrays, distributed search or volume BVH are introduced here.
Each face stores unique exact vertices and compact triangle indices. Preparation
and triangle/vertex counts are explicit; a clipping query copies only its
current triangle. Shared input/approximation lifetimes need not be retained.

## Box certificate

The query box B must have positive width in all three coordinates.

1. Cancel paired original faces in the finite supplied patch.
2. Prove B misses every residual original face. First use its outward nodal
   box, which contains the original face. Otherwise clip each approximating
   triangle against `Pad_infinity(B,delta)` with exact rational predicates.
   Any closed contact remains uncertain, including zero-area contact.
3. Find a certified point in a supplied cell, strictly inside B. The first
   probe is the exact box center; at most eight more use quarter/three-quarter
   coordinates. Existing simplex or contraction-certified mapped inverses
   supply the witness. Unresolved queries never supply a value or certificate.

Every original face point is within Euclidean distance delta of its paired
triangle point, hence within infinity distance delta. The triangle exclusion
therefore excludes the true original face. A Hausdorff estimate alone is not
being treated as an inner volume: cancellation and the positive witness are
also necessary.

## Why this implies union coverage

Let C_i be the compact, positively oriented cell images. Away from their
boundaries, the normalized Gauss flux over their oriented boundary sum is

`N(q) = sum_i 1_(interior C_i)(q)`.

This is the integer winding count supplied by the divergence theorem. Exact
opposite face pairs make zero contribution and can be removed from the boundary
sum. The residual flux is continuous wherever its remaining surfaces are
absent. The exclusion step makes it continuous on B. On the dense subset of B
away from all cell faces, it is a nonnegative integer; by continuity and
connectedness, it is the same integer throughout B.

A contained witness in the interior of B makes that integer positive. Even if
the witness lies on a cell boundary, nearby cell-interior points remain inside
B and avoid the finite collection of faces. Thus all generic points of B
belong to at least one cell. The finite union of compact cells is closed, so
the same holds for every point of the closed box.

The hypotheses matter: each input must be an embedded, positively oriented
volume with the complete registered boundary; face pairing must identify the
same original surface with opposite orientation; residual-face exclusion and
the witness must be certified. Floating winding-number evaluation, corner-only
Jacobian checks, approximate-face cancellation and small Newton residuals are
not used to discharge these hypotheses. This is an algebraic/geometric
argument with executable regressions, not a Lean proof of the implementation.

Unlike eroding each cell independently, this construction permits B to cross
a shared curved face. That interior face disappears from the original boundary
sum before any approximation error is applied.

## Motion, cost and limits

A motion caller requests coverage of its already padded box
`Pad(B, overlap + inverse_motion_budget)`. The boundary delta is used only
inside the geometric exclusion test; a successful result covers the requested
box in the original union. It does not change the prescribed motion budget.
Distance-field interpolation error remains a separate contract for priority
and donor-field evaluation.

For n supplied cells, f original faces and t residual approximation triangles,
the query uses O(f log f) face-key comparisons, at most O(t) constant-arity
triangle/box clips and at most 9n bounded inverse queries. Preparation is reused
per unique cell; patch scratch is O(f), and clipping keeps one polygon at a
time. Exact-coordinate key length and rational bit complexity are separate
costs. Per-cell subdivision caps and local incidence assumptions are required
to treat these costs as bounded support work. No operation enumerates the
BG tree's finest logical level.

A missing witness, unresolved boundary, cap or invalid cell never returns
`Covered`. Empty or wholly outer-box-disjoint input returns `Outside`. Other
unresolved queries remain `Uncertain`; they need not prove noncoverage.
Planar contacts and nonmatching shared-face subdivisions can also be
inconclusive. Mapped donor routing rejects unresolved point classification.
Clipped-measure brackets remain subsequent work.

`ExcludeBox` first uses certified bounds and a genuine contained center, then
the bounded mapped chart exclusion in the material frame. It can return
`Outside`, certified contact, or `Uncertain`. Reservation keeps every uncertain
candidate. This outer contact search is not a positive hole certificate.
