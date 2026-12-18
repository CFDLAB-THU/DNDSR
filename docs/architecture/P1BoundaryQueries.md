# Exact P1 boundary rays and nearest witnesses

`Geom/Elements/Geometry/P1BoundaryQueries.hpp` supplies owned, immutable
`PreparedBoundarySimplex` objects for represented Line2 and Tri3 geometry.
Preparation copies coordinates into the same exact rational backend used by
the [P1 geometry queries](P1GeometryQueries.md). Later source-buffer changes do
not change the prepared primitive. Element dispatch uses the existing Elements
registry through `BoundaryGeometryQueryTraits`. Unsupported shapes, P2,
nonfinite input and degenerate simplices reject; a Quad4 must first use the
declared boundary representation rather than an implicit triangulation here.

These are local CPU primitives. They do not classify a distributed body,
establish that a selected wall is closed, decide nesting semantics, or supply
complete geometric support. The [prepared distributed service](PreparedBoundaryQueries.md)
owns query support and body parity contracts. No solver, overset controller or
mask publication is introduced.

## Deterministic ray contributions

`RayParity(point, dimension, axis)` returns two separate facts:

- `originOnSurface` is exact containment of the original query point in the
  closed simplex. When true, `crosses` is false and a closed-body consumer must
  handle the boundary point explicitly.
- Otherwise `crosses` indicates one intersection of the positive coordinate
  ray with a formally perturbed transverse origin.

Line2 parity requires dimension two and both source geometry and query in the
XY plane. Tri3 parity requires dimension three. The selected axis is less than
the dimension and must agree across every primitive in a parity reduction.
Both ordinary binary coordinates and retained exact `GeometryPoint` queries
are accepted; rational face centers are not rounded for a query.

For a 2D ray, add positive infinitesimal epsilon to the other coordinate.
For a 3D ray along axis a, add epsilon to coordinate `(a+1)%3` and epsilon
squared to coordinate `(a+2)%3`. This is a formal arithmetic rule, not a small
floating displacement. Linear projected-edge predicates and the ray parameter
become polynomials of degree at most two in epsilon. Their signs are the first
nonzero exact coefficients. Shared projected edges and vertices consequently
have deterministic ownership independent of primitive visitation order or
normal reversal. Parallel primitives contribute zero after the explicit
origin-contact check.

For a point away from a finite closed represented boundary, a sufficiently
small formal perturbation remains in the same complementary region. XOR of
all contributions therefore gives even–odd membership for that boundary.
This statement requires complete support and valid closed geometry. It is not
an assertion that arbitrary open or self-intersecting inputs define a solid.
For a selected body containing nested components, choosing even–odd membership
preserves cavities; choosing a union of separate body interiors is a separate
consumer decision. Neither depends on the supplied normal orientation.

## Closest points and ties

`ClosestPoint` works on Line2 embedded anywhere in 3D and on spatial Tri3.
The triangle's unconstrained planar projection is accepted only when its exact
barycentric coordinates are nonnegative. Otherwise all closed edges are
tested with clamped segment parameters. Thus vertices and edges remain valid
nearest witnesses; this differs from normal projection followed by rejection
outside the reference element.

`BoundaryClosestWitness` owns the exact nearest point and squared distance.
It exposes an exact `GeometryPoint`, outward distance intervals, barycentric
intervals and the dimension of the closest feature. Square-root or squared
distance intervals may be broad or unbounded above for extreme representable
coordinates, while the retained exact comparison remains available.
`CompareDistance` returns -1, 0 or +1 from the exact squared distances. It does
not infer equality from overlapping numerical intervals. Exact equality leaves
the deterministic body/patch/primitive ID tie-break to the consumer. Witnesses
from different query points may also be compared; query association is the
consumer's responsibility.

`WithinDistance(radius)` performs an exact closed-radius comparison against a
finite nonnegative binary radius. It avoids inferring radius membership from
overlapping outward intervals; radius zero retains exact surface contact.

Every result refers to the represented simplex. The boundary importer's
source-to-representation discrepancy, such as a warped Quad4 fan error, is
separate and is neither added nor discarded by these primitives.

## Inclusive candidate boxes

`BoundingBoxTree::QueryBox` visits every stored box intersecting the closed
query box. Native and CGAL implementations use inclusive coordinate
comparisons; zero-width query boxes, face/edge/vertex contact and duplicate
primitive boxes are supported. Each input ordinal is visited at most once.
Traversal order is unspecified, and the index remains retained through the
callback even if the caller replaces its handle. Callback exceptions propagate.

A certified consumer supplies outward-enclosing boxes and exact-tests the
returned candidates. The existing `Query(point, gap)` retains its own floating
squared-gap contract; it is not silently promoted into an exact nearest-point
or ray-exclusion test. Query preparation and exact narrow-phase cost remain
visible to the consumer. No distributed hierarchy or global surface replica is
created by either candidate API.

## Validation scope

The maintained `test_P1BoundaryQueries.cpp` checks analytic polygon/polyhedron
membership, concavity, disconnected and nested surfaces, normal reversal,
alternative face triangulations, all ray axes, shared-edge/vertex degeneracies,
exact rational queries and translated/tiny coordinates. Nearest-point checks
cover face/edge/vertex minima and exact comparisons where exported intervals
overlap. Candidate checks compare both local backends with an independent
inclusive-box loop, including touching and degenerate boxes, invalid input,
callback failure and retained lifetime. Distributed support completeness,
whole-cell solid certificates, wall-zone selection and numerical wall behavior
require their separate consumer tests.
