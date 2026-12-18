# CPU P1 element predicates and cover certificates

Original Hex8/Prism6/Pyramid5 map regularity and outer enclosures have a
separate [mapped P1 preparation contract](MappedP1Geometry.md). A valid map
certificate alone does not enable its volume containment or cover adapter.

`Geom/Elements/Geometry/P1Queries.hpp` extends the existing Elements registry
through `GeometryQueryTraits<T>`. `P1GeometryView` borrows column-major `[3,node]`
coordinates; retain their owning mesh/read scope through use. It rejects every
P2 type, unknown types, incorrect arity and nonfinite coordinates. It never
converts a higher-order element into a first-order one.

For repeated point queries use `PreparedP1Point` in `P1VolumeCoverage.hpp`.
The registry's `preparation` field selects direct simplex, planar Quad4 or
mapped P1 predicates. `ValidateP1Geometry` checks the same admissibility
contract. `ClassifyPoint` supplies status and work counts, while `PointCell`
also supplies interpolation data for a contained point. Both take material
coordinates. The caller applies the inverse pose once. A failed mapped
certificate stays uncertain. Point preparation allocates no boundary mesh.
`PrepareP1Cover` prepares posed direct cells with a shared vertex cache or
a mapped volume with the declared boundary budget. Mixed patches can build
the additional Tet4 boundary data lazily.

All P1 registry types expose nodal convex bounds, shape-function reference
evaluation and Jacobian evaluation. Certified point/cell, cell/box and clipping
operations support `Line2`, `Tri3`, `Tet4` and planar strictly convex `Quad4`.
Warped `Quad4`, `Hex8`, `Prism6` and `Pyramid5` report `Unsupported` for these predicates; no
corner/center sampling is mistaken for a whole-cell geometry certificate.
Tetrahedra require positive orientation. Surface triangles support either
orientation in 3D, and degeneracy is tested exactly. Mesh aspect-ratio admission
is separate from nondegeneracy.

## Represented geometry and errors

Predicates and intersection constructions use Boost exact rational arithmetic
on the supplied binary floating-point coordinates. This establishes the result
for that represented geometry; it does not certify a different curved wall or
an ideal motion trajectory. Public measure and interpolation enclosures round
outward and compare their endpoints against the rational result. The predicate
translation unit explicitly disables fast-math reassociation/finite assumptions.

`DNDS_GEOM_EXACT_BACKEND=AUTO` uses GMP rational arithmetic when its headers
and library are available, otherwise the portable Boost C++ rational backend.
`GMP` requires that dependency; `CPP` selects the portable implementation
explicitly. Both use eager expressions, exact rational comparisons and checked
outward conversion. `ExactArithmeticBackend()` reports the compiled choice.
This choice changes arithmetic cost, not a tolerance or geometric predicate.

`AffineImageBounds` and `AffinePreimageBounds` enclose the actual affine map
represented by the coefficients. The latter computes an exact inverse and
rejects a singular matrix; approximate orthogonality is not a substitute.
`Diameter` encloses the maximum nodal distance and `NonnegativeSumUpper`
safely combines nonnegative geometric margins.

`CenteredBallBox` classifies an axis-aligned box against a centered ball with
exact nearest/farthest squared-distance comparisons. It supports dimensions
1–3 with zero unused coordinates, includes closed tangencies in `Covered`,
and distinguishes strict `Outside` from partial `Intersects`. The independent
[analytical region and sizing facility](AnalyticSizing.md) uses this primitive
for disk/sphere and capped-cylinder bounds.

`RigidCayleyPath` evaluates exact rational rigid poses and inverse donor-point
queries over a continuous path. It exposes outward geometry enclosures and a
uniform support-radius displacement bound. See the
[motion admission contract](TreeOverset.md#continuous-rigid-motion) for the
path definition and the forward/inverse bound. It does not infer motion from
unbounded endpoint interpolation or silently convert a rounded render mesh
into an exact geometric witness.

`RigidPose::At` caches one exact isometry. `Then` composes it without rewriting
material coordinates. `PosedGeometryView` borrows the original element and
retains that pose for point tests, clipping and union coverage. Both ordinary
world points and points expressed in another exact pose can be tested; the
second form avoids intermediate world-coordinate rounding at shared faces.
Canonical pose encodings contain the exact rational coefficients, permitting
distributed agreement without relying on a hash. Composition keeps a fixed
number of coefficients, but their bit lengths remain part of arithmetic cost.

`PreparedSimplex::Prepare` takes an owning exact snapshot of one supported P1 cell
and optional rigid pose. It caches validation, material/world coordinates,
material halfspaces, outward bounds, and the rigidly preserved measure for
supported volume cells. Copies share immutable data. Later changes to the
input coordinates do not change that snapshot; preparing a new geometry or
pose requires a new snapshot. Point, clipping and union queries reuse it
without revalidating or transforming the same nodes for each BG cell.
Query-specific clipped polytopes and mixed-pose halfspaces remain temporary
local scratch. Unsupported, degenerate and inverted statuses remain explicit.

Clipping skips a box plane only when the cached outward bounds prove that
the whole simplex satisfies that halfspace. A whole-contained cell reuses
its exact measure. Closed contacts and all unresolved exact tests are
preserved. Exact identity poses bypass transform arithmetic; an approximately
identity matrix does not qualify. These shortcuts change work, not geometric
admission or interpolation-error bounds.

`PointCell` distinguishes inside, boundary, outside, unsupported, degenerate
and inverted geometry. It returns approximate reference coordinates plus
outward enclosures for barycentric weights. For an embedded segment or
triangle, being slightly off its represented line/plane is outside, not an
implicit projection tolerance.

Planar Quad4 admission checks exact coplanarity and strictly consistent convex
corner turns, which also certify positive oriented Jacobian throughout its
bilinear reference square. The geometric image is exactly the convex polygon:
point/box and union operations do not replace it with a different wall. A
warped face returns `Unsupported`; a folded/concave or degenerate planar input
is rejected explicitly. Embedded planar quads work in any plane for point and
clip queries; 2D union coverage still requires the XY plane.

Quad4 donor coordinates retain the bilinear map. Exact oriented signs of its
constant-u/v line segments independently bracket both inverse coordinates.
Linear equations are solved exactly; otherwise each coordinate gets at most
64 exact bisections. `referenceBounds` and the four shape-weight intervals
enclose the true inverse even when it is irrational. `reference` is a convenient
approximation, not an exact root; consumers requiring error bounds must use
the enclosures. Containment is decided by exact polygon signs, never by the
bisection tolerance. `inverseIterations` exposes the bounded extra work.
All simplex point results now publish their reference-coordinate enclosures
as well. Distance interpolation consumes weight intervals and the separately
supplied field errors.

`ClipCellBox` preserves closed contacts, including point/edge intersections
with zero measure. `Covered` means every corner of the query box lies inside
the accepted convex cell. A rounded zero clipped measure does not mean
there was no geometric contact. `SweptBounds(radius)` pads nodal bounds outward
for a supplied bound on **every** material point's displacement throughout the
interval. Endpoint poses alone do not establish that bound.

`InterpolateScalar` combines enclosed shape weights, nodal values/errors and a
separate supplied bound on the difference between the nodal FE field and the
intended continuous field. Thus exact coordinates/predicates cannot remove
FG-to-BG interpolation uncertainty. Infinity tags for solid/exterior regions
are not valid numeric interpolation inputs; classification and finite values
must remain separate in TreeOverset.

## Local union coverage

`PlanarCoverIndex` accelerates repeated XY queries against subsets of a
prepared Tri3/convex Quad4 table. It pairs full material edges within the
same rigid pose, normalizing each polygon's winding. An opposite edge cancels
only when its partner occurs in the current subset. Duplicate, unmatched and
partially shared edges stay in the contour. Conservative world bounds reject
distant edges. For the remaining edges, exact projection onto both box axes
and the segment normal tests closed contact, including tangency. Away from these residual
edges the sum of the polygon indicators is constant almost everywhere, since
each crossing of a cancelled edge contributes opposite jumps. An exact
off-edge probe of multiplicity one therefore proves a single cover. Closure
includes every box boundary point. Multiplicity zero proves absence of cover.
A probe on an edge, multiple coverage, invalid input geometry or a possible
residual crossing delegates the query to the full union kernel.

The full kernel validates the support first. For a planar patch requiring
clipping, any box corner outside all closed cells disproves coverage. Four
covered corners still require the union proof. Only that proof constructs
mutable clipping polyhedra and evaluates whole-cell measures. During batch
preparation a caller can share a `PreparedSimplex::VertexCache` across cells
to reuse exact rigid transforms and enclosing bounds. Entries hold the pose
alive and use the full reference coordinates as the vertex key. Prepared
cells own their geometry after the batch scratch is released.

For a contained planar Quad4 point the implementation reconstructs the exact
quadratic of each oriented parameter line. A floating estimate and a rational
Newton step nominate a depth-64 dyadic bin. Exact endpoint signs accept the
same interval as bisection, including exact grid roots. A failed nomination
uses rational bisection of the scalar polynomial. Affine roots remain exact.

`CertifySimplexUnionBox` first clips each local simplex once. If the summed
exact measure is below the box measure, subadditivity proves absence of
coverage even for overlapping input. If the measures are equal, it checks
candidate pairs for positive intersection measure, using conservative bounds,
an exact separating-face test, then clipping for unresolved pairs. A separating
face puts one whole simplex in the nonnegative halfspace and the other's
vertices in the nonpositive halfspace. Convexity confines the intersection to
the plane, which has zero volume. Face normals alone need not find every 3D
separation; clipping still handles unresolved pairs. Zero-measure shared faces
are allowed. Only after
that local disjointness check does an exact measure sum certify coverage.
It never assumes disjointness from a caller flag or a mesh-type name.

Positive overlap or excess summed measure uses the general path: subtract each
convex simplex from the remaining query box using exact halfspaces. Prepared
halfspaces are reused. It supports XY-plane Tri3/convex Quad4 unions in 2D and Tet4
unions in 3D. Duplicate or overlapping supplied support is allowed: no
disjoint-interior assumption is smuggled into a summed-volume check. A
positive-measure box is required.

The certificate is complete when no positive-measure remainder survives. The
input is a finite union of closed simplexes; any missing point of a closed
full-dimensional box would have an open relative neighborhood of positive
measure. This is why removing zero-measure subtraction fragments is valid for
this coverage question. It would not justify a lower-dimensional target-box
certificate, which this operation rejects.

The resource cap bounds retained convex pieces. Reaching it returns
`Uncertain`, which cannot justify a BG hole. Query support must still be
complete: the kernel cannot detect omitted remote cells. Computation and
storage depend on the local supplied support and retained pieces; use the
overset regularity/incidence contracts to bound those inputs. No distributed
search, numbering, mesh ownership or MPI is hidden in these scalar kernels.

The early subadditivity rejection can decide absence even when general
subtraction would hit its piece cap. Partition preparation uses O(K) local
scratch for K supplied cells. The simple local sweep can perform O(K²) scalar
box comparisons; counters report those comparisons, exact overlap tests and
whether a partition certificate was used. A tighter cost needs a local
incidence bound. No global mesh or unchecked nonoverlap assumption is added.
`boxPlaneClips` counts performed box-plane clips; `wholeContainedCells`
counts cells whose cached bounds avoided every box-plane clip.

Maintained tests cover analytic clipping areas/volumes, boundary tangencies,
subnormal-coordinate signs, inverted/degenerate input, all P2 refusals,
interpolation error, outward sweep padding, six-tetrahedron cube coverage,
duplicate support and an overlap-plus-gap case that defeats naive area sums.
Mapped-cell inclusion adapters and distance-to-boundary certificates remain
separate implementation work. [TreeOverset](TreeOverset.md) routes complete
distributed FG support and carries finite field errors into the BG stack.

## Certified bilinear face approximation

`QuadFaceApproximation.hpp` provides a bounded, owning surface preparation for
`Quad4`. It publishes exact `GeometryPoint` vertices, their material reference
coordinates, compact triangle-node triples, the original nodal bounds, and an
explicit error certificate. Rigidly posed faces retain exact coordinates;
their reference coordinates, deviation and area bounds are unchanged by the
isometry. A consumer exporting vertices to fp64 keeps the separate coordinate
error reported by `GeometryPoint::Approximate`.

Write the exact bilinear map as
`F(u,v) = a + b*u + c*v + d*u*v` on `[-1,1]^2`. A center-to-corner fan has
maximum pointwise parameter-map deviation `|d|/4`: on the bottom triangle the
scalar remainder is `u*(v+1)`, with `|u| <= -v`, whose maximum absolute value
is `1/4`. The other three triangles follow by symmetry. Level `l` uses
`2^l` patches per direction and therefore reduces the maximum to
`|d|/(4*4^l)`. The kernel computes the norm and outward interval exactly from
the supplied nodal rationals. This bounds the Hausdorff distance between the
two parameterized surfaces, but is not an inner/outer volume certificate.

Whole-face regularity uses the center normal `n0 = b cross c`. The scalar
`n0 dot ((b+d*v) cross (c+d*u))` is affine in `u,v`, because `d cross d=0`.
Its four-corner minimum bounds the entire square. Strict positivity certifies
a convex nonfolded planar projection and a surface that is a graph over it.
This also supplies a lower bound for the projected area Jacobian. A zero
center normal is degenerate. A failed projection bound is `Uncertain`; it
does not assert that every possible 3D parameterization is folded.

Uniform dyadic patches and four-triangle fans commute with the eight Quad4
corner rotations/reflections. Shared faces therefore obtain identical exact
physical triangle sets, with the appropriate orientation. The mesh still owns
persistent face identity and must agree on the subdivision settings. The
triangle/depth caps and absolute deviation target are explicit. If the
regularity or error contract cannot be met, no partial facet set is returned
as accepted geometry. Zero deviation is allowed for affine faces.

This surface facility is a building block for mapped P1 adapters. It does not
enable mapped volume predicates, authorize a hole from a Hausdorff estimate,
or silently change the wall representation used by another consumer. Volume
inner/outer inclusion and an explicit consistently faceted representation
remain separate contracts. Tests exercise the analytic graph `z=u*v`, error
convergence, all shared-face orientations, exact rigid motion, owned lifetime,
affine zero error, degenerate/unresolved input and resource caps.
