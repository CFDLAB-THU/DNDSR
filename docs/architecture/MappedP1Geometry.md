# Original mapped P1 volume contracts

`Geom/Elements/Geometry/MappedP1Geometry.hpp` owns the exact original maps for
`Hex8`, `Prism6` and `Pyramid5`. It supplies regularity, exact reference-point
mapping, certified inverse points and conservative parameter-box images.
A separate [original volume patch certificate](P1VolumeCoverage.md) can prove
box coverage across matching curved faces. TreeOverset uses these certificates
for distributed assembly and time-specific point donors. General mapped clipped
measures remain a separate adapter.

Preparation copies P1 nodes as exact rationals, using registry node ordering.
P2/unknown types are refused before preparation. These CPU-local primitives
own no MPI, mesh numbering, global search or field state.

## Whole-cell regularity

Choose one exact nonsingular reference Jacobian A and put B=A^-1. Hex uses the
reference origin, prism the triangular centroid at z=0, and pyramid the base
center. This sample chooses a preconditioner; it is not a validity test.
Preparation bounds k=`||B J(x)-I||_infinity` throughout the reference cell,
accepting only `det A>0` and `k<=maximumRelativeJacobianDeviation<1`.

The finite matrix bound covers the continuum for algebraic reasons:

- A Hex8 Jacobian is multi-affine, hence a convex combination of its eight
  corner matrices throughout the reference cube.
- A Prism6 Jacobian is affine in triangular coordinates and z; its six
  reference vertex matrices bound it by convex combination.
- For Pyramid5, write
  `F(x,y,z)=a+b*x+c*y+d*x*y/(1-z)+e*z`. The Jacobian columns are
  `b+d*v`, `c+d*u`, `e+d*u*v`, where `u=x/(1-z)`, `v=y/(1-z)`.
  They are bilinear in `(u,v)` and independent of z. Four base-corner matrices
  therefore bound all derivatives below the apex.

The infinity norm is convex. Bounding complete preconditioned matrices thus
bounds their combinations. Checking determinant signs at those vertices
alone would not prove this result.

Reference domains are convex. Integration along a reference segment gives
`||B(F(x)-F(y))||_infinity >= (1-k)||x-y||_infinity`, proving global injectivity
and an inverse Lipschitz bound. The pyramid map extends continuously to its
apex; the inequality passes to that limit, even without a unique derivative
there. The exact apex map uses no epsilon shift.

Every eigenvalue of `B J-I` has modulus at most k. Continuity from I to B J
preserves positive determinant, giving `det J>=det A*(1-k)^3`. A conservative
Euclidean inverse Lipschitz bound is `sqrt(3)*||B||_F/(1-k)`. Values are exported
outward from rational calculations. If a positive lower determinant or finite
inverse bound cannot be represented, preparation remains uncertain.

The certificate records the preconditioner determinant, k interval, lower
determinant, inverse bound and matrices examined. `Inside` means this sufficient
regularity contract passed. `Uncertain` does not prove folding: the near-affine
condition is deliberately strong. A nonpositive preconditioner determinant is
degenerate or inverted. Callers may refine, reject or use a future stronger
certificate; they may not turn uncertainty into admitted geometry.

This is not an aspect-ratio admission test. An arbitrarily anisotropic affine
map has k=0. The caller must separately impose the physical size and shape
bounds needed for bounded FG/BG incidence; the reported inverse Lipschitz
bound supplies one quantity for that policy.

## Exact maps and outer enclosures

`ReferencePoint` uses registry coordinates. Hex is `[-1,1]^3`; prism has
`x,y>=0`, `x+y<=1`, `-1<=z<=1`; pyramid has `0<=z<=1` and `|x|,|y|<=1-z`.
Pyramid `(0,0,1)` maps to the exact apex. Returned `GeometryPoint` values retain
exact coordinates; numerical export has its own error.

`ParameterImageBounds` encloses the convex hull of a multi-affine chart's eight
corners. Hex uses normal coordinates. A prism box encloses its `x+y<=1` subset;
the extended x/y rectangle may add false space but cannot omit the subset.
Pyramid uses collapsed `(u,v,z)`, mapping to registry coordinates
`((1-z)u,(1-z)v,z)`. Its physical map is multi-affine in this chart. Thus these
boxes cover every parameter point, not only evaluated corners. They are outer
boxes and cannot justify a hole or positive volume inclusion.

## Certified inverse points

`PointCell` first uses the exact nodal convex bounds for safe rejection and
recognizes exact vertices, including the pyramid apex. An affine map has an
exact linear inverse. Otherwise bounded Newton proposals are rounded back to
binary coordinates and damped into the reference domain. These proposals are
only seeds, never geometric evidence. Limits are at most 64 requested Newton
steps and 32 damping halvings per step; defaults are 16 and a 1e-12 maximum
certified reference radius. No accuracy threshold enlarges the physical cell.

For a seed c and exact query q, set
`R=||B(q-F(c))||_infinity/(1-k)`. If R=0 the exact seed is the inverse.
Otherwise require R below the requested bound and the entire closed radius-R
reference cube strictly inside the domain. On this cube
`T(x)=x+B(q-F(x))` has contraction constant k and
`||T(c)-c||_infinity+kR<=R`. The contraction theorem proves existence of a
unique inverse in that cube. Thus a small residual alone cannot produce a
false positive.

Reference-coordinate and original shape-weight intervals enclose this cube.
Pyramid weights use positive-denominator rational interval bounds, never the
singular apex formula. Numerical reference coordinates are only representatives.
Interpolation consumes the weight bounds in addition to separately supplied
nodal and field errors.

An unresolved point returns `Uncertain`, including a nonlinear boundary root
whose enclosing cube cannot fit inside the domain. Exact boundary roots and
affine boundary roots are accepted. Outer-box rejection is sufficient for an
`Outside` result; an exhausted search is not. More complete boundary inversion
and clipped measures remain separate work.

## Bounded outside certificates

`ExcludePoint` and `ExcludeBox` can resolve candidates inside a loose nodal
AABB. Apply the exact invertible preconditioner B to both query and map. For
each parameter box, the multi-affine chart image lies in the convex hull of its
eight exact corner images. Strictly disjoint transformed boxes reject that
parameter region. Prism rectangles wholly beyond x+y=1 are skipped; the
remaining rectangles enclose their triangular part. Pyramid uses its continuous
collapsed chart, including the apex.

A depth-first binary split cycles through the three chart axes. `Outside`
requires exhausting the complete parameter cover; contact, a depth cap or a
work cap remains `Uncertain`. Defaults are 256 visited boxes and depth 60;
the supported depth cap is 90. Pending scratch is at most depth+1 boxes, and
the visited/depth/peak counts are returned. This is bounded local geometry
work, unrelated to the BG tree's logical height, with no persistent volume BVH.
Exact rational bit cost remains separate from the box count. Preconditioning
improves bounds but does not change the represented cell.

The `PointCell(point, MappedExclusionSettings)` overload tries the positive
inverse certificate first and then this exclusion. Neither a small residual nor
an exhausted negative search becomes a geometric classification. Prepared
volume and distributed donor queries use this combined path.

Tests compare warped graph maps with independent rational formulas, check
image enclosures and exact apex/lifetime behavior, and exercise inverted,
degenerate and insufficient certificates. One regression hex has positive
determinants at all eight corners but a negative determinant inside; the full
matrix bound rejects it. These executable tests and the algebraic reasoning
above are distinct from a Lean proof of the implementation.
