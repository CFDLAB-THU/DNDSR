# Analytical regions and whole-box size fields

`Geom/Geometry/AnalyticRegion.hpp` supplies immutable value geometry without
a tree, mesh owner, solver, or MPI dependency. `Geom/SizeField/SizeField.hpp`
uses those regions to construct local size providers. A region used for sizing
does not automatically represent a solid body.

## Geometry contract

`AnalyticRegion::Box`, `Sphere` and `Cylinder` support dimensions 2 and 3.
A box uses positive half extents and an optional `AnalyticFrame`. A sphere
uses its world center and radius; in 2D this means a disk. A cylinder uses a
radius, positive half length and optional frame. Its last local axis is axial:
local z in 3D and local y in 2D. The 2D cylinder is the rectangular axial
section, not a disk. Two-dimensional input stays in the XY plane; out-of-plane
coordinates are rejected rather than discarded.

`Bounds()` returns a conservative world-coordinate support box. `Classify`
takes an `ElementsGeometry::QueryBox` and returns:

| Result | Guaranteed relation |
| --- | --- |
| `Inside` | Every point of the closed query box belongs to the region. |
| `Outside` | The closed query box and region are disjoint. |
| `Uncertain` | Neither certificate was established; this includes partial intersections and enclosure ambiguity. |

The query can degenerate to a point. Closed boundary contacts count as inside
when the whole query is contained. An uncertain result cannot authorize removing
a whole tree cell as solid.

Frame axes must be numerically orthonormal, but predicates refer to their
represented affine coefficients. The exact affine inverse and outward bounds
from the [geometry query facility](P1GeometryQueries.md) preserve the small
discrepancy in rounded rotations. No inverse-by-transpose shortcut changes the
geometry. Identity axes bypass inversion; a zero origin also bypasses translation.
For general frames, enclosing an inverse image by an axis-aligned box can make
an otherwise resolvable query uncertain. Nonfinite or unrepresentable enclosures
are rejected.

Sphere and cylindrical radial decisions reuse `CenteredBallBox`, which compares
the exact squared nearest/farthest distances of a box to a centered ball. It
returns `Covered`, `Outside` or `Intersects` for dimensions 1–3 and requires
unused coordinates to be zero. Its arithmetic uses the existing configured
GMP/Boost backend and does not overflow an intermediate fp64 squared radius.
The analytical factory and provider translation units also retain strict
finite/NaN behavior in fast numerical builds.

## Size-provider contract

`Sizing::SizeField<dim>` is a local callback over `AxisAlignedBox<dim>` for
`dim=2` or `3`. Its `SizeEnvelope{lower, upper, version}` encloses the requested
size over the entire closed query box. Bounds must be positive, finite and
ordered. Support preparation and version publication occur before evaluation;
callbacks never perform MPI.

`ConstantSize` returns equal bounds. `BoxSize` preserves closed-box support,
including degenerate regions. `RegionSize` captures an analytical region by
value: an inside query returns the interior size, an outside query the exterior
size, and an uncertain query the minimum and maximum of both values. Neither
case requires that the interior size be smaller. `MinimumSizeField` returns
`{min(lower_j), min(upper_j), version}` and validates every child envelope.
The explicitly supplied composite version is independent of child versions;
the caller advances it whenever the composite definition changes.

```cpp
using namespace DNDS::Geom;
const auto body = AnalyticRegion::Sphere(3, {0.5, 0.5, 0.5}, 0.2);
const auto size = Sizing::MinimumSizeField<3>(
    {Sizing::ConstantSize<3>(0.25),
     Sizing::RegionSize<3>(body, 0.03125, 0.25)},
    1);
const auto bounds = size({{0, 0, 0}, {1, 1, 1}});
// bounds.lower retains the small feature even though no cell-center sample is used.
```

`Cartesian::Box`, `SizeEnvelope` and `SizeField` are compatibility aliases;
`Cartesian::ConstantSize`, `BoxSize` and `MinimumSizeField` forward to the
independent providers without converting query buffers. Existing Cartesian
initialization, adaptation, balance and communication schedules are unchanged.
See [Cartesian tree sizing](CartesianTreeMesh.md) for the floor, depth,
provider-version and whole-cell refinement checks.

These interfaces prepare host geometry and size bounds. They do not themselves
classify a distributed solid domain, assign wall BCs or implement a device
solver. General posed inverse-enclosure cost remains part of setup work; no
per-cell geometry cache is allocated by a provider.
