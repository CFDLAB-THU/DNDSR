# Bare boundary geometry and CGNS ingress

`Geom::BoundaryGeometry` retains one immutable native `UnstructuredMesh`
publication for Line2 cells in 2D or Tri3 and Quad4 cells in 3D. A separate
primitive index maps every query piece back to that cell. The accepted bare
CGNS dimensions are (cell, physical) = (1,2) or (2,3). The planar reader
sets Z to zero. Shells preserve their Z coordinates even for vertical edges.
See [the CGNS hierarchy specification](https://cgns.org/standard/SIDS/hierarchy.html).

`ReadBoundaryCGNSSerial` is process-local. For `ReadBoundaryCGNS` the
designated reader validates the entire file and selection. The native
partition graph cuts source elements before the represented pieces are
published. METIS is the default. `Even` distributes equal source counts
and `ReaderOwned` preserves the reader layout for explicit diagnostics.
The compact closure requires only nodes of local cells. Request a larger
closure explicitly before relying on remote cell incidence. Ghost nodes
supply coordinates and never add a second owner of a wall primitive.

The six integer `CellLabels()` columns hold the persistent cell ID, first
primitive ID, source element, section, BC and body. They migrate on the
same row route as the cells. [Native wall archives](../guides/cartesian_construction.md#wall-ingress)
persist this association and the validated catalog. Replaying with a
different rank count uses distributed reads followed by graph partitioning.

Distributed ingress also retains the immutable communicator scope that assigned
its owned rows. `IsDistributed`, `DistributionContext` and `Publication` expose
that provenance; copies share one publication. `ValidateDistributedFor` is a
setup-only local communicator comparison accepting identical or congruent
rank ordering and rejecting a different rank set/order. A serial read has no
distributed provenance, including on a one-rank communicator, so independently
replicated serial snapshots cannot silently masquerade as distributed owned
rows. Prepared consumers validate scope once, retain the snapshot, and use
publication identity for later local readiness checks. This adds no collective
or geometry transfer to ordinary borrowed geometry access.

## Labels, patches, and bodies

The replicated catalog preserves base, zone, section and BC names, source
indices, CGNS BC type, and full paths. Paths use `/Base/name/Zone/name` followed
by `/Section/name` or `/BC/name`; `%` and `/` inside names are percent escaped.
Catalog IDs are the lexicographic order of those paths. They are stable for
the same catalog across rank count and reader placement, not persistent IDs
across arbitrary edits to the file's labels. Primitive IDs order section path,
one-based source element ID and represented piece.

A selector supplies either a catalog ID, a full path, or a unique short name.
Missing or ambiguous selections fail. A `BoundaryWallSelection` assigns an
explicit body ID and name to a union of selected labels. Zone/base selections
include descendants. Multiple sections or BC patches may close one body;
individual patches need not close. A primitive cannot belong to two selected
bodies. An empty selection imports all labeled geometry with `bodyId = -1`
and selects **no** solids. BC numerical behavior requires separate solver
configuration and is not inferred from a CGNS name or `BCWall` type.

The seven integer record columns are primitive ID, source element ID, section
label, BC label (`-1` if absent), body ID (`-1` if unselected), original element
type, and piece index. Section ancestry supplies its original base and zone.
All pieces retain their source element and BC identity. `Geometry(row)`
gathers a small owning simplex from the current cell cone. Retain that
simplex while using its coordinate reference. `ExchangeCoordinates` packs
only the rows on the requested route. A normal projection through
`SurfacePointMap` does not establish a minimum distance or inside status.

The separate [P1 boundary query primitives](P1BoundaryQueries.md) prepare
exact Line2/Tri3 parity-ray contributions and clamped nearest witnesses from
these represented rows. They do not establish complete distributed support
or classify a closed body by themselves.

## Represented Quad4 geometry

Each Quad4 produces four consistently oriented triangles
`(p0,p1,c)`, `(p1,p2,c)`, `(p2,p3,c)`, `(p3,p0,c)`, where
`c=(p0+p1+p2+p3)/4` is the bilinear midpoint. Coordinates remain in their
physical frame. Downstream incidence, solid, proximity and refinement queries
must use this represented surface, not silently revert to the original
bilinear quad.

On the unit-square parameter domain a bilinear map is
`p0 + (p1-p0)u + (p3-p0)v + D uv`, with
`D=p0-p1+p2-p3`. Linear interpolation on each center-fan triangle has
`|uv - interpolant(uv)| <= 1/16`. Thus the uniform parametric discrepancy is
bounded by `norm(D)/16`. The implementation reuses the exact P1 query backend's
bilinear-face certificate and includes the exact midpoint-to-stored-point
conversion error in the outward-rounded bound. This
is a source-to-representation geometric discrepancy, not an interpolation
error for arbitrary physical fields and not an error bound for later query
arithmetic. Line2/Tri3 store zero because their source coordinates are unchanged.
Planar non-parallelograms can have a nonzero conservative parametric bound.
The implementation uses exact rational arithmetic on the represented binary
coordinates through the existing P1 query backend, round-to-nearest execution
(checked at ingress), and strict source compilation
`-fno-fast-math;-ffp-contract=off`. There is no dependency on extended-precision
`long double`. Surface measure validation also uses exact squared measures,
avoiding rejection caused only by underflow of a floating-point squared norm.

## Input and sanity contract

The supported first ingress slice accepts unstructured zones with homogeneous
P1 `BAR_2`, `TRI_3`, or `QUAD_4` sections of the matching topological dimension.
Sections must cover the zone's boundary cells exactly once, and all connectivity
and BC indices must be valid. P2, `MIXED`, polygon sections, parent data,
structured zones, connectivity/periodic nodes, non-Cartesian coordinate arrays,
and empty zones are rejected explicitly. Zone seams must already coincide
exactly; no tolerance welding or repair is performed.

BC `PointList` or `PointRange` indices use `CellCenter`, referring to the
line/surface cells of the bare mesh. Overlapping BC sets are rejected; unlabeled
cells remain usable through their section/zone label. Vertex, EdgeCenter,
FaceCenter, and deprecated ElementList/ElementRange BC representations are
not implemented by this adapter. See [CGNS boundary point-set semantics](https://cgns.org/standard/SIDS/boundary.html).

Selected wall bodies undergo reader-local incidence checks over exact physical
coordinates. Every line vertex must have one incoming and one outgoing edge;
every shell edge must occur twice with opposite orientation. Connected components
must have nonzero signed area/volume, accumulated and signed exactly from the
represented line/triangle coordinates. Their absolute measures must admit finite
outward bounds. A nonzero measure below the smallest positive binary64 value
retains its exact orientation and has a positive subnormal upper bound.
Reversing all component normals
changes the reported orientation, never the bounded-interior solid convention.
Open, nonmanifold and obviously inconsistent selections fail before distribution.
Unselected open BC geometry is permitted. Non-self-intersection, valid nesting,
and a physically meaningful bounded solid remain input assumptions. These cheap
checks are not exhaustive topology repair or a proof of embeddedness.

The body summary reports bounds, primitive/component counts, orientation and
an upward bound on the sum of absolute component measures for diagnosis. That quantity is
not a nested-solid volume calculation. This ingress slice does not itself
classify a tree, build solid holes, assign staircase wall witnesses, or provide
a distributed closest-point/sign service. Those consumers must preserve body
and patch IDs and use requested support, not allgather the surface.

## Cost and validation

The reader alone holds serial file geometry and closure scratch. Other ranks
hold `O(local primitives + ranks + catalog labels + selected bodies)` storage.
Catalog replication is small metadata only when label/body count is bounded
independently of global element count; otherwise its explicit cost must be
charged. Per-element labels cannot be used to hide a global geometry-sized
replica. Payload communication is linear in primitive rows, with `O(P)` peer
count metadata per rank. Reader sorting/incidence checks cost
`O(N log N + N * selected labels)` in this initial implementation; startup
selection is not a per-update geometry algorithm.

The maintained `geom_boundary_cgns_np1/2/4` tests generate their own CGNS
files. They cover multi-zone closed bodies, retained unselected geometry,
stable name/path/ID selection, nonzero-Z tetrahedra, warped-Quad4 fan error,
empty ranks, unsupported/malformed inputs, collective option mismatch,
failure recovery, and unchanged bounded geometry after normal reversal.
These tests establish boundary ingress only. Standalone tree refinement,
solid-hole and numerical wall gates require their additional consumer tests.
