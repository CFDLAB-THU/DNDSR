# Distributed Cartesian construction

The standalone generator and Cauchy use the same Geom tree, wall reader,
size constraints and final cell classification. Configuration below refers
to `mesh.cartesian` on the Cartesian domain. Supply a mesh object to
`cartesian_mesh.exe` or a full case to `cauchy.exe`. Relative paths resolve
in the invocation directory.

## Wall ingress

A bare wall is a closed oriented set of P1 lines in 2D or triangles and
quadrilaterals in 3D. Supply `wall.file` and select a complete set of
patches under `wall.bodies`. A body has a unique `id`, `name`, physical
`zone`, and `patches` selected by `id` or `nameOrPath`. See
[boundary geometry](../architecture/BoundaryGeometry.md) for topology
checks, patch identities, quad fans and representation errors.

One `wall.readerRank` reads and validates CGNS. The default
`wall.distribution = "metis"` partitions native source cells by their
graph before tree queries. `"even"` is available for comparison.
A reader with multiple disconnected components allows a disconnected
partition. Distributed recuts use the native partitioner, including its
ParMETIS path. A line endpoint or shell edge determines adjacency.
Only the nodes needed by owned cells have to be ghosted for basic queries.

```sh
mpirun -np 2 ./app/cartesian_mesh.exe mesh.json wall --wall
mpirun -np 8 ./app/cartesian_mesh.exe replay-mesh.json background --vtkhdf
```

Point `wall.file` in the second input to `wall.dnds.h5` and retain the
original body and patch selections. The archive combines native `meshPart`
ownership and persistent IDs with `wall` metadata and cell label rows.
Replaying a matching rank count restores the writer partitions unless
`wall.repartition` is true. With a new rank count each process reads
a contiguous slice before the graph recut. Changing the selected bodies
or patches requires a new archive. A bare wall and a volume archive have
different input roles. This archive contains no classification of a future
tree.

For Cauchy, use `mpirun -np 2 ./app/cauchy.exe --partition-mesh-only case.json`
with `mesh.partitionOutput` and the appropriate Cartesian target.

| `partitionTarget` | Contents |
|---|---|
| `domain` (default) | Independent domain archive, including its own passive sources |
| `wall` | Native bare wall with frozen selection |
| `sizedBackground` | The fitted group's BG after sizing and balance, before overset holes and joint SFC cuts |

## Prebuilt trees and stationary-wall refinement

Set `mesh.cartesian.archive` to a native `.dnds.h5` file containing the
`cartesian_tree` and `cartesian_solid` groups. Both frontends read the tree and
whole-box certificates together and evenly distribute the stored SFC rows.
The archive supplies the physical frame, outer zone IDs and leaf topology.
When using a logical half wall, the symmetry plane uses the archived
frame. Configure the same symmetry-side zone ID as the archive and
assign it a stationary `slipWall` condition.
Supply the same imported surface in `wall.file` and `wall.bodies` when using
the archive for stationary IBM. An imported stationary IBM restart with an
explicit archive uses its box certificates and reads the saved flow state
from the checkpoint.

For a single imported wall on an exact, nonperiodic Cartesian lattice, both
frontends can refine the tree using the stationary IBM face checks:

```json
{
  "archive": "initial-tree.dnds.h5",
  "wallRefinement": {"maximumLevel": 15, "maximumPasses": 16}
}
```

This optional pass starts from the input leaf sizes. It marks the incident
leaves of failing interior faces, splits them one level, restores the
requested 2:1 balance and checks again. Descendants of clear or solid boxes
inherit their certificates. New wall-band descendants are tested against
the physical surface. A remaining failure at the level or pass limit
rejects the mesh before it is written or used. Standalone mesh preparation
accepts `fluxOrder` and `reconstructionOrder` in `wallRefinement`. Cauchy
uses the active numerics’ face quadrature orders for both setup and dump.

## Sizing without adding a solver domain

An example fragment for the Cartesian object follows.

```json
{
  "meshSizeSources": [
    {
      "file": "collar.dnds.h5",
      "metric": "maximumEdge",
      "averageMinPasses": 2,
      "multiplier": 1.5,
      "padding": 0.01
    }
  ],
  "sizingRoute": "backgroundOwner",
  "construction": {
    "redistribution": "adaptive",
    "imbalanceTolerance": 0.4,
    "maximumLocalLeaves": 0
  }
}
```

Each source is a P1 volume mesh expressed in the tree's world units.
A passive mesh contributes no equations, wall-distance query or donor
route. Use native `.dnds.h5` or a CGNS file with optional `boundaryIds`.
Native passive archives automatically recut if the reader count changes.
`repartition: true` also requests a recut at equal counts. A passive source
can be clipped to a nonperiodic root. Periodic routing requires complete
containment until translated support images are implemented.

| Length | Definition |
|---|---|
| `volume` | Square root of cell area or cube root of cell volume using the P1 Jacobian |
| `maximumEdge` | Longest topological edge, excluding diagonals |
| `diameter` | Conservative upper bound on the greatest vertex-pair distance |
| `minimumChord` | Shortest distance between distinct vertices |

For a 3 by 4 rectangle the four lengths in table order are √12, 4, 5,
and 3. A right prism extruding that 3–4–5 triangle through length 2 has
volume 12, maximum edge 5, diameter √29 and minimum chord 2. The public
`PrepareMaterialSize` helper can also accept an associated cell scalar.
One average-min pass takes the smaller of the current value and the
mean over self and unique face neighbors in that source. The previous
pass is exchanged before each synchronous pass. Zero passes is the default.
A multiplier scales the resulting length. Padding expands the posed
support in physical units. Both must preserve the configured depth
and side limits.

Fitted overset also applies the actual solver FGs by default. Its settings
are `treeOverset.foreground[i].sizeField`, `sizeMultiplier`, `sizePadding`
and `averageMinPasses`. Fitted meshes default to diameter. Passive meshes
default to volume. `treeOverset.foregroundSizing = false` disables just the
solver FG contribution. A smoothed diameter is an explicit material field
and migrates with its cells. Fitted displacement padding must fit the root.

## Construction cuts

1. Start with one root on the first BG rank. Apply analytical and wall
   constraints, including contact-seed classification for imported solid
   exclusions when enabled. Reuse certified interior intervals on later cuts.
2. Refine against the minimum of the retained constraints and the mesh
   caps. For each owned source box, the tree directory identifies candidate
   ranks. A local-only cover sends no remote boxes. A hit requires closed
   overlap in both normalized and world coordinates. With `backgroundOwner`
   the BG owner tests the box and reduces caps. With `source` the source
   pages through leaf hits, filters them and sends minima to the owners.
3. Recheck support after balance or ownership changes. Only a certified
   solid interior can suppress mesh refinement under
   `excludeSolidInteriorFromSizing`. Analytical `sizingExclusions` affect
   that channel alone. Balance repairs may still refine solid cells.
4. Publish the final mesh and solid mask. Fitted setup then constructs
   holes, applies the requested joint placement, and binds donor routes
   before the first advance. A 3D fitted Policy B background needs at
   least face-edge balance.

Set `DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP=1` to include `CartesianConstruction`
phase settings and `CartesianSplit` counts, predicted imbalance, precuts and
final cuts in setup diagnostics. This trace is separate from solver output.

The construction policy applies to ordinary expansion and balance
repairs. For predicted leaf count `N` and `P` eligible BG ranks let
`L = ceil(N/P)`. A predicted local peak strictly above `(1+tolerance)L`
triggers a contiguous unit-weight SFC recut. At default tolerance a
ceiling of 100 keeps 140 and recuts at 141. `always` requests a cut at
each expansion. `never` preserves placement. A nonzero local leaf limit
can force an earlier weighted cut of unsplit parents and migration of
their marks. A proposed cut that cannot fit whole parent families fails
collectively. This limit applies to owned leaf counts, excluding temporary
arrays and solver allocations.

Disjoint placements order BG members first in the setup communicator.
Ranks outside that group still serve their owned sources. Empty ranks
participate in every collective. These construction controls are independent
of the solver's active-work and locality policy.

## Motion and restart

An empty passive `motion` keeps the source in world coordinates. Use an
FG domain name for overset, or the decimal body ID as a string for an
analytical moving IBM body under `followBand`. The sweep bound uses the
extent of the entire source. Passive refinement may not change the finest
level admitted by the moving IBM travel guard. A fixed tree rejects moving
passive bindings. Material sizes are reused under rigid motion. During
coarsening, all siblings must agree and the newly formed parent is
rechecked against the composed field before another merge or publication.
Replay restores accepted geometry before adaptation and checks compatible
material inputs. Keep passive source files available for restart.

## Wall-distance search

`mesh.wallSearch.backend` selects the unstructured material search.
`automatic` retains the replicated general mesh search and the fitted
point-query backend. `legacyReplicated` provides the general value-only
reference. `pointQuery` sends point queries to candidate owners.
`distributedBVH` keeps node coordinates local, exchanges a bounded directory
of owner roots plus `prefixDepth` child levels, and requests additional
subtrees in `replyDepth` levels. Both depths default to two. Request,
reply and prefix payload budgets are `requestBytes`, `replyBytes` and
`prefixBytes`. The fetched geometry can approach the whole represented
surface in poorly localized cases. The message budgets do not bound
the final cache. Ranks with no active queries still serve other ranks.

The nonpublishing `SearchNodeWallDistance` returns a witness, displacement,
distance and absolute uncertainty for the represented surface. An
uncertainty of −1 is unavailable. Fitted competition and interpolated
RANS require certified errors. They reject a value-only backend or
invalid field. Representation and interpolation uncertainties remain
separate. Cauchy chooses the competition zones and resolves RANS walls
from no-slip zones, optionally adding slip walls with
`mesh.includeSlipWallDistance`. Identical fitted selections share a
distance/error pair. Different selections have separate minima. Empty
numerical selections retain the far-distance convention.

Setup uses transient host exchanges. Repeated physical interface transfers
reuse Runtime row and payload plans and bindings per field and stage slot.
A refresh samples the current solution and launches a new operation.
Topology, pose or ownership changes require route revalidation or rebuilding.
