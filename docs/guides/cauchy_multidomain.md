# Cauchy multidomain configuration and restart

Each domain owns one prepared `UnstructuredMesh`, equation state, FV/CFV plans
and local solver. `Simulation` owns domain placement, the coordinated clock
and directed interface connections. Physical time settings are shared; initial
conditions, boundaries, numerics and implicit controls belong to each domain.

## Configuration shape

Resolution applies schema defaults, the domain's selected root profiles, root
`defaults`, domain `overrides`, then CLI JSON-pointer overlays. The expanded
root has `domains[i].settings`; maintained input uses `overrides` instead.
Named boundary IDs are local to each mesh/domain.

The following illustrates four control ranks split into two domain groups. It
assumes the two CGNS files contain a boundary named `SLIDE` and have no other
unmapped physical boundaries. Supply all names/zones required by real inputs.

```json
{
  "defaults": {
    "equation": {"system": "compressible", "eos": "perfectGas"},
    "initialPrimitive": [1, 0.1, 0.2, 0, 1],
    "mesh": {"dimension": 2, "boundaryIds": {"SLIDE": 101}},
    "boundaries": {"101": {"kind": "interface"}},
    "numerics": {"reconstruction": "variational", "cfv": {"maxOrder": 3}}
  },
  "domains": [
    {"name": "outer", "ranks": [0, 1],
     "overrides": {"mesh": {"file": "outer.cgns"}}},
    {"name": "disk", "ranks": [2, 3],
     "overrides": {"mesh": {"file": "disk.cgns"},
                   "motion": {"angularVelocity": [0, 0, 0.02], "center": [5, 5, 0]}}}
  ],
  "interfaces": [
    {"donor": "outer", "receiver": "disk", "donorZone": 101, "receiverZone": 101, "maxGap": 0.02},
    {"donor": "disk", "receiver": "outer", "donorZone": 101, "receiverZone": 101, "maxGap": 0.02}
  ],
  "time": {"method": "ssprk3", "dt": 0.002, "steps": 1000},
  "output": {"prefix": "output/vortex"}
}
```

Omitting `ranks` assigns all control ranks to that domain. Shared-rank domains
execute their local phases in the agreed domain order; disjoint groups may run
concurrently. Python supplies one mesh slot per configured domain, using `None`
exactly on ranks outside that domain. Mesh communicators must have the same
membership and order as the configured domain group. Keep every control rank
in the same `Simulation` collective call sequence.

Interfaces are directed point-interpolation connections; use two entries for a
two-way connection. The donor and receiver zone numbers need not be equal.
Connected domains must agree on the equation, material properties and code-unit
scales. ACM resolves pressure references on the active-cell graph. A pressure
outlet or pressure-fixing farfield must reach every island in its connected
component through the directed samples. Closed components require strong
connectivity and receive one independent target each. Reference mesh coordinates
stay fixed. At an interface, absolute momentum (compressible) or absolute
velocity (ACM) is rotated into the receiver axes. Pressure and turbulence
variables transfer as scalars. See the [ACM qualification cases](../architecture/CauchyACM.md).

For SA and SST, each mesh supplies its own nodal wall-distance field. When
that field is absent, setup searches for no-slip walls on the domain
communicator. In a fluid region whose nearest wall belongs to a different
domain, this search misses that wall. Relative motion can also change which
wall is nearest. Include this limitation when interpreting turbulence sources
near a moving interface. The moving-disk SA/SST qualification covers wall-free transport.

## Static TreeOverset

Multidomain execution requires CPU kernels on every domain. Supply the
simulation communicator and give each domain its ordered subset of ranks.
Use the root `treeOverset` object in place of surface `interfaces` for one
Cartesian BG and stationary P1 unstructured FGs. For example, these settings
refer to two domain names and the FG's physical wall and outer boundary zones.

```json
{
  "linearCoupling": "rankLocal",
  "treeOverset": {
    "background": "fluid",
    "foreground": [
      {"domain": "collar", "wallZones": [101], "farZones": [102],
       "solidPoint": [0, 0, 0], "nodalDistanceError": 0}
    ],
    "placement": "weightedSFC",
    "foregroundPolicy": "B",
    "overlap": 0.08
  }
}
```

Use `retain` for independent, partially shared or disjoint rank lists. Joint
`weightedSFC` requires identical ordered groups. It uses the BG ordering,
active weights and configured load and locality thresholds. `forceCuts`
applies the proposed initial cuts unconditionally. The final owner map,
holes, donor assignments and sampling plans stay fixed until reassembly.

At an idle accepted boundary, every control rank can call
`Simulation::UpdateTreeOverset` with an `OversetUpdateRequest` from
`Cauchy/Geometry/TreeOversetRuntime.hpp`. A size update supplies the
complete physical size field, version and refinement limits. Only joint
placement permits new joint partition controls. Distributed refinement
redistribution requires every rank to participate in the BG. Reacquire
domain references after publication. The accepted clock does not advance.

Old active means are copied on equal cells and volume-weighted on complete
coarsening pieces. Strict children and activations sample the old accepted
polynomial using `treeOverset.transferOrder` (default 2). Use a positive
interior rule. Setting `reconstruct=false` requests piecewise constants.
On inadmissible reconstructed means, `allowConstantFallback` retries all
pieces at constant order to preserve complete sibling averages. A missing
donor is an error. A pure ownership change can preserve compatible VR
guesses. Changed supports start with zero modes and run the configured
reconstruction. `refreshReconstruction` requests an extra pass with updated
interface traces. This operation requires one complete overset group,
single-step history and disabled fixed-mesh statistics.

Use closed, consistently oriented, star-shaped walls with a supplied interior
point visible from all wall facets. Configure those zones as slip or no-slip
walls. A single filled interpolation patch can use an empty wall list. With
multiple foregrounds, all need distance data. Supply the additional nodal
distance uncertainty in mesh units. The setup also bounds interpolation over
each P1 cell. Choose overlap and clearance in the same units. Setup rejects
an unresolved active BG center in a solid, a missing donor or a mixed
solid/fluid receiver face. The optional `exposedWallZone` selects a physical
wall condition for fully exposed solid patches. The default BG receiver zone
is 10001. Setup assigns interface conditions to receiver zones.

Use the [implicit controls](../architecture/CauchyImplicit.md) for assembled
ILU, SGS or Jacobi. The default `perDomain` solver keeps interface values
frozen during each correction. `rankLocal` adds the directed receiver-to-donor
matrix blocks. Observe per-domain linear work with `Domain::LocalLinearWork`
and the combined solve once with `Simulation::RankLinearWork`. Both return
local snapshots for the current solver instance. Matrix and ILU bytes count
numeric tables, including both native ILU value buffers. Increment and frozen
mean bytes count logical incoming halo values. The collective
`GetInterfaceDiagnostics` reports cumulative remote sample bytes separately.
These counts exclude MPI protocol overhead.

## Single-domain CUDA halo exchanges and reductions

Each domain selects its halo transport with `execution.communication` and its
numerical reduction backend with `execution.nonlinearReduction`. Set both to
`"nccl"` for CUDA halo payloads and device all-reductions through NCCL.
This setting requires a build with NCCL support. The reduction setting applies
to residual norms, linear products, positivity statistics and state extrema.
MPI remains available with `nonlinearReduction: "mpi"`.

Numerical operators bind resident results through `NumericalReductions::Bind`
and submit on the producing stream or a dependent communication stream. The
NCCL binding reduces device buffers directly. The MPI binding stages CUDA
operands in pinned host buffers. Host decisions use the same domain interface
through `Value` and `Reduce`. Mesh and communicator setup, inter-domain
coordination and output can still call MPI. Transfer preflight and collective
checks can also issue MPI calls when enabled.

## Mesh input and HDF archives

The C++ `Simulation` loader reads one CGNS or native distributed H5 mesh per domain
from `mesh.file`, distributes owned data and prepares native topology/ghosts.
CGNS boundary names require explicit `mesh.boundaryIds`; periodic translations
use `mesh.periodicLengths`, expressed in the input file's coordinate system.
Periodic matching happens before `mesh.scale`/rotation; the later geometry
transform updates both coordinates and periodic frames. For a unit-cube mesh
scaled by `2*pi`, specify periodic lengths `[1,1,1]`, not `[2*pi,2*pi,2*pi]`.
A shared multi-zone CGNS file is not automatically
split into fluid domains. Paths resolve relative to the executable's working
directory.

An injected C++ `Simulation::MeshFactory`, or Python's preloaded mesh list, may
supply prepared meshes without a file path. The rotating-vortex evidence driver
uses this path to generate its deterministic Delaunay outer/disk meshes.

Geom provides native HDF mesh archive readers:
`ReadNativeMeshArchiveOwned` restores owned arrays before preparation, while
`ReadNativeMeshArchive` also rebuilds ghost closure. Matching-rank or explicit
contiguous repartition reads are supported; a later mesh transition can apply
the desired computing partition. These readers can feed the mesh factory.
Set `time.partitionMeshOnly=true` or pass `--partition-mesh-only` to
`cauchy.exe` to prepare each domain's mesh and exit before FV setup.
For [Cartesian input](../architecture/CartesianDomain.md#generate-a-static-mesh),
including bare-BC CGNS, this writes the compact tree and solid snapshot to
`<output.prefix>-D<domain index>.dnds.h5` or `mesh.partitionOutput`.
The geometry archive contains no solution state. The following partition
and wall-distance controls apply to unstructured meshes.

For unstructured CGNS, the default filename follows Euler, for example
`cylinder.cgns_part_2.dnds.h5` on two ranks. Set `mesh.partitionOutput` to
choose another archive path. Domains writing the same source with the same
rank count need distinct destinations.

Partition-only archives store cell-to-node and boundary-to-node connectivity,
coordinates, element and boundary tags, and persistent cell, node and boundary
IDs. Periodic cones retain their ordered image labels and transforms. The
reader reconstructs the relations needed for partitioning from these cones.
Faces and optional edges are rebuilt for the final ownership. Older full
mesh archives remain readable. The partition-only HDF5 writer uses deflate
level 5 and chunks of 65,536 entries (64 KiB for array payload bytes).

Set `mesh.partitionWallDistance=true` to store the three-component nodal
distance vectors to the configured no-slip walls. The archive contains the
input-frame geometry, including requested elevation and bisection. To solve
from it, set `mesh.file` to the resulting `.dnds.h5`, disable partition-only
mode. Elevation and bisection apply on CGNS import only. The solver applies the usual
scale and rotation once to coordinates and archived vectors. RANS reuses
saved wall distance and computes it when absent. Rebuild the archive if the
set of no-slip zones changes. A matching rank count restores ownership by
default. Set `mesh.repartition=true` for a new computing partition, including
when the domain communicator size changes.

Partitioning uses the per-domain `mesh.partition` settings. The default
`metisUfactor=20` requests a maximum cell count of 1.02 times the mean.
`metisNcuts=3` tries three cuts. Distributed ParMETIS uses successive seeds
starting at `metisSeed=0` and retains the smallest edge cut. The default
`metisType="KWAY"` supports both serial and distributed input graphs.
`"RB"` requires a single input cell-owning rank. `edgeWeightMethod=0` counts
cut graph edges equally; `1` weights them by scaled face diameter.
Library diagnostics and the selected cut are written to stdout during
partitioning and appear in captured job logs. Restoring saved partitions
without repartitioning bypasses both libraries.

## Solution restart shape

For multiple domains, `Simulation::WriteCheckpoint("restart.h5")` creates:

```text
restart.h5                         small HDF simulation manifest
restart.h5.parts/<generation>/
  domain0.h5                       ordinary native Domain checkpoint
  domain1.h5
```

The manifest stores its format version, accepted time/step and JSON mapping of
ordered domain names to relative child paths. Each child stores the complete
resolved root config, domain name, physical/equation/frame metadata, persistent
`cell_ids`, owned means, compatible time history and the mesh-validation
envelope (topology, coordinates and periodic transforms). Extended states retain
all flow/RANS/species fields. Runtime Array I/O preserves native layouts rather
than constructing a full AoS normalization buffer.

Reconstruction is omitted by default. Missing coefficients or an incompatible
reconstruction degree cold-start to zero; saving compatible coefficients and
method history permits exact warm continuation for supported profiles. Derived
property/diagnostic buffers are rebuilt. A single domain covering the whole
control communicator retains the existing single-file Domain format.

The write publishes the new manifest only after every child succeeds. Existing
children stay immutable; old generations are retained, and cleanup is an
explicit user operation. During reading, all domains validate and reserve
destinations before any accepted states are published. Interface packets are
refreshed at the restored physical time. This is coordinated software failure
handling, not recovery from a lost MPI process.

Construct the destination meshes first, then call `ReadCheckpoint`. Persistent
cell IDs allow a different MPI count, partition/order and supported field layout.
Domain names/order, physical model and validated mesh identity must remain
compatible; this is not arbitrary remeshing interpolation. The default solution checkpoint stores mesh fingerprints. Enable
`output.checkpointFullMesh` to include a native Geom archive. Keep the manifest and its `.parts` directory together
when moving a restart. Visualization instead writes one `<prefix>_domainN.vtkhdf`
per domain, in reference coordinates; a renderer applies the recorded rigid pose
when displaying the ground-frame geometry.
