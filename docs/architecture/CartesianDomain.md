# Static Cartesian domains in Cauchy

A Cartesian domain uses the existing Simulation, Domain, time-integration,
nonlinear, output and redistribution controllers. Geometry and numerical
facades select typed Cartesian operators below those controllers; they do not
construct a substitute unstructured solver mesh. The underlying tree and
solid publication remain accessible through `PreparedDomainGeometry`.

This page describes a stationary single domain with ACM or compressible
equations. Every Cartesian domain has an activity publication, including
the all-active case. In [TreeOverset](../guides/cauchy_multidomain.md#treeoverset)
the Cartesian background and the unstructured foregrounds both carry hole
masks. That mode performs adaptation, transfer and reassembly together at
an accepted time. Ordinary ownership redistribution below preserves the
leaf set.

For prescribed moving walls on a fixed or adaptive CPU tree, use the
[immersed-wall contract](CartesianImmersedWall.md). It classifies leaf
centers at each stage and uses dependent ghost traces at full Cartesian faces.

## Generate a static mesh

Cauchy passes all participating Cartesian inputs to
[`StaticMeshBatch::Build`](../../src/Geom/Cartesian/StaticMeshBatch.hpp).
The Geom executable calls the one-slot adapter `BuildStaticMesh<dim>`.
Build the targets `cartesian_mesh` and `cauchy_solver`.
From the build directory, the following commands write
the same two geometry groups described below. The first also exports a
VTKHDF view with cell side `h`, `Hole` and `kind` (0 fluid, 1 active forcing
band, 2 solid hole).

```sh
case_file=../cases/cauchy/cartesian/acm_cylinder_re20_d40.json
mpirun -np 4 app/cartesian_mesh.exe "$case_file" out/tree --vtkhdf
mpirun -np 4 app/cauchy.exe "$case_file" --partition-mesh-only \
    -k /domains/0/settings/mesh/partitionOutput -v '"out/from-cauchy"'
```

The standalone MPI program writes `OUTPUT_BASE.dnds.h5` and optionally
`OUTPUT_BASE.vtkhdf`. It accepts a mesh object with `dimension` and
`cartesian`, or reads exactly `defaults.mesh` from a case. Use Cauchy for
domain overrides, rank placement and case resolution. Relative wall paths
resolve from the process working directory. In Python the standalone program
can be called with `subprocess.run([...], check=True)`.

### Size requests near closed solids

Under `mesh.cartesian`, `wallResolution` sets a common upper bound on the
side of possible wall contacts. Zero disables the common cap. An imported
body's positive `size` overrides it and `band` extends that body's request
away from the surface. The background and independent region caps combine
by minimum. Set `excludeSolidInteriorFromSizing` to true to suppress region
and wall-band requests on certified interior boxes. Its default is false.
The background, depth limit, periodicity and selected 2:1 balance still
apply inside a solid. Refinement forced by a neighboring fine leaf is valid.

Analytical bodies use a conservative box test directly. For closed CGNS
lines or shells, Geom first builds a background tree and resolves surface
contacts, including any finer regional requests there. It classifies clear
components using [distributed wall preparation](PreparedCartesianWall.md).
Each rank compresses certified interior leaves into SFC intervals and
routes them to the affected owners as refinement redistributes the tree.
The second pass only splits leaves. A descendant inherits exclusion only
when its whole interval is covered. Ambiguous boxes retain normal requests.
Final solid records, forcing bands and guard checks are computed on the
finished mesh. This static construction requires closed walls and repeats
classification when building a new mesh.

## Numerical rows and material leaves

The complete tree remains the authority for geometry, adaptation, ownership
and solid records. `Geom::Cartesian::CartesianCellNumbering` publishes the
numerical cell space once activity has been settled. On a stationary tree
this space contains the active owned cells followed by their numerical ghost
closure. The same rule applies to a fitted TreeOverset background during
one interval. Unstructured foregrounds keep their existing field ordering.

Use `CellToLeaf` for material queries and `LeafToCell` for the reverse
conversion. The latter returns `UnInitIndex` outside the support. Remote
addresses refer to the owning rank's numerical rows. Reuse of the material
numbering requires distributed agreement on identity, including ghosts.
An empty numerical owner still participates in setup and transfers.

`CartesianActiveSpace` retains the material publication on the host.
Its numerical publication shares the unchanged face tables and selects
its cell tables before device placement. Its projected view puts the
numerical cells first and may retain additional geometric
parents for measures and boundary orientation. A geometric neighbor alone
does not authorize reading a field. Use the active face incidence for
numerical neighbors. Cell means, modal coefficients, histories, algebra
and field halos use the numerical space. Face tables, masks, the tree and
transition workspaces have their own sizes.

For [moving IBM](CartesianImmersedWall.md#history-and-implicit-stages)
the rows cover the union of required samples. Only the current stage's
fluid subset has independent equations. This distinction matters at both
an intermediate exposure and the accepted endpoint.

## Admission and pressure components

Domain construction requires positive global active volume. Empty local ranks
are valid. Standalone Geom and CFV plans may represent an all-hole mesh for
geometry operations, but it cannot be advanced as a Cauchy domain.

ACM needs a pressure condition for each disconnected active component.
Pressure-outlet and applicable farfield zones are resolved by the same
boundary system used by numerical evaluation. Either all components have
an anchor, or there is exactly one unanchored component handled by the
existing global pressure gauge. Several closed components, or an anchored
component alongside an unanchored component, are rejected before state
allocation; one global mean cannot fix several independent nullspaces.

The component check compresses local connected cells and exchanges labels
across the ordinary halo. It stores local cells, local components and halo
incidences, not an array indexed by the global cell count. Its worst-case
number of propagation rounds depends on the component graph diameter.

## Checkpoint geometry and identity

The existing `checkpointFullMesh` setting controls whether a checkpoint
contains geometry. Its default and the unstructured archive behavior are
unchanged. A full Cartesian checkpoint contains:

| Section | Content |
| --- | --- |
| `cartesian_tree` | Existing compact leaf-key archive, root map, hierarchy/ordering/periodic policy and hole flags |
| `cartesian_solid` | Exact owned leaf keys, solid records and resolved physical-face zones |
| Existing state sections | Numerical cell IDs, means, histories and other selected fields |

New checkpoints tag the field ordering as
`cartesian_field_rows = compact_morton_v1`. The reader matches persistent
IDs and checks the full geometry, including leaves absent from the fields.
For a legacy dense checkpoint it can ignore surplus source IDs while still
requiring every requested target. A compact restart requires the matching
ID set. Restart on different cuts can change a rank-local preconditioner.

The two geometry sections form one snapshot. Partial pairs, differing keys
or levels, and inconsistent hole flags are rejected. Reads use serializer
distribution support and rebuild the ordinary local cell/face closure.
Replay does not classify the wall again or require the original CGNS file.

The command-line frontend obtains an optional
`Simulation::RestartGeometryFactory` before constructing its normal
Simulation. Embedded Cartesian geometry is authoritative for that construction.
Without embedded geometry, normal mesh configuration and wall files are
required. A library caller reading state into an already constructed domain
continues to use strict geometry/hash validation: it does not silently replace
that caller's live geometry.

Cartesian cell identity uses the Morton interval beginning at the declared
logical height, independently of the chosen storage ordering. The geometry
hash also includes the leaf level, root map, periodic and boundary policy,
solid/body record and resolved physical-patch zones. Thus Morton/Hilbert
reordering and ownership changes can preserve identity; changed geometry or
wall semantics cannot masquerade as a field-only restart. This identity is
for a fixed leaf set, not an AMR parent/child projection.

## Live ownership redistribution

`GeometryRedistributionRequest` selects the existing unstructured reorder
input or a `CartesianSfcRedistribution` for each domain. Tree requests supply
explicit cuts or positive owned leaf weights and the existing cut rule.
An indivisible heavy leaf can prevent exact requested load balance.

Preparation partitions immutable leaves, rebuilds the local numerical
closure, and transfers the authoritative solid snapshot over the same cell
route. Exact destination keys and the unchanged root, levels and periodic
policy certify pure ownership migration. Physical zones are transferred,
not re-searched. Invalid requests leave the source publication intact.

The existing Simulation transaction stages all replacement domains and solver
sessions before publishing them. Its existing field list transfers accepted
and trial states, time histories, reconstruction, LVR and pMG state.
Cartesian FV migrates no metric payload. VR rebuilds shared class/level
operators; optional physics auxiliaries, including wall samples, are rebuilt
for the destination publication.

## Output and retained ownership

Output fields retain the activity publication through CPU/CUDA execution.
Cartesian visualization expands detached fields into material order for
the writer. Hole values are NaN, including for a stored interval slot
that is inactive at the endpoint. No hole state enters the equation of state.
`output.visualizationIncludeHoles` controls VTK visibility and defaults to
false. It does not change solver numbering or remove archived cells.

Visualization captures immutable tree geometry, solid flags and detached
fields before asynchronous writing. Physical boundary output uses an
output-only BAR2/QUAD4 surface with the active parent's material coordinates,
including periodic seams and split faces. Writer collectives use the supplied
congruent I/O communicator; they perform no live topology searches.

See [solid replay](CartesianSolidReplay.md),
[numerical profiles](CartesianNumericalProfiles.md) and
[shared sweep storage](CartesianSweepStorage.md) for the lower-level contracts.
