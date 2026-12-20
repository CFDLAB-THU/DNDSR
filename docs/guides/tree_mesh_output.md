# Cartesian archives and rigid-mesh output

These CPU APIs use owned Runtime Arrays and the existing Serializer framework.
They do not require an FV solver. A hole flag is `uint8_t`, with `0=active` and
`1=hole`; its row order must match the current owned cells.

## CartesianTreeMesh archive

Include `Geom/Cartesian/CartesianTreeMesh.hpp`. Call
`mesh.WriteArchive(serializer, "tree", holes, balanceMode)` on every rank.
The serializer is already open, and its communicator must match the tree.

The version-2 `DNDS.CartesianTreeMesh` schema contains two arrays:

| Array | Type and width | Meaning |
| --- | --- | --- |
| `leaf_keys` | uint32, dimension + 1 | Finest-lattice anchors, then actual leaf level |
| `holes` | uint8, 1 | Owned leaf activity complement |

Metadata records dimension, logical height, Morton/Hilbert order, root origin,
axes and side length, root-side boundary zones, `periodic_mask`, balance mode,
generation, and the writer rank count. Bit `axis` in `periodic_mask` pairs the
two ends of that root axis. Version-1 archives remain readable and imply a zero
mask; version 2 requires an explicit valid mask. Runtime Array metadata carries row partitions, types
and byte order. Internal nodes, ghosts, expanded coordinates and faces are not
stored. Logical payload is 13 bytes/leaf in 2D and 17 in 3D, before HDF5 and
array metadata or compression. Cost depends on actual leaves, not finest-grid
volume. Writing validates the declared balance mode across both ordinary and
periodic contacts. Periodic incidence bits and paired faces are reconstructed,
not added to the per-leaf archive payload.

`CartesianTreeMesh<dim>::ReadArchive(context, serializer, "tree", holes,
partition, &balanceMode)` validates the schema and tree cover/balance, then
reconstructs the owned tree, closure and canonical conforming/periodic faces. HDF5 supports the
saved distribution (`ArrayGlobalOffset_Unknown`) or a contiguous even split
(`ArrayGlobalOffset_EvenSplit`), including a different number of ranks. Per-rank
JSON requires the original rank arrangement. The output hole array is assigned
only after successful reconstruction.

`mesh.WriteVTKHDF(filename, series, time, cellArrays, holes, includeHoles,
settings)` emits Quad4/Hex8 leaf boxes. `cellArrays` is a `VTKHDFArrayList` of
named host `Array<real>` values; each has owned-cell rows and any positive fixed
component width. Visualization expands only local leaf corners. Its geometry
is intentionally larger than the compact archive. It displays material boxes:
periodic images are not duplicated or folded onto the canonical seam plane.
The compact archive carries the periodic restart topology; visualization cells
do not encode a solver's periodic face association.

## Posed UnstructuredMesh

Include `Geom/IO/PosedMeshOutput.hpp`. Write the material reference once using
`UnstructuredMesh::WriteNativeArchive`. Capture its output order once with
`PosedMeshOutput::Capture(reference)`. For each pose:

```cpp
auto frame = output.Prepare(currentMesh, pose, holes, cellArrays, nodeArrays);
frame.WriteArchive(serializer, "frame", "reference.h5#mesh", time);
frame.WriteVTKHDF(filename, series, time, includeHoles, settings);
```

The mesh coordinates remain in the reference material frame. `pose` is the
total reference-to-world rigid transformation. Do not also move the stored
coordinates. Repartitioning is supported: Runtime ID transfers restore the
captured cell/node order without replicating a global ID map. Routes are cached
until mesh publication changes; the new publication must preserve the exact
reference coordinates, element types and node cones. Remeshing requires a new
capture. Capture is currently limited to nonperiodic P1 meshes.

`DNDS.PosedMeshFrame` version 1 stores the canonical exact pose, time, reference
locator and mesh namespace, one hole array, and optional named cell/node arrays.
Cell/node IDs and geometry are not repeated. The referenced native archive
must use the capture's owned order; the caller keeps that file available.
This is an output frame format, not an overset-manager restart checkpoint.

VTKHDF frames use relative external links to content-addressed reference Points
and topology files. Keep these shared files beside the frames when moving or
sharing them. Coordinates and topology are reused across poses and compute
repartitioning; each frame writes user arrays and pose metadata. User arrays
are emitted as supplied, without implicit vector/tensor rotation.

Standard UnstructuredGrid VTKHDF does not define a rigid-pose transform.
An ordinary reader therefore displays reference coordinates. Use
`DNDSR.Geom.posed_vtkhdf.read_posed_vtkhdf(path)` to apply the exact rational
`DNDS_PoseCanonical` metadata to the reference Points for display. The helper
requires optional VTK, NumPy and h5py, validates the pose and returns a
`vtkUnstructuredGrid`. Its conversion to display coordinates uses fp64; it
does not replace the exact geometry used by overset decisions.
The DNDS/Geom Python bindings suffice: importing Geom does not load CFV,
EulerP or Cauchy. Those modules load on explicit use in a full installation.

Both writers retain `Hole` as CellData. Setting `includeHoles=false` adds the
standard `vtkGhostType` HIDDENCELL bit (32), preserving full topology and field
alignment. The companion reader's `include_holes=True/False` can override that
bit. Other ghost bits are preserved. A consumer may also explicitly threshold
`Hole` if its renderer does not honor ghost visibility.

Output calls are collective, CPU-only and serialized by the caller. Their
temporary geometry and transfers scale with local reference/current rows plus
communication partners and ranks. A fixed reference output partition may
become less balanced than the current compute partition; capture it after a
reasonable initial partition. Archive and visualization timing should be
measured separately from overset updates.
