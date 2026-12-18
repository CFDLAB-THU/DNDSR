"""Unified mesh helpers for reading, preparing, and serializing meshes.

See ``docs/dev/mesh_helpers_design.md`` for the design document.

Public API
----------
read_mesh           -- any source (CGNS / DNDSR H5) to distributed mesh
prepare_mesh        -- distributed mesh to solver-ready (faces, ghost N2CB, ...)
build_bnd_mesh      -- extract boundary surface mesh
build_fv            -- finite volume construction
serialize_mesh      -- write partitioned mesh to H5
mesh_h5_path        -- build conventional H5 filename

Backward-compatible wrappers (deprecated)
-----------------------------------------
create_mesh_from_CGNS  -- calls read_mesh + prepare_mesh
create_bnd_mesh        -- calls build_bnd_mesh
default_serializer_factory
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from typing import Callable

from DNDSR import DNDS, Geom


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class MeshReadResult:
    """Result of :func:`read_mesh`; native input retains a serial output adapter."""

    mesh: Geom.UnstructuredMesh
    # Native input uses an output-only adapter.
    reader: Geom.UnstructuredMeshSerialRW | None
    name_to_id: Geom.AutoAppendName2ID | None  # None for H5 modes


@dataclasses.dataclass
class BndMeshResult:
    """Result of :func:`build_bnd_mesh`."""

    mesh_bnd: Geom.UnstructuredMesh
    reader_bnd: Geom.UnstructuredMeshSerialRW | None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_PARTITION_OPTIONS: dict = {
    "metisType": "KWAY",
    "metisUfactor": 20,
    "metisSeed": 0,
    "metisNcuts": 3,
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def default_serializer_factory() -> DNDS.Serializer.SerializerFactory:
    """Create an H5 SerializerFactory with sensible defaults."""
    fac = DNDS.Serializer.SerializerFactory()
    settings = fac.to_dict()
    settings.update(
        {
            "type": "H5",
            "hdfDeflateLevel": 0,
            "hdfChunkSize": 0,
            "hdfCollOnMeta": False,
            "hdfCollOnData": False,
            "jsonBinaryDeflateLevel": 5,
            "jsonUseCodecOnUInt8": True,
        }
    )
    fac.from_dict(settings)
    return fac


def mesh_h5_path(
    base: str, mpi_size: int, elevation: str = "", bisect: int = 0
) -> str:
    """Build the conventional H5 filename for a partitioned mesh.

    Convention: ``{base}_part_{mpi_size}[_elevated][_bisectN].dnds.h5``
    """
    name = f"{base}_part_{mpi_size}"
    if elevation == "O2":
        name += "_elevated"
    if bisect > 0:
        name += f"_bisect{bisect}"
    name += ".dnds.h5"
    return name


def _detect_read_mode(mesh_file: str) -> str:
    """Infer read mode from file extension."""
    if mesh_file.endswith(".dnds.h5"):
        return "h5"
    if mesh_file.endswith(".cgns"):
        return "cgns"
    raise ValueError(
        f"Cannot auto-detect read mode for '{mesh_file}'. "
        "Pass read_mode='cgns' or read_mode='h5' explicitly."
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _native_authority(mesh: Geom.UnstructuredMesh) -> bool:
    """Agree the dispatch branch before entering different collective paths."""
    import numpy as np
    mode = np.array(int(mesh.has_native_state), dtype=np.int32)
    lower, upper = np.zeros((), dtype=np.int32), np.zeros((), dtype=np.int32)
    mpi = mesh.getMPI()
    DNDS.MPI.Allreduce(mode, lower, "MPI_MIN", mpi)
    DNDS.MPI.Allreduce(mode, upper, "MPI_MAX", mpi)
    if int(lower) != int(upper):
        raise ValueError("Native mesh authority differs across ranks")
    if not bool(mode):
        raise ValueError("native mesh authority is required")
    return True


def read_mesh(
    mesh_file: str,
    mpi: DNDS.MPIInfo,
    dim: int,
    *,
    periodic_geometry: dict | None = None,
    periodic_tolerance: float = 1e-9,
    read_mode: str | None = None,
    partition_options: dict | None = None,
    elevation: str = "",
    bisect: int = 0,
    serializer_factory: DNDS.Serializer.SerializerFactory | None = None,
    native: bool = True,
    cell_layers: int = 1,
    complete_node_star: bool = False,
) -> MeshReadResult:
    """Read a mesh from any supported source and distribute it.

    Auto-detects read mode from file extension when *read_mode* is ``None``:

    * ``.cgns`` -- serial CGNS read + Metis partition
    * ``.dnds.h5`` -- distributed H5 read (even-split + ParMetis)

    Returns a :class:`MeshReadResult` with the distributed mesh (ghost cells
    built, local indices).  The mesh is **not** solver-ready: call
    :func:`prepare_mesh` next. Native construction is the default and the
    returned reader is an output-only adapter. ``prepare_mesh`` updates the same
    facade; ``prepare_native_mesh`` remains the explicitly detached variant.
    Native CGNS retains BC names on every rank. None selects the former helper's
    default periodic frames; an explicit dictionary overrides those frames.
    Omitted partition_options retains the former KWAY defaults. Explicit RB
    and KWAY both use reader-owned ingress, matching the C++ source helper's
    serial METIS policy. Partition precedes optional refinement;
    edgeWeightMethod=1 enables physical face-diameter weights. Native
    H5 reads a full native archive or decodes legacy primary records directly
    into native arrays, preserving saved ownership and original IDs unless
    partition_options explicitly requests graph repartitioning.
    All ranks must supply the same helper options and participate in calls.
    """
    import numpy as np
    enabled = np.array(int(bool(native)), dtype=np.int32)
    allowed = np.zeros((), dtype=np.int32)
    DNDS.MPI.Allreduce(enabled, allowed, "MPI_MIN", mpi)
    if not int(allowed):
        raise ValueError(
            "native=False is retired; use Runtime mesh inputs or the one-way archive decoder")
    if elevation not in ("", "O2") or not 0 <= bisect <= 4 or (elevation == "O2" and bisect):
        raise ValueError(
            "Use elevation='' or 'O2', bisect=0..4, without combining O2 and bisection")
    mode = read_mode or _detect_read_mode(mesh_file)
    if mode == "cgns":
        if partition_options is None:
            partition_options = dict(_DEFAULT_PARTITION_OPTIONS)
        if periodic_geometry is None:
            periodic_geometry = {"translation1": [1, 0, 0], "rotationCenter1": [
                0, 0, 0], "eulerAngles3": [0, 0, 0]}
        if serializer_factory is not None:
            raise ValueError(
                "serializer_factory applies to native H5 archives only")
        mesh, names = Geom.read_native_cgns_with_names(
            mpi, mesh_file, dim, cell_layers=cell_layers, complete_node_star=complete_node_star,
            periodic_geometry=periodic_geometry, periodic_tolerance=periodic_tolerance,
            reader_owned=True)
    elif mode == "h5":
        if periodic_geometry is not None or periodic_tolerance != 1e-9:
            raise ValueError(
                "Native archive retains its saved periodic geometry; overrides are unsupported")
        if complete_node_star:
            raise ValueError(
                "Native archive preserves its saved node-star requirement; complete_node_star cannot override it")
        factory = serializer_factory or default_serializer_factory()
        base = mesh_file[:-len(".dnds.h5")
                         ] if mesh_file.endswith(".dnds.h5") else mesh_file
        mesh = Geom.read_native_archive_file(mpi, factory, base, ghost_layers=cell_layers,
                                             partition_options=partition_options)
        # Already applied by the collective file helper.
        partition_options = None
        if mesh.getDim() != dim:
            raise ValueError(
                "Native archive dimension differs from requested dim")
        names = None
    else:
        raise ValueError(f"Unknown read_mode: {mode!r}")
    if partition_options is not None:
        allowed = {*_DEFAULT_PARTITION_OPTIONS, "edgeWeightMethod"}
        if set(partition_options) - allowed:
            raise ValueError(
                f"Unknown native partition options: {set(partition_options) - allowed}")
        mesh = Geom.partition_native_mesh(
            mesh, **partition_options, ghost_layers=cell_layers)
    if elevation == "O2" and not mesh.IsO2():
        mesh = Geom.elevate_native_mesh(
            mesh, cell_layers, complete_node_star, preserve_original_ids=True)
    for _ in range(bisect):
        if not mesh.IsO2():
            mesh = Geom.elevate_native_mesh(
                mesh, cell_layers, complete_node_star, preserve_original_ids=True)
        mesh = Geom.bisect_native_mesh(mesh, cell_layers, complete_node_star)
    return MeshReadResult(mesh, Geom.UnstructuredMeshSerialRW(mesh, 0), names)


def prepare_mesh(
    mesh: Geom.UnstructuredMesh,
    reader: Geom.UnstructuredMeshSerialRW | None,
    *,
    ghost_layers: int = 1,
    reorder_parts: int = 1,
    reorder_inner_parts: int = 1,
    build_serial_out: bool = True,
    wall_dist_predicate: Callable[[int], bool] | None = None,
    wall_dist_options: dict | None = None,
    coord_scale: float = 1.0,
    coord_rot_z_deg: float = 0.0,
    rectify_near_plane: int = 0,
    rectify_threshold: float = 1e-12,
) -> None:
    """Prepare a distributed mesh for solver use (mutates *mesh* in place).

    Owned cell permutation precedes face construction; one final assembly
    provides facial closure and complete owned-node stars. Coordinate transforms
    precede optional wall distance and serial output. All ranks supply matching
    options. Active reads reject in-place publication; release them first.
    """
    _native_authority(mesh)
    if reader is None:
        reader = Geom.UnstructuredMeshSerialRW(mesh, 0)
    import numpy as np
    mismatch = np.array(int(reader.mesh is not mesh), dtype=np.int32)
    any_mismatch = np.zeros((), dtype=np.int32)
    DNDS.MPI.Allreduce(mismatch, any_mismatch, "MPI_MAX", mesh.getMPI())
    if int(any_mismatch):
        raise ValueError(
            "Preparation output adapter must belong to the same mesh on every rank")
    Geom.prepare_native_mesh_setup(mesh, reorder_parts, reorder_inner_parts,
                                   ghost_layers, in_place=True)
    _apply_coord_transforms(
        mesh, coord_scale, coord_rot_z_deg, rectify_near_plane, rectify_threshold)
    if wall_dist_options is not None and wall_dist_predicate is None:
        raise ValueError("wall_dist_options requires wall_dist_predicate")
    if wall_dist_predicate is not None:
        opts = Geom.UnstructuredMesh.WallDistOptions()
        if isinstance(wall_dist_options, Mapping):
            for key, value in wall_dist_options.items():
                if not hasattr(opts, key):
                    raise ValueError(f"Unknown wall distance option: {key}")
                setattr(opts, key, value)
        elif wall_dist_options is not None:
            opts = wall_dist_options
        mesh.BuildNodeWallDist(wall_dist_predicate, opts)
    if build_serial_out:
        reader.BuildSerialOut()
    return


def prepare_native_mesh(
    mesh: Geom.UnstructuredMesh,
    *,
    ghost_layers: int = 1,
    partition_options: dict | None = None,
    reorder_parts: int | None = None,
    reorder_inner_parts: int = 1,
    edges: bool = False,
    wall_dist_predicate: Callable[[int], bool] | None = None,
    wall_dist_options: dict | None = None,
    coord_scale: float = 1.0,
    coord_rot_z_deg: float = 0.0,
    rectify_near_plane: int = 0,
    rectify_threshold: float = 1e-12,
) -> Geom.UnstructuredMesh:
    """Return native face topology with optional transforms and wall vectors.

    Retain the returned facade. Source topology/geometry remain unchanged.
    All ranks must supply identical options and participate in this collective.
    This explicit route uses existing ownership and does not build legacy serial
    output caches. Explicit partition_options requests KWAY facial partitioning;
    explicit reorder_parts requests a rank-local permutation before final face
    construction. Owned setup assembles once; source reads remain valid. Allocate external
    solver fields after this helper; fields on the input stay source-associated.
    Use native output/archive APIs.
    """
    if not _native_authority(mesh):
        raise ValueError("prepare_native_mesh requires native construction")
    if wall_dist_options is not None and wall_dist_predicate is None:
        raise ValueError("wall_dist_options requires wall_dist_predicate")
    if reorder_parts is None and reorder_inner_parts != 1:
        raise ValueError("reorder_inner_parts requires reorder_parts")
    prepared = mesh
    if partition_options is not None:
        allowed = {*_DEFAULT_PARTITION_OPTIONS, "edgeWeightMethod"}
        if set(partition_options) - allowed:
            raise ValueError(
                f"Unknown native partition options: {set(partition_options) - allowed}")
        prepared = Geom.partition_native_mesh(
            prepared, **partition_options, ghost_layers=ghost_layers)
    prepared = Geom.prepare_native_mesh_setup(prepared, reorder_parts or 0,
                                              reorder_inner_parts, ghost_layers, edges)
    _apply_coord_transforms(
        prepared, coord_scale, coord_rot_z_deg, rectify_near_plane, rectify_threshold)
    if wall_dist_predicate is not None:
        options = Geom.UnstructuredMesh.WallDistOptions()
        if isinstance(wall_dist_options, Mapping):
            for key, value in wall_dist_options.items():
                if not hasattr(options, key):
                    raise ValueError(f"Unknown wall distance option: {key}")
                setattr(options, key, value)
        elif wall_dist_options is not None:
            options = wall_dist_options
        prepared.BuildNodeWallDist(wall_dist_predicate, options)
    return prepared


def _apply_coord_transforms(
    mesh: Geom.UnstructuredMesh,
    scale: float,
    rot_z_deg: float,
    rectify_near_plane: int,
    rectify_threshold: float,
) -> None:
    """Apply coordinate transforms matching the C++ solver order."""
    if rot_z_deg == 0.0 and scale == 1.0 and rectify_near_plane == 0:
        return

    import math
    import numpy as np

    if rot_z_deg != 0.0:
        rz = rot_z_deg / 180.0 * math.pi
        c, s = math.cos(rz), math.sin(rz)
        rot_z = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
        mesh.apply_geometry_transform(rot_z)

    if scale != 1.0:
        mesh.apply_geometry_transform(np.eye(3), scale)

    if rectify_near_plane != 0:
        def rectify(c):
            if rectify_near_plane & 1:
                c[0] = 0.0 if abs(c[0]) < rectify_threshold else c[0]
            if rectify_near_plane & 2:
                c[1] = 0.0 if abs(c[1]) < rectify_threshold else c[1]
            if rectify_near_plane & 4:
                c[2] = 0.0 if abs(c[2]) < rectify_threshold else c[2]
        mesh.transform_coordinates(rectify)


def build_bnd_mesh(
    mesh: Geom.UnstructuredMesh,
    *,
    build_serial_out: bool | None = None,
) -> BndMeshResult:
    """Extract the boundary surface mesh from *mesh*.

    Native input returns a
    compact native boundary mesh with a native serial output adapter. Serial
    output preserves physical periodic images without a legacy mesh workspace.
    """
    _native_authority(mesh)
    mesh_bnd = Geom.extract_native_boundary(mesh)
    reader_bnd = Geom.UnstructuredMeshSerialRW(mesh_bnd, 0)
    if build_serial_out is not False:
        reader_bnd.BuildSerialOut()
    return BndMeshResult(mesh_bnd, reader_bnd)


def build_fv(
    mpi: DNDS.MPIInfo,
    mesh: Geom.UnstructuredMesh,
    settings: dict | None = None,
):
    """Construct a :class:`CFV.FiniteVolume` with the full 14-step pipeline.

    *settings* is merged into the default FV settings.  Returns the
    constructed ``FiniteVolume``.
    """
    from DNDSR import CFV

    fv = CFV.FiniteVolume(mpi, mesh)
    merged = fv.GetSettings()
    if settings is not None:
        merged.update(settings)
    if mpi.rank == 0:
        print(f"FV Settings: \n{merged}")
    fv.ParseSettings(merged)

    # Cell construction
    fv.SetCellAtrBasic()
    fv.ConstructCellVolume()
    fv.ConstructCellBary()
    fv.ConstructCellCent()
    fv.ConstructCellIntJacobiDet()
    fv.ConstructCellIntPPhysics()
    fv.ConstructCellAlignedHBox()
    fv.ConstructCellMajorHBoxCoordInertia()

    # Face construction
    fv.SetFaceAtrBasic()
    fv.ConstructFaceCent()
    fv.ConstructFaceArea()
    fv.ConstructFaceIntJacobiDet()
    fv.ConstructFaceIntPPhysics()
    fv.ConstructFaceUnitNorm()
    fv.ConstructFaceMeanNorm()

    fv.ConstructCellSmoothScale()
    fv.finalize_metrics()

    n_bytes = fv.getArrayBytes() / 1024**2
    n_bytes_mesh = mesh.getArrayBytes() / 1024**2
    if mpi.rank == 0:
        print(f"Bytes     : {n_bytes:.4g} MB")
        print(f"Bytes mesh: {n_bytes_mesh:.4g} MB")

    return fv


def serialize_mesh(
    mesh: Geom.UnstructuredMesh,
    output_path: str,
    mpi: DNDS.MPIInfo,
    *,
    serializer_factory: DNDS.Serializer.SerializerFactory | None = None,
) -> None:
    """Write a partitioned mesh to H5 for later distributed read.

    Native input writes the full native archive (all published families, IDs,
    companions and ancestry), readable with ``read_mesh(native=True)``. Boundary
    name dictionaries are separate MeshReadResult metadata and are not archived.
    Nonnative mesh input is rejected before creating output files.
    """
    _native_authority(mesh)
    if serializer_factory is None:
        serializer_factory = default_serializer_factory()
    if output_path.endswith(".dnds.h5"):
        output_path = output_path[:-len(".dnds.h5")]
    out_mod, _ = serializer_factory.ModifyFilePath(
        output_path, mpi, "part_%d", False)
    serializer = serializer_factory.BuildSerializer(mpi)
    serializer.OpenFile(out_mod, False)
    try:
        mesh.write_native_archive(serializer, "meshPart")
    finally:
        serializer.CloseFile()


# ---------------------------------------------------------------------------
# Backward-compatible wrappers (deprecated)
# ---------------------------------------------------------------------------

def create_mesh_from_CGNS(
    meshFile: str,
    mpi: DNDS.MPIInfo,
    dim: int = 2,
    periodic_tolerance: float = 1e-9,
    inner_process_parts: int = 1,
    second_level_parts: int = 1,
    periodic_geometry={
        "translation1": [1, 0, 0],
        "rotationCenter1": [0, 0, 0],
        "eulerAngles3": [0, 0, 0],
    },
    readMeshMode: str = "Serial",
    meshElevation: str = "",
    meshDirectBisect: int = 0,
    serializerFactory: DNDS.Serializer.SerializerFactory = None,
    outPltMode: str = "Serial",
):
    """Read and prepare a mesh.  Deprecated -- use :func:`read_mesh` + :func:`prepare_mesh`.

    Preserves the original signature and return type ``(mesh, reader, name2ID)``
    for backward compatibility.
    """
    # Map old readMeshMode names to new read_mode
    _mode_map = {
        "Serial": "cgns",
        "Parallel": "h5",
        "Distributed": "h5",
    }
    if readMeshMode not in _mode_map:
        raise ValueError(f"Unknown readMeshMode: {readMeshMode}")
    read_mode = _mode_map[readMeshMode]

    # For H5 Parallel / Distributed modes, build the conventional path
    # and factory the same way the old code did.
    if serializerFactory is None:
        serializerFactory = default_serializer_factory()

    h5_file = meshFile
    if readMeshMode in ("Parallel", "Distributed"):
        # The old code built the H5 path from the CGNS filename + suffixes.
        # Replicate that convention here.
        h5_file = (
            meshFile
            + "_part_"
            + f"{mpi.size}"
            + ("_elevated" if meshElevation == "O2" else "")
            + (f"_bisect{meshDirectBisect}" if meshDirectBisect > 0 else "")
        )

    result = read_mesh(
        h5_file if read_mode == "h5" else meshFile,
        mpi,
        dim,
        periodic_geometry=periodic_geometry if read_mode == "cgns" else None,
        periodic_tolerance=periodic_tolerance if read_mode == "cgns" else 1e-9,
        read_mode=read_mode,
        elevation=meshElevation,
        bisect=meshDirectBisect,
        serializer_factory=serializerFactory if read_mode == "h5" else None,
    )

    prepare_mesh(
        result.mesh,
        result.reader,
        reorder_parts=inner_process_parts,
        reorder_inner_parts=second_level_parts,
        build_serial_out=(outPltMode == "Serial"),
    )

    # Return the old-style tuple.  name_to_id is None for H5 modes
    # (was a bug in the old code -- UnboundLocalError).
    return result.mesh, result.reader, result.name_to_id


def create_bnd_mesh(
    mesh: Geom.UnstructuredMesh, outPltMode: str = "Serial"
):
    """Extract boundary mesh.  Deprecated -- use :func:`build_bnd_mesh`.

    Preserves the original return type ``(meshBnd, readerBnd)``.
    """
    result = build_bnd_mesh(mesh, build_serial_out=(outPltMode == "Serial"))
    return result.mesh_bnd, result.reader_bnd
