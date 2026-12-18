"""Read reference-sharing rigid-mesh VTKHDF frames.

VTKHDF has no unstructured rigid-transform property. DNDS stores the reference
Points and an exact pose in FieldData; this reader applies it once. Ordinary
VTK readers show the reference mesh. User arrays retain their supplied values
and components (no implicit vector/tensor transformation).
"""
from fractions import Fraction
from pathlib import Path


def decode_pose(encoded):
    """Return the validated exact 3x3 rotation and translation coefficients."""
    if isinstance(encoded, bytes):
        encoded = encoded.decode("ascii")
    if len(encoded) > 1024 * 1024:
        raise ValueError("pose encoding is too large")
    values = [Fraction(s) for s in encoded.splitlines()]
    if len(values) != 12:
        raise ValueError("pose must contain twelve rational coefficients")
    r = [values[3*i:3*i+3] for i in range(3)]
    for i in range(3):
        for j in range(3):
            if sum(r[i][k]*r[j][k] for k in range(3)) != int(i == j):
                raise ValueError("pose rotation is not orthogonal")
    det = sum(r[0][i]*(r[1][(i+1) % 3]*r[2][(i+2) % 3] -
                       r[1][(i+2) % 3]*r[2][(i+1) % 3]) for i in range(3))
    if det != 1:
        raise ValueError("pose rotation is not proper")
    return values


def read_posed_vtkhdf(filename, *, include_holes=None):
    """Read one DNDS frame into a world-coordinate vtkUnstructuredGrid.

    Requires optional vtk, numpy and h5py. ``include_holes=None`` respects the
    file setting; True/False overrides only the HIDDENCELL bit. Geometry links
    must stay beside the frame at their recorded relative paths.
    """
    import h5py
    import numpy as np
    from vtkmodules.vtkIOHDF import vtkHDFReader
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    from vtkmodules.util.numpy_support import vtk_to_numpy, numpy_to_vtk

    filename = str(Path(filename).resolve())
    with h5py.File(filename, "r") as f:
        fields = f["VTKHDF/FieldData"]
        if np.asarray(fields["DNDS_PosedFormatVersion"]).tolist() != [1]:
            raise ValueError("unsupported DNDS posed VTKHDF version")
        coefficients = decode_pose(fields["DNDS_PoseCanonical"][0])
        expected = int(np.sum(f["VTKHDF/NumberOfCells"][...]))
    reader = vtkHDFReader()
    reader.SetFileName(filename)
    errors = []
    reader.AddObserver(
        "ErrorEvent", lambda *_: errors.append("VTKHDF reader error"))
    reader.Update()
    source = reader.GetOutput()
    if errors or not isinstance(source, vtkUnstructuredGrid) or source.GetNumberOfCells() != expected:
        raise ValueError("invalid or unreadable VTKHDF mesh")
    result = vtkUnstructuredGrid()
    result.ShallowCopy(source)
    values = np.asarray([float(x) for x in coefficients])
    points = vtkPoints()
    world = vtk_to_numpy(source.GetPoints().GetData()
                         ) @ values[:9].reshape(3, 3).T + values[9:]
    points.SetData(numpy_to_vtk(np.ascontiguousarray(world), deep=True))
    result.SetPoints(points)
    if include_holes is not None:
        data = result.GetCellData()
        holes = data.GetArray("Hole")
        if holes is None:
            raise ValueError("posed frame lacks Hole cell array")
        mask = vtk_to_numpy(holes)
        if np.any((mask != 0) & (mask != 1)):
            raise ValueError("Hole must be binary")
        old = data.GetArray("vtkGhostType")
        ghosts = np.zeros(
            len(mask), dtype=np.uint8) if old is None else vtk_to_numpy(old).copy()
        ghosts &= np.uint8(255 ^ 32)
        if not include_holes:
            ghosts[mask != 0] |= 32
        array = numpy_to_vtk(ghosts, deep=True)
        array.SetName("vtkGhostType")
        data.AddArray(array)
    return result
