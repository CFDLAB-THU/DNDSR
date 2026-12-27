"""The Python run entry shares accepted-step, restart and output handling."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from DNDSR import DNDS
from DNDSR.Cauchy import pyCauchy


@pytest.mark.mpi
def test_configured_run_and_resume(tmp_path):
    world = MPI.COMM_WORLD
    # Reverse control order to catch a hard-coded default communicator.
    group = world.Split(0, -world.rank)
    try:
        mpi = DNDS.MPIInfo(group.handle)
        folder = Path(group.bcast(str(tmp_path) if group.rank == 0 else None))
        mesh = Path(__file__).resolve().parents[2] / "data/mesh/IV10_20.cgns"
        case = {
            "defaults": {
                "mesh": {
                    "file": str(mesh), "dimension": 2,
                    "periodicLengths": [10, 10, 0],
                    "boundaryIds": {"PERIODIC_1": -1, "PERIODIC_1_DONOR": -4,
                                    "PERIODIC_2": -2, "PERIODIC_2_DONOR": -5},
                },
                "initialPrimitive": [1, 1, 1, 0, 1],
                "initialProfile": {"kind": "isentropicVortex", "strength": 1},
                "numerics": {"reconstruction": "constant", "limiter": "none"},
            },
            "domains": [{"name": "fluid"}],
            "time": {"method": "ssprk3", "steps": 2, "dt": 1e-5},
            "output": {"prefix": str(folder / "first"), "interval": 0,
                       "historyInterval": 1, "control": {"enabled": False}},
        }
        with pytest.raises(ValueError):
            pyCauchy(case if group.rank else {"bad": float("nan")}, mpi=mpi)
        if group.size > 1:
            with pytest.raises(ValueError, match="inconsistent restart"):
                pyCauchy(case, mpi=mpi, restart="invalid.h5" if group.rank else None)
        assert pyCauchy(case, mpi=mpi) == 0
        first = json.loads((folder / "first-summary.json").read_text())
        assert first["status"] == "target-reached"
        assert first["steps"] == 2
        assert first["time"] == pytest.approx(2e-5)
        case["output"]["prefix"] = str(folder / "second")
        path = folder / "resume.json"
        if group.rank == 0:
            path.write_text(json.dumps(case))
        group.Barrier()
        assert pyCauchy(path, mpi=mpi, restart=folder / "first-D0-final.h5") == 0
        second = json.loads((folder / "second-summary.json").read_text())
        assert second["status"] == "target-reached"
        assert second["time"] == pytest.approx(4e-5)
    finally:
        group.Free()


@pytest.mark.mpi
def test_accepted_boundary_snapshot_and_average_share_a_sample(tmp_path):
    """SSPRK3 has a stale last stage. Both consumers need the endpoint."""
    group = MPI.COMM_WORLD
    mpi = DNDS.MPIInfo(group.handle)
    folder = Path(group.bcast(str(tmp_path) if group.rank == 0 else None))
    mesh = Path(__file__).resolve().parents[2] / "data/mesh/UniformSquare_10.cgns"
    case = {
        "defaults": {
            "mesh": {"file": str(mesh), "dimension": 2, "boundaryIds": {"bc-2": 7}},
            "boundaries": {"7": {"kind": "extrapolate"}},
            "initialPrimitive": [1, 0.2, 0.1, 0, 1],
            "numerics": {"reconstruction": "gradient", "flux": "rusanov"},
        },
        "domains": [{"name": "first"}, {"name": "second"}],
        "time": {"method": "ssprk3", "steps": 1, "dt": 1e-5},
        "output": {
            "prefix": str(folder / "sample"),
            "interval": 1, "historyInterval": 1, "boundaryFacialFluxes": True,
            "statistics": {"enabled": True, "method": "cumulative"},
            "control": {"enabled": False},
        },
    }
    assert pyCauchy(case, mpi=mpi) == 0
    for domain in range(2):
        with h5py.File(folder / f"sample-D{domain}-S1_bnd.vtkhdf", "r") as snapshot:
            metadata = snapshot["VTKHDF/FieldData"]
            assert metadata["flux_evaluation_time"][()].item() == pytest.approx(1e-5)
            cells = snapshot["VTKHDF/CellData"]
            instantaneous = [key for key in cells if key.startswith("flux_") and key.endswith("_facial")]
            assert len(instantaneous) == 5
            for key in instantaneous:
                np.testing.assert_allclose(cells["mean_" + key][()], cells[key][()], atol=1e-14, rtol=1e-13)
