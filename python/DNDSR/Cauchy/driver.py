"""Python entry to the native Cauchy run controller."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping

from DNDSR import DNDS
from ._ext.cauchy_pybind11 import _run_configured


def pyCauchy(config, *, mpi=None, restart=None, means_only=False) -> int:
    """Run a case collectively with the native steering, retry and output policy.

    Pass a JSON filename or mapping, the same on all members of the supplied
    DNDS.MPIInfo. The default communicator is MPI.COMM_WORLD. Paths inside
    the case remain relative to the working directory. The caller owns MPI
    and process signals. The native solver releases the GIL during the run.

    Returns the executable status code. A solver failure after distributed
    setup begins is fatal to the supplied communicator. Use Simulation for
    interactive accepted-state stepping and explicit retry handling.
    """
    from mpi4py import MPI

    if mpi is None:
        mpi = DNDS.MPIInfo()
        mpi.setWorld()
    comm = MPI.Comm.fromhandle(mpi.comm())
    # Python conversion can fail on just one process. Agree before peers can
    # enter native config resolution or take different checkpoint branches.
    error = ""
    checkpoint = ""
    try:
        mapping = isinstance(config, Mapping)
        source = json.dumps(dict(config), allow_nan=False) if mapping else os.fsdecode(config)
        checkpoint = "" if restart is None else os.fsdecode(restart)
        source.encode("utf-8")
        checkpoint.encode("utf-8")
        means_only = bool(means_only)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        means_only = False
    root = comm.bcast((checkpoint, means_only) if comm.rank == 0 else None)
    if not comm.allreduce(not error and root == (checkpoint, means_only), op=MPI.LAND):
        raise ValueError(error or "Invalid Cauchy input or inconsistent restart options across ranks")
    return _run_configured(mpi, source, not mapping, checkpoint, means_only)
