"""DNDSR — Compact Finite Volume CFD framework.

Submodules:
    DNDS   — Core data structures, MPI arrays, serialization.
    Geom   — Unstructured mesh, CGNS I/O, partitioning.
    CFV    — Compact Finite Volume, variational reconstruction.
    Cauchy — Native finite-volume solver, domain orchestration, and implicit operators.
    EulerP — Legacy-experimental compressible Navier-Stokes evaluator (optional CUDA).
"""

from __future__ import annotations

from pathlib import Path
from importlib import import_module

from . import DNDS
from . import Geom

__all__ = ["DNDS", "Geom", "CFV", "EulerP"]

if any((Path(__file__).resolve().parent / "Cauchy" / "_ext").glob("cauchy_pybind11*.so")):
    __all__.append("Cauchy")


def __getattr__(name):
    """A Geom-only installation need not build solver/FV extensions.

    Preserve ``DNDSR.CFV`` and ``from DNDSR import CFV`` for full builds,
    while loading those optional native components only on explicit use.
    Import failures propagate for the component the caller actually requests.
    """
    if name in {"CFV", "EulerP", "Cauchy"} and name in __all__:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
