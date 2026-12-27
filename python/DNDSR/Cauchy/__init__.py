"""Cauchy CPU solver and finite-volume operators over shared native fields."""

from DNDSR._loader import preload

preload("cauchy")

from ._ext.cauchy_pybind11 import Domain, Simulation, StepResult, InterfaceDiagnostics, NonlinearIterationReport, PhysicalStepLimit, DerivedFields, DerivedQuantity, CheckpointLoadMode
from ._ext.cauchy_pybind11 import (EquationDofs, FiniteVolumeOperators, AuxiliaryRequest,
                                  AuxiliaryValues, MeanGradients, Workspace,
                                  MeanWorkspace, DiagonalStorage, OffDiagonalStorage,
                                  LinearRegion, JacobianPreparation, LinearProblem,
                                  MatrixTableLayout, MatrixTableOptions, LinearIndexStorage, LinearMatrixOptions,
                                  LinearSolveSettings, LinearExecution, LinearExecutionStreams, LinearIterationReport, LinearStop,
                                  DofLinearSolver, DofSGSIteration,
                                  NonlinearSolveControl, NonlinearStageSolver, NonlinearSession,
                                  PolynomialMultigrid, FASOperation, EquationOperations)

__all__ = ["Domain", "Simulation", "StepResult", "InterfaceDiagnostics", "NonlinearIterationReport", "PhysicalStepLimit", "DerivedFields", "DerivedQuantity", "CheckpointLoadMode"]
__all__ += ["EquationDofs", "FiniteVolumeOperators", "AuxiliaryRequest", "AuxiliaryValues",
            "MeanGradients", "Workspace", "MeanWorkspace",
            "DiagonalStorage", "OffDiagonalStorage", "LinearRegion",
            "JacobianPreparation", "LinearProblem", "LinearSolveSettings",
            "MatrixTableLayout", "MatrixTableOptions", "LinearIndexStorage", "LinearMatrixOptions",
            "LinearExecution", "LinearExecutionStreams", "LinearIterationReport", "LinearStop", "DofLinearSolver",
            "DofSGSIteration", "NonlinearSolveControl", "NonlinearStageSolver", "NonlinearSession",
            "PolynomialMultigrid", "FASOperation", "EquationOperations"]

from .driver import pyCauchy

__all__.append("pyCauchy")

from .implicit import advance_domain, solve_single_stage, apply_v_cycle
from .ditr import DITREquations
from .serialized_equations import BDFEquations, DIRKEquations

__all__ += ["advance_domain", "solve_single_stage", "apply_v_cycle", "DITREquations"]

__all__ += ["BDFEquations", "DIRKEquations"]
