from recovery.algorithms.base import ALGORITHMS, Algorithm, SolveResult, build_algorithm, register

# importing the modules registers the algorithms
from recovery.algorithms import iht  # noqa: F401
from recovery.algorithms import wirtinger_flow

__all__ = ["ALGORITHMS", "Algorithm", "SolveResult", "build_algorithm", "register"]
