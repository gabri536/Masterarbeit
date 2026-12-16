from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from recovery.utils.linalg import best_supports, is_symmetric, restrict, restricted_low_rank

def _check_input(M: np.ndarray, s: int):
    if not is_symmetric(M):
        raise ValueError("Only symmetric matrices are allowed")
    if not 1 <= s <= M.shape[0]:
        raise ValueError("sparsity is not in 1 ... n")


def algorithm1_support(M: np.ndarray, s: int) -> np.ndarray:
    _check_input(M, s)
    n = M.shape[0]

    C = best_supports(M, s)
    C_tilde = np.column_stack((np.arange(n), C))
    c = np.linalg.norm(np.take_along_axis(M, C_tilde, axis=1), axis=1)

    R = np.argpartition(-c, s - 1)[:s]
    return np.union1d(R, C[R])


def algorithm2_support(M: np.ndarray, s: int) -> np.ndarray:
    _check_input(M, s)
    n = M.shape[0]

    S = np.column_stack((np.arange(n), best_supports(M, s)))
    j = np.argmax(np.linalg.norm(np.take_along_axis(M, S, axis=1), axis=1))
    return S[j]


def bisparse_support(M: np.ndarray, s: int) -> np.ndarray:
    _check_input(M, s)
    col_norms = np.linalg.norm(M, axis=0)
    return np.argpartition(-col_norms, s - 1)[:s]


@dataclass
class ProjectionOutput:
    matrix: np.ndarray
    support: np.ndarray | None


class Projection(ABC):

    name: str = ""     # config name
    label: str = ""    # display name for plots

    @abstractmethod
    def support(self, M: np.ndarray, s: int) -> np.ndarray | None:
        ...

    def __call__(self, M: np.ndarray, s: int, r: int | None = None) -> ProjectionOutput:
        S = self.support(M, s)
        if S is None:
            return ProjectionOutput(M, None)
        matrix = restrict(M, S) if r is None else restricted_low_rank(M, S, r)
        return ProjectionOutput(matrix, np.sort(S))

    def __repr__(self):
        return f"{type(self).__name__}()"


class IdentityHead(Projection):
    name = "identity"
    label = "Id"

    def support(self, M, s):
        return None


class Alg1Head(Projection):
    name = "alg1"
    label = "Algorithm 1"

    def support(self, M, s):
        return algorithm1_support(M, s)


class Alg2Head(Projection):
    name = "alg2"
    label = "Algorithm 2"

    def support(self, M, s):
        return algorithm2_support(M, s)


class BisparseTail(Projection):
    name = "bisparse"
    label = "bisparse tail"

    def support(self, M, s):
        return bisparse_support(M, s)


PROJECTIONS: dict[str, type[Projection]] = {
    cls.name: cls for cls in (IdentityHead, Alg1Head, Alg2Head, BisparseTail)
}
PROJECTIONS["none"] = IdentityHead   # legacy name


def get_projection(spec: "str | Projection") -> Projection:
    if isinstance(spec, Projection):
        return spec
    try:
        return PROJECTIONS[spec]()
    except KeyError:
        raise ValueError(f"unknown projection {spec!r}; known: {sorted(PROJECTIONS)}") from None
