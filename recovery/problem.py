from dataclasses import dataclass

import numpy as np

class GaussianMeasurement:

    def __init__(self, A: np.ndarray):
        self.m, self.n = A.shape[0], A.shape[1]
        self._A_flat = A.reshape(self.m, -1)

    @classmethod
    def random(cls, m: int, n: int, rng: np.random.Generator) -> "GaussianMeasurement":
        return cls(rng.standard_normal((m, n, n)) / np.sqrt(m))

    def measure(self, X: np.ndarray) -> np.ndarray:
        return self._A_flat @ X.ravel()

    def adjoint(self, u: np.ndarray) -> np.ndarray:
        G = (u @ self._A_flat).reshape(self.n, self.n)
        return (G + G.T) / 2


@dataclass
class Problem:
    Z: np.ndarray
    support: np.ndarray
    op: GaussianMeasurement
    y: np.ndarray
    s: int
    r: int

    @property
    def n(self) -> int:
        return self.Z.shape[0]

    @property
    def m(self) -> int:
        return self.y.shape[0]


@dataclass
class ProblemGenerator:
    n: int
    m: int
    r: int
    s: int
    psd: bool = False

    def __post_init__(self):
        if not 1 <= self.r <= self.s <= self.n:
            raise ValueError("need 1 <= rank <= sparsity <= n")

    def solution(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        n, r, s = self.n, self.r, self.s
        S = rng.choice(n, size=s, replace=False)

        diagonal_entries = rng.uniform(0.5, 1.5, size=r)
        if not self.psd:
            diagonal_entries *= rng.choice([-1.0, 1.0], size=r)
        D = np.diag(diagonal_entries)

        U = np.zeros((n, r))
        U[S] = rng.standard_normal((s, r))

        Z = U @ D @ U.T
        return Z / np.linalg.norm(Z), np.sort(S)

    def sample(self, rng: np.random.Generator) -> Problem:
        Z, S = self.solution(rng)
        op = GaussianMeasurement.random(self.m, self.n, rng)
        return Problem(Z=Z, support=S, op=op, y=op.measure(Z), s=self.s, r=self.r)
