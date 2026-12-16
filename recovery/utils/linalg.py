import numpy as np


def is_symmetric(M: np.ndarray, tol: float = 1e-10) -> bool:
    return M.ndim == 2 and M.shape[0] == M.shape[1] and np.allclose(M, M.T, atol=tol)


def best_supports(M: np.ndarray, s: int) -> np.ndarray:
    k = s - 1
    n = M.shape[0]
    if k == 0:
        return np.empty((n, 0), dtype=int)
    A = np.abs(M).astype(float)
    np.fill_diagonal(A, -np.inf)
    return np.argpartition(-A, k - 1, axis=1)[:, :k]


def low_rank_projection(M: np.ndarray, r: int) -> np.ndarray:

    if r >= M.shape[0]:
        return M.copy()
    w, V = np.linalg.eigh(M)
    idx = np.argsort(-np.abs(w))[:r]
    return (V[:, idx] * w[idx]) @ V[:, idx].T


def restrict(M: np.ndarray, S: np.ndarray) -> np.ndarray:
    H = np.zeros_like(M)
    idx = np.ix_(S, S)
    H[idx] = M[idx]
    return H


def restricted_low_rank(M: np.ndarray, S: np.ndarray, r: int) -> np.ndarray:
    H = np.zeros_like(M)
    idx = np.ix_(S, S)
    H[idx] = low_rank_projection(M[idx], r)
    return H


def random_symmetric(n, rng):
    G = rng.standard_normal((n, n))
    return (G + G.T) / 2
