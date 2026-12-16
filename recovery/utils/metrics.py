"""Evaluation helpers: errors, success rates, phase transitions, gamma fits."""
import numpy as np


def relative_error(X: np.ndarray, Z: np.ndarray) -> float:
    return float(np.linalg.norm(X - Z) / np.linalg.norm(Z))


def success_rate(errors: np.ndarray, tol: float) -> float:
    return float(np.mean(np.asarray(errors) < tol))


def transition_point(m_values, rate, level=0.5):
    """Smallest m where the success rate crosses `level` (linear interpolation)."""
    above = np.where(rate >= level)[0]
    if len(above) == 0:
        return np.nan
    k = above[0]
    if k == 0:
        return float(m_values[0])
    m0, m1, p0, p1 = m_values[k - 1], m_values[k], rate[k - 1], rate[k]
    return float(m0 + (level - p0) * (m1 - m0) / (p1 - p0))


def support_overlap(S: np.ndarray | None, S_true: np.ndarray) -> int:
    """|S ∩ S_true|; for S = None (no support restriction) the whole true support is 'found'."""
    if S is None:
        return len(S_true)
    return len(np.intersect1d(S, S_true))
