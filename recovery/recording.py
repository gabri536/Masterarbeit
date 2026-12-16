"""Per-iteration recording of errors, projection diagnostics and full iterates."""
from dataclasses import asdict, dataclass, field

import numpy as np

from recovery.utils.metrics import support_overlap

ITERATE_MODES = ("none", "selected", "all")


@dataclass
class RecordingConfig:
    errors: bool = True              # relative error + residual per iteration (cheap)
    diagnostics: bool = False        # support overlaps and projection norms per iteration
    iterates: str = "none"           # none | selected | all  -> full n x n matrices
    trials: list = field(default_factory=lambda: [0])   # used when iterates == "selected"
    every: int = 1                   # keep every k-th iterate
    dtype: str = "float32"           # storage precision of iterates

    def __post_init__(self):
        if self.iterates not in ITERATE_MODES:
            raise ValueError(f"recording.iterates must be one of {ITERATE_MODES}")

    @classmethod
    def from_dict(cls, d: dict | None) -> "RecordingConfig":
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)

    def wants_iterates(self, trial: int) -> bool:
        return self.iterates == "all" or (self.iterates == "selected" and trial in self.trials)


def _pad_supports(supports: list, n: int) -> np.ndarray:
    """Ragged list of index arrays (or None) -> int array padded with -1 (None -> all -1)."""
    width = max([len(S) for S in supports if S is not None], default=0)
    out = -np.ones((len(supports), max(width, 1)), dtype=int)
    for k, S in enumerate(supports):
        if S is not None:
            out[k, :len(S)] = S
    return out


class Recorder:
    """Collects data for one (algorithm, problem, trial). Algorithms call `step` once per iteration."""

    def __init__(self, problem, config: RecordingConfig | None = None, trial: int = 0):
        self.problem = problem
        self.config = config or RecordingConfig()
        self.keep_iterates = self.config.wants_iterates(trial)
        self.rel_error: list[float] = []
        self.residual: list[float] = []
        self.diag: dict[str, list] = {}
        self.iterates: dict[str, list] = {}

    def step(self, k: int, X: np.ndarray, rel_error: float, residual: float, **parts):
        """`parts` are named intermediate results: np.ndarray or ProjectionOutput (e.g. grad=, head=, tail=)."""
        cfg = self.config
        if cfg.errors:
            self.rel_error.append(rel_error)
            self.residual.append(residual)

        if cfg.diagnostics:
            for name, part in parts.items():
                if hasattr(part, "support"):
                    self.diag.setdefault(f"{name}_overlap", []).append(
                        support_overlap(part.support, self.problem.support))
                    self.diag.setdefault(f"{name}_size", []).append(
                        self.problem.n if part.support is None else len(part.support))
                    self.diag.setdefault(f"{name}_norm", []).append(np.linalg.norm(part.matrix))

        if self.keep_iterates and k % cfg.every == 0:
            self.iterates.setdefault("iteration", []).append(k)
            self.iterates.setdefault("X", []).append(X.astype(cfg.dtype))
            for name, part in parts.items():
                matrix = getattr(part, "matrix", part)
                if matrix is X:          # e.g. IHT: tail output == X_k -> don't store twice
                    name = "X"
                else:
                    self.iterates.setdefault(name, []).append(np.asarray(matrix).astype(cfg.dtype))
                if hasattr(part, "support"):
                    self.iterates.setdefault(f"{name}_support", []).append(part.support)

    def iterate_arrays(self) -> dict[str, np.ndarray] | None:
        if not self.keep_iterates:
            return None
        out = {}
        for key, values in self.iterates.items():
            out[key] = _pad_supports(values, self.problem.n) if key.endswith("_support") else np.array(values)
        out["Z"] = self.problem.Z
        out["true_support"] = self.problem.support
        return out


def pad_curves(curves: list[list[float]]) -> np.ndarray:
    """Ragged per-trial curves -> (trials, max_len) array padded with NaN."""
    length = max((len(c) for c in curves), default=0)
    out = np.full((len(curves), length), np.nan)
    for t, c in enumerate(curves):
        out[t, :len(c)] = c
    return out
