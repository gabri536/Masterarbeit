"""Runs several algorithms on the same random problem instances."""
from dataclasses import dataclass, field

import numpy as np

from recovery.algorithms import Algorithm
from recovery.problem import ProblemGenerator
from recovery.recording import Recorder, RecordingConfig, pad_curves
from recovery.utils.metrics import relative_error


@dataclass
class AlgorithmRun:
    final_errors: np.ndarray                      # (trials,)
    n_iter: np.ndarray                            # (trials,)
    converged: np.ndarray                         # (trials,) bool
    diverged: np.ndarray                          # (trials,) bool
    rel_error: np.ndarray                         # (trials, iters), NaN padded
    residual: np.ndarray                          # (trials, iters), NaN padded
    diagnostics: dict = field(default_factory=dict)   # name -> (trials, iters)
    iterates: dict = field(default_factory=dict)      # trial -> {name: array}

    def success_rate(self, tol: float) -> float:
        return float(np.mean(self.final_errors < tol))

    def curve_arrays(self) -> dict[str, np.ndarray]:
        """Everything except iterates, flat, ready for np.savez."""
        out = {k: getattr(self, k) for k in
               ("final_errors", "n_iter", "converged", "diverged", "rel_error", "residual")}
        out.update({f"diag_{k}": v for k, v in self.diagnostics.items()})
        return out


class Simulation:

    def __init__(self, algorithms: dict[str, Algorithm], trials: int,
                 recording: RecordingConfig | None = None):
        self.algorithms = algorithms
        self.trials = trials
        self.recording = recording or RecordingConfig()

    def run(self, generator: ProblemGenerator, seed) -> dict[str, AlgorithmRun]:
        rng = np.random.default_rng(seed)
        collected = {name: {"final": [], "n_iter": [], "conv": [], "div": [], "err": [], "res": [],
                            "diag": {}, "iterates": {}} for name in self.algorithms}

        for t in range(self.trials):
            problem = generator.sample(rng)
            for name, alg in self.algorithms.items():
                rec = Recorder(problem, self.recording, trial=t)
                result = alg.solve(problem, rec)
                c = collected[name]
                c["final"].append(relative_error(result.X, problem.Z))
                c["n_iter"].append(result.n_iter)
                c["conv"].append(result.converged)
                c["div"].append(result.diverged)
                c["err"].append(rec.rel_error)
                c["res"].append(rec.residual)
                for key, values in rec.diag.items():
                    c["diag"].setdefault(key, []).append(values)
                its = rec.iterate_arrays()
                if its is not None:
                    c["iterates"][t] = its

        return {name: AlgorithmRun(
                    final_errors=np.array(c["final"]),
                    n_iter=np.array(c["n_iter"]),
                    converged=np.array(c["conv"]),
                    diverged=np.array(c["div"]),
                    rel_error=pad_curves(c["err"]),
                    residual=pad_curves(c["res"]),
                    diagnostics={k: pad_curves(v) for k, v in c["diag"].items()},
                    iterates=c["iterates"])
                for name, c in collected.items()}
