"""A few instances at one parameter point with full recording: compare iterates and projections."""
import numpy as np

from recovery.experiments.base import Experiment, register
from recovery.plotting.convergence import plot_convergence
from recovery.problem import ProblemGenerator
from recovery.simulation import Simulation


@register("single_run")
class SingleRunExperiment(Experiment):
    defaults = {
        "problem": {"n": 60, "m": 60, "s": 3, "r": 1, "psd": False},
        "trials": 1,
        "success_tol": 1e-4,
        "recording": {"errors": True, "diagnostics": True, "iterates": "all"},
    }
    plots = {"convergence": plot_convergence}
    default_plots = ["convergence", "iterates", "supports"]

    def run(self, store):
        cfg = self.cfg
        p = cfg["problem"]
        gen = ProblemGenerator(p["n"], p["m"], p["r"], p["s"], p.get("psd", False))
        sim = Simulation(self.build_algorithms(), cfg["trials"], self.recording())
        runs = sim.run(gen, seed=cfg["seed"])
        params = {"m": p["m"]}
        store.save_runs(params, runs)

        store.log(f"=== Single run  n={p['n']}, m={p['m']}, s={p['s']}, r={p['r']}, {cfg['trials']} trial(s) ===")
        for name, run in runs.items():
            store.log(f"{name:12s} success={run.success_rate(cfg['success_tol']):.2f}  "
                      f"final err={np.array2string(run.final_errors, precision=2)}  "
                      f"iterations={run.n_iter.tolist()}")
        store.save_summary(**{f"final_errors_{n}": r.final_errors for n, r in runs.items()})
