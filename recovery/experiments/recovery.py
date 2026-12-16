import time

import numpy as np

from recovery.config import parse_values
from recovery.experiments.base import Experiment, register
from recovery.plotting.convergence import plot_convergence
from recovery.plotting.recovery import plot_recovery
from recovery.problem import ProblemGenerator
from recovery.simulation import Simulation


@register("recovery")
class RecoveryExperiment(Experiment):
    defaults = {
        "problem": {"n": 60, "s": 3, "r": 1, "psd": False},
        "m": {"start": 10, "stop": 150, "step": 10},
        "trials": 20,
        "success_tol": 1e-4,
    }
    plots = {"recovery": plot_recovery, "convergence": plot_convergence}
    default_plots = ["recovery", "convergence"]

    def run(self, store):
        cfg = self.cfg
        p = cfg["problem"]
        m_values = parse_values(cfg["m"])
        sim = Simulation(self.build_algorithms(), cfg["trials"], self.recording())
        rates = {name: np.zeros(len(m_values)) for name in sim.algorithms}

        store.log(f"=== Recovery  n={p['n']}, s={p['s']}, r={p['r']}, {cfg['trials']} trials per m ===")
        for k, m in enumerate(m_values):
            t0 = time.time()
            gen = ProblemGenerator(p["n"], int(m), p["r"], p["s"], p.get("psd", False))
            runs = sim.run(gen, seed=cfg["seed"] + k)
            store.save_runs({"m": int(m)}, runs)
            parts = []
            for name, run in runs.items():
                rates[name][k] = run.success_rate(cfg["success_tol"])
                parts.append(f"{name}: {rates[name][k]:.2f} (med err {np.median(run.final_errors):.1e})")
            store.log(f"m={m:4d}  " + "  ".join(parts) + f"  ({time.time() - t0:.1f}s)")

        store.save_summary(m_values=m_values, **{f"rate_{name}": r for name, r in rates.items()})
