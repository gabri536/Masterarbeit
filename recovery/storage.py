"""On-disk layout of one run:

    <root>/<experiment>/<YYYYmmdd-HHMMSS>[_<name>]/
        config.yaml                          fully resolved config (re-run / re-plot)
        log.txt                              everything printed during the run
        summary.npz                          experiment-level results (success rates, m50, ...)
        curves/<algo>/<key>.npz              per trial: final error, rel_error/residual curves, diagnostics
        iterates/<algo>/<key>_trial<t>.npz   full iterates X_k, gradient, head/tail outputs, supports, Z
        figures/<plot>.<fmt>
"""
import time
from pathlib import Path

import numpy as np

from recovery.config import load_config, save_config


def param_key(params: dict) -> str:
    return "_".join(f"{k}={v}" for k, v in params.items()) or "single"


class RunStore:

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @classmethod
    def create(cls, root: str | Path, experiment: str, name: str | None = None) -> "RunStore":
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = Path(root) / experiment / (f"{stamp}_{name}" if name else stamp)
        suffix = 1
        while path.exists():                       # two runs in the same second
            path = path.with_name(f"{path.name}-{suffix}")
            suffix += 1
        path.mkdir(parents=True)
        return cls(path)

    # -- config / log -------------------------------------------------------
    def save_config(self, cfg: dict) -> None:
        save_config(cfg, self.path / "config.yaml")

    def load_config(self) -> dict:
        return load_config(self.path / "config.yaml")

    def log(self, msg: str = "") -> None:
        print(msg)
        with open(self.path / "log.txt", "a") as f:
            f.write(msg + "\n")

    # -- summary --------------------------------------------------------------
    def save_summary(self, **arrays) -> None:
        np.savez(self.path / "summary.npz", **arrays)

    def load_summary(self) -> dict[str, np.ndarray]:
        with np.load(self.path / "summary.npz") as d:
            return {k: d[k] for k in d.files}

    # -- per parameter point ----------------------------------------------------
    def save_runs(self, params: dict, runs: dict) -> None:
        """runs: {algo_name: AlgorithmRun}"""
        key = param_key(params)
        param_arrays = {f"param_{k}": v for k, v in params.items()}
        for algo, run in runs.items():
            cdir = self.path / "curves" / algo
            cdir.mkdir(parents=True, exist_ok=True)
            np.savez(cdir / f"{key}.npz", **param_arrays, **run.curve_arrays())
            if run.iterates:
                idir = self.path / "iterates" / algo
                idir.mkdir(parents=True, exist_ok=True)
                for t, arrays in run.iterates.items():
                    np.savez_compressed(idir / f"{key}_trial{t}.npz", **param_arrays, **arrays)

    def algorithms_with_curves(self) -> list[str]:
        d = self.path / "curves"
        return sorted(p.name for p in d.iterdir()) if d.exists() else []

    def load_curves(self, algo: str) -> dict[str, dict]:
        """{key: {params: {...}, rel_error: ..., ...}} sorted by parameter values."""
        out = {}
        for f in (self.path / "curves" / algo).glob("*.npz"):
            with np.load(f) as d:
                data = {k: d[k] for k in d.files if not k.startswith("param_")}
                data["params"] = {k[6:]: d[k].item() for k in d.files if k.startswith("param_")}
            out[f.stem] = data
        return dict(sorted(out.items(), key=lambda kv: tuple(kv[1]["params"].values())))

    def list_iterates(self) -> list[tuple[str, str, int, Path]]:
        """[(algo, key, trial, path), ...]"""
        out = []
        d = self.path / "iterates"
        if d.exists():
            for f in sorted(d.glob("*/*.npz")):
                key, trial = f.stem.rsplit("_trial", 1)
                out.append((f.parent.name, key, int(trial), f))
        return out

    @staticmethod
    def load_iterates(path: Path) -> dict[str, np.ndarray]:
        with np.load(path) as d:
            return {k: d[k] for k in d.files}

    # -- figures ----------------------------------------------------------------
    def figure_path(self, name: str, fmt: str) -> Path:
        d = self.path / "figures"
        d.mkdir(exist_ok=True)
        return d / f"{name}.{fmt}"
