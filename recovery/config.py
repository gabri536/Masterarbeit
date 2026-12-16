"""Loading YAML configs, merging defaults and applying `--set a.b=value` overrides."""
import copy
from pathlib import Path

import numpy as np
import yaml

COMMON_DEFAULTS = {
    "seed": 0,
    "output": {
        "root": "results",
        "name": None,
        "plots": None,          # None -> the experiment's default plots; [] -> no plots
        "formats": ["png"],
        "plot_options": {},     # per plot, e.g. {convergence: {keys: ["m=50"]}}
    },
    "recording": {},
}


def deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (update or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: dict, assignment: str) -> None:
    """'problem.n=80' -> cfg['problem']['n'] = 80 (value parsed as YAML)."""
    if "=" not in assignment:
        raise ValueError(f"override must look like key.sub=value, got {assignment!r}")
    key, value = assignment.split("=", 1)
    *parents, leaf = key.strip().split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for o in overrides or []:
        set_dotted(cfg, o)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(to_plain(cfg), f, sort_keys=False)


def to_plain(obj):
    """numpy scalars/arrays -> python types, so configs can be dumped as YAML."""
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def parse_values(spec) -> np.ndarray:
    """[10, 20, 40] or {start: 10, stop: 150, step: 10} (stop inclusive) or a single number."""
    if isinstance(spec, dict):
        return np.arange(spec["start"], spec["stop"] + 1, spec.get("step", 1))
    return np.atleast_1d(np.asarray(spec))
