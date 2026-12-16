"""Experiment interface and registry.

An experiment turns a config into stored data (run) and stored data into figures (plots).
Plot functions only read from the RunStore, so `cli.py plot <run_dir>` can redo them later.
"""
from abc import ABC, abstractmethod
from typing import Callable

from recovery.algorithms import Algorithm, build_algorithm
from recovery.config import COMMON_DEFAULTS, deep_merge
from recovery.recording import RecordingConfig
from recovery.storage import RunStore

EXPERIMENTS: dict[str, type["Experiment"]] = {}

PlotFn = Callable[[RunStore, dict, list], list]


def register(name: str):
    def deco(cls):
        cls.name = name
        EXPERIMENTS[name] = cls
        return cls
    return deco


def get_experiment(name: str) -> type["Experiment"]:
    try:
        return EXPERIMENTS[name]
    except KeyError:
        raise ValueError(f"unknown experiment {name!r}; known: {sorted(EXPERIMENTS)}") from None


class Experiment(ABC):
    name: str = ""
    defaults: dict = {}                  # experiment-specific config defaults
    plots: dict[str, PlotFn] = {}        # available plots
    default_plots: list[str] = []

    def __init__(self, cfg: dict):
        self.cfg = self.resolve(cfg)

    @classmethod
    def resolve(cls, cfg: dict) -> dict:
        return deep_merge(deep_merge(COMMON_DEFAULTS, cls.defaults), cfg)

    def build_algorithms(self) -> dict[str, Algorithm]:
        return {name: build_algorithm(spec) for name, spec in self.cfg.get("algorithms", {}).items()}

    def recording(self) -> RecordingConfig:
        return RecordingConfig.from_dict(self.cfg.get("recording"))

    @abstractmethod
    def run(self, store: RunStore) -> None:
        ...

    def make_plots(self, store: RunStore, which: list[str] | None = None, formats=None) -> list:
        out = self.cfg["output"]
        which = out["plots"] if which is None else which
        which = self.default_plots if which is None else which
        formats = formats or out["formats"]
        paths = []
        for p in which:
            if p not in self.plots:
                raise ValueError(f"experiment {self.name!r} has no plot {p!r}; available: {list(self.plots)}")
            paths += self.plots[p](store, out["plot_options"].get(p, {}), formats)
        return paths
