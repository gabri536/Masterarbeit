"""Algorithm interface and registry.

Adding a new recovery algorithm:
    1. create recovery/algorithms/my_algo.py
    2. subclass Algorithm, implement solve(problem, recorder), decorate with @register("my_algo")
    3. import the module in recovery/algorithms/__init__.py
    4. use it in a config:  algorithms: {mine: {type: my_algo, some_param: 1}}
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from recovery.problem import Problem
from recovery.recording import Recorder

ALGORITHMS: dict[str, type["Algorithm"]] = {}

# keys of an algorithm spec that only affect plotting, not the algorithm
STYLE_KEYS = ("label", "color")


def register(name: str):
    def deco(cls):
        cls.type_name = name
        ALGORITHMS[name] = cls
        return cls
    return deco


@dataclass
class SolveResult:
    X: np.ndarray
    n_iter: int
    converged: bool = False
    diverged: bool = False


class Algorithm(ABC):
    type_name: str = ""

    @abstractmethod
    def solve(self, problem: Problem, recorder: Recorder | None = None) -> SolveResult:
        ...

    def default_label(self) -> str:
        return self.type_name


def build_algorithm(spec: dict) -> Algorithm:
    params = {k: v for k, v in spec.items() if k not in STYLE_KEYS}
    try:
        cls = ALGORITHMS[params.pop("type")]
    except KeyError as e:
        raise ValueError(f"unknown algorithm type {e}; known: {sorted(ALGORITHMS)}") from None
    return cls(**params)
