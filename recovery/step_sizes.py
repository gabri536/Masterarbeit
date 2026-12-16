from abc import ABC, abstractmethod

import numpy as np


class StepSize(ABC):
    name: str = ""

    @abstractmethod
    def __call__(self, k: int, z: np.ndarray | None = None, grad: np.ndarray | None = None) -> float:
        ...

    def label(self) -> str:
        return self.name


class ConstantStep(StepSize):

    name = "constant"

    def __init__(self, mu: float = 0.2):
        self.mu = mu

    def __call__(self, k, z=None, grad=None):
        return self.mu

    def label(self):
        return f"$\\mu$={self.mu:g}"

    def __repr__(self):
        return f"ConstantStep(mu={self.mu})"


class PaperSchedule(StepSize):

    name = "paper"

    def __init__(self, tau0: float = 330, mu_max: float = 0.2):
        self.tau0 = tau0
        self.mu_max = mu_max

    def __call__(self, k, z=None, grad=None):
        return min(1.0 - np.exp(-k / self.tau0), self.mu_max)

    def label(self):
        return f"$\\mu$: paper ($\\tau_0$={self.tau0:g}, max {self.mu_max:g})"

    def __repr__(self):
        return f"PaperSchedule(tau0={self.tau0}, mu_max={self.mu_max})"


STEP_SIZES: dict[str, type[StepSize]] = {cls.name: cls for cls in (ConstantStep, PaperSchedule)}


def get_step_size(spec: "str | dict | StepSize") -> StepSize:
    if isinstance(spec, StepSize):
        return spec
    params = dict(spec) if isinstance(spec, dict) else {"type": spec}
    name = params.pop("type")
    try:
        return STEP_SIZES[name](**params)
    except KeyError:
        raise ValueError(f"unknown step size {name!r}; known: {sorted(STEP_SIZES)}") from None
