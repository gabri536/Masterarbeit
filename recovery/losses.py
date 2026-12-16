from abc import ABC, abstractmethod

import numpy as np


class Loss(ABC):
    name: str = ""

    @abstractmethod
    def value(self, calculated: np.ndarray, target: np.ndarray) -> float:
        ...

    @abstractmethod
    def gradient(self, residual: np.ndarray, z: np.ndarray, op) -> np.ndarray:
        ...

    def __repr__(self):
        return f"{type(self).__name__}()"


class SquareLoss(Loss):

    name = "square"

    def value(self, calculated: np.ndarray, target: np.ndarray) -> float:
        return 0.5 * float((calculated-target) @ (calculated-target))

    def gradient(self, residual, z, op):
        return op.adjoint(residual)


LOSSES: dict[str, type[Loss]] = {cls.name: cls for cls in (SquareLoss,)}


def get_loss(spec: "str | dict | Loss") -> Loss:
    if isinstance(spec, Loss):
        return spec
    params = dict(spec) if isinstance(spec, dict) else {"type": spec}
    name = params.pop("type")
    try:
        return LOSSES[name](**params)
    except KeyError:
        raise ValueError(f"unknown loss {name!r}; known: {sorted(LOSSES)}") from None
