from abc import ABC, abstractmethod

import numpy as np

from recovery.projections import Projection, get_projection
from recovery.utils.linalg import low_rank_projection


class Initialization(ABC):
    name: str = ""

    @abstractmethod
    def __call__(self, problem) -> np.ndarray:
        ...

    def label(self) -> str:
        return self.name


class SpectralInit(Initialization):

    name = "spectral"

    def __init__(self, projection: "str | Projection" = "identity", rank: int | None = None,
                 normalize: bool = False):
        self.projection = get_projection(projection)
        self.rank = rank
        self.normalize = normalize

    def __call__(self, problem) -> np.ndarray:
        p = problem
        r = self.rank or p.r
        Y = p.op.adjoint(p.y)
        projection_head = get_projection("alg1")

        if self.projection.name == "identity":
            X0 = low_rank_projection(Y, r)
        else:
            X0 = self.projection(projection_head(Y, p.s, r).matrix, p.s, r).matrix

        if self.normalize:
            norm = np.linalg.norm(X0)
            if norm > 0:
                X0 = X0 * (np.linalg.norm(p.y) / norm)
        return X0

    def label(self) -> str:
        if self.projection.name == "identity":
            return "spectral init"
        return f"spectral init ({self.projection.label})"

    def __repr__(self):
        return f"SpectralInit(projection={self.projection.name!r}, rank={self.rank}, normalize={self.normalize})"


INITIALIZATIONS: dict[str, type[Initialization]] = {cls.name: cls for cls in (SpectralInit,)}


def get_initialization(spec: "str | dict | Initialization") -> Initialization:
    if isinstance(spec, Initialization):
        return spec
    params = dict(spec) if isinstance(spec, dict) else {"type": spec}
    name = params.pop("type")
    try:
        return INITIALIZATIONS[name](**params)
    except KeyError:
        raise ValueError(f"unknown initialization {name!r}; known: {sorted(INITIALIZATIONS)}") from None
