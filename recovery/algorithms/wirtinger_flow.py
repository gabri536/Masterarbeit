import numpy as np

from recovery.algorithms.base import Algorithm, SolveResult, register
from recovery.problem import Problem
from recovery.projections import get_projection
from recovery.recording import Recorder
from recovery.utils.metrics import relative_error

from recovery.initialization import get_initialization
from recovery.losses import get_loss
from recovery.step_sizes import get_step_size


@register("wirtinger_flow")
class WirtingerFlow(Algorithm):
    def __init__(self, initialization: "str | Intialization", loss_function: "str | LossFunction",
                 step_size: "str | StepFunction", max_iter: int = 300, tol: float = 1e-8, diverge_at: float = 1e6):
        self.step_size = get_step_size(step_size)
        self.loss_function = get_loss(loss_function)
        self.initialization = get_initialization(initialization)
        self.max_iter = max_iter
        self.tol = tol
        self.diverge_at = diverge_at

    def default_label(self) -> str:
        return "Wirtinger Flow"

    def solve(self, problem: Problem, recorder: Recorder | None = None) -> SolveResult:
        p = problem
        s, r, n, m = p.s, p.r, p.n, p.m
        y = p.y
        z = self.initialization(p)
        if recorder is not None:
            recorder.initial(z)

        converged = diverged = False
        k = 0
        z0_magnitude = np.linalg.norm(z) ** 2
        y_norm = np.linalg.norm(y)

        projection = get_projection("bisparse")
        projection_head = get_projection("alg1")

        for k in range(self.max_iter):

            residual = p.op.measure(z) - y
            res_rel = np.linalg.norm(residual) / y_norm
            if res_rel <= self.tol:
                converged = True
                break

            grad = self.loss_function.gradient(residual, z, p.op)
            step_size = self.step_size(k + 1, z=z, grad=grad)
            z = projection(projection_head(z - step_size / z0_magnitude * grad, s,r).matrix, s,r).matrix

            err = relative_error(z, p.Z)
            if recorder is not None:
                recorder.step(k, z, rel_error=err, residual=res_rel)
            if err > self.diverge_at:
                diverged = True
                break
        else:
            k = self.max_iter
        return SolveResult(X=z, n_iter=k, converged=converged, diverged=diverged)
