import numpy as np

from recovery.algorithms.base import Algorithm, SolveResult, register
from recovery.problem import Problem
from recovery.projections import Projection, get_projection
from recovery.recording import Recorder
from recovery.utils.metrics import relative_error


@register("iht")
class IHT(Algorithm):

    def __init__(self, head: "str | Projection" = "alg1", tail: "str | Projection" = "bisparse",
                 max_iter: int = 300, tol: float = 1e-8, head_factor: int = 2,
                 diverge_at: float = 1e6):
        self.head = get_projection(head)
        self.tail = get_projection(tail)
        self.max_iter = max_iter
        self.tol = tol
        self.head_factor = head_factor
        self.diverge_at = diverge_at

    def default_label(self) -> str:
        if self.head.name == "identity":
            return "no head (H = Id)"
        return f"head: {self.head.label} + $P^{{[{self.head_factor}r]}}$"

    def solve(self, problem: Problem, recorder: Recorder | None = None) -> SolveResult:
        p = problem
        s, r = p.s, p.r
        s_head, r_head = min(self.head_factor * s, p.n), self.head_factor * r
        y_norm = np.linalg.norm(p.y)

        X = np.zeros((p.n, p.n))
        converged = diverged = False
        k = 0
        for k in range(self.max_iter):
            residual = p.y - p.op.measure(X)
            res_rel = np.linalg.norm(residual) / y_norm
            if res_rel <= self.tol:
                converged = True
                break
            grad = p.op.adjoint(residual)
            head = self.head(grad, s_head, r_head)
            tail = self.tail(X + head.matrix, s, r)
            X = tail.matrix

            err = relative_error(X, p.Z)
            if recorder is not None:
                recorder.step(k, X, rel_error=err, residual=res_rel, grad=grad, head=head, tail=tail)
            if err > self.diverge_at:
                diverged = True
                break
        else:
            k = self.max_iter
        return SolveResult(X=X, n_iter=k, converged=converged, diverged=diverged)
