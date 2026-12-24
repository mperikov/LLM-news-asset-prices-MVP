"""Joint AdamW training of state update and forecast matrices."""

from dataclasses import dataclass

import numpy as np

from .dynamics import NewsDynamics, apply_matrix, propagate


def _project(a, bound):
    """Project onto the operator-norm ball in Frobenius distance."""
    if a.ndim == 1:
        return np.clip(a, -bound, bound)
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    if singular[0] <= bound:
        return a
    return (u * np.minimum(singular, bound)) @ vt


@dataclass
class _Fit:
    a: np.ndarray
    b: np.ndarray
    previous: np.ndarray
    residual: np.ndarray
    loss: float

    @classmethod
    def score(cls, history, warmup, a, b):
        x = history[warmup:-1]
        residual = np.zeros_like(history[1:])
        residual[warmup:] = history[warmup + 1:] - apply_matrix(b, x)
        loss = float(np.sum(residual ** 2) / len(x))
        return cls(a, b, history[:-1], residual, loss)

    def gradient(self, warmup):
        """Differentiate the loss through all states, including warmup."""
        # Backpropagate r_t - B.T @ r_(t+1) through the full state history.
        forcing = self.residual.copy()
        forcing[:-1] -= apply_matrix(self.b.T, self.residual[1:])
        adjoint = propagate(self.a.T, forcing[::-1], 0.0)[:0:-1]
        scale = 2.0 / (len(forcing) - warmup)
        if self.a.ndim == 1:
            return scale * np.sum(adjoint * self.previous, axis=0)
        return scale * (adjoint.T @ self.previous)

    def gradient_b(self, warmup):
        scale = -2.0 / (len(self.residual) - warmup)
        if self.b.ndim == 1:
            return scale * np.sum(self.residual * self.previous, axis=0)
        return scale * (self.residual.T @ self.previous)


class MatrixDynamics(NewsDynamics):
    """Fit A and B jointly and keep the pair with the lowest training loss."""

    def __init__(self, *, a_type, b_type, weight_decay, learning_rate=0.01,
                 max_iter=500, warmup=20, max_abs_a=0.99):
        super().__init__(warmup=warmup, max_abs_a=max_abs_a)
        if {a_type, b_type} - {"diagonal", "full"}:
            raise ValueError("Matrix types must be diagonal or full")
        if type(max_iter) is not int or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite([learning_rate, weight_decay]).all() or learning_rate <= 0 or weight_decay < 0:
            raise ValueError("Expected positive learning rate and nonnegative weight decay")
        self.a_type, self.b_type = a_type, b_type
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_iter = max_iter

    def _fit(self, inputs):
        import torch

        diagonal = np.full(inputs.shape[1], min(0.5, self.max_abs_a))
        a = np.diag(diagonal) if self.a_type == "full" else diagonal
        b = np.diag(diagonal) if self.b_type == "full" else diagonal.copy()
        # AdamW shares CPU storage with NumPy for gradients and projection.
        param_a, param_b = torch.from_numpy(a), torch.from_numpy(b)
        optimizer = torch.optim.AdamW([param_a, param_b], lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        fit = _Fit.score(propagate(a, inputs, 0.0), self.warmup, a, b)
        best_a, best_b, best_loss = a.copy(), b.copy(), fit.loss
        for _ in range(self.max_iter):
            param_a.grad = torch.from_numpy(fit.gradient(self.warmup))
            param_b.grad = torch.from_numpy(fit.gradient_b(self.warmup))
            optimizer.step()
            a[...] = _project(a, self.max_abs_a)
            fit = _Fit.score(propagate(a, inputs, 0.0), self.warmup, a, b)
            if not np.isfinite(fit.loss):
                raise FloatingPointError("Non-finite training loss")
            if fit.loss < best_loss:
                best_a, best_b, best_loss = a.copy(), b.copy(), fit.loss
        return best_a, best_b
