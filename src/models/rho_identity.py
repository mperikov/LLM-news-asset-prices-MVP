from dataclasses import dataclass

import numpy as np


class RankDeficientError(ValueError):
    """The unregularized inner regression is not numerically full rank."""


def check_embeddings(values, *, n_features=None, allow_empty=False):
    if np.iscomplexobj(values):
        raise ValueError("embeddings must be real numbers")
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("embeddings must be a rectangular numeric matrix") from error
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("embeddings must have shape (sessions, features)")
    if not allow_empty and array.shape[0] == 0:
        raise ValueError("embeddings must contain at least one session")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError("embedding dimension differs from the training data")
    if not np.isfinite(array).all():
        raise ValueError("embeddings must be finite")
    return array


def check_targets(values, n_rows, *, allow_missing=False):
    if np.iscomplexobj(values):
        raise ValueError("targets must be real numbers")
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (n_rows,) or np.isinf(array).any():
        raise ValueError("targets must be a numeric vector aligned with embeddings")
    if not (np.isfinite(array).any() if allow_missing else np.isfinite(array).all()):
        raise ValueError("targets must contain valid observations")
    return array


def propagate(embeddings, rho, initial_state=None):
    """Return states and final state, without mutating inputs or initial_state."""
    inputs = check_embeddings(embeddings, allow_empty=True)
    if not np.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("rho must be finite with abs(rho) < 1")
    m = inputs.shape[1]
    state = np.zeros(m) if initial_state is None else np.asarray(initial_state, dtype=np.float64).copy()
    if state.shape != (m,) or not np.isfinite(state).all():
        raise ValueError("initial_state must be a finite vector of the feature dimension")
    states = np.empty_like(inputs)
    with np.errstate(over="raise", invalid="raise"):
        for index, value in enumerate(inputs):
            state = rho * state + value
            states[index] = state
    return states, state.copy()


class RhoProblem:
    def __init__(self, embeddings, targets, lambda_reg=0.0):
        self.inputs = check_embeddings(embeddings)
        targets = check_targets(targets, len(self.inputs), allow_missing=True)
        self.observed = np.isfinite(targets)
        self.targets = targets[self.observed]
        if not np.isfinite(lambda_reg) or lambda_reg < 0:
            raise ValueError("lambda_reg must be finite and nonnegative")
        self.lambda_reg = float(lambda_reg)
        self.target_norm = float(np.linalg.norm(self.targets))
        if not np.isfinite(self.target_norm):
            raise ValueError("target magnitude exceeds the supported numeric range")
        if self.target_norm == 0.0:
            self.target_norm = 1.0
        self._rho = None
        self.n_evaluations = 0

    def evaluate(self, rho):
        rho = float(rho)
        if not np.isfinite(rho) or abs(rho) >= 1:
            raise ValueError("rho must be finite with abs(rho) < 1")
        if rho == self._rho:
            return self.residual
        n, m = self.inputs.shape
        states = np.empty_like(self.inputs)
        sensitivity = np.empty_like(self.inputs)
        state = np.zeros(m)
        derivative = np.zeros(m)
        with np.errstate(over="raise", invalid="raise"):
            for index, value in enumerate(self.inputs):
                derivative = state + rho * derivative
                state = rho * state + value
                states[index] = state
                sensitivity[index] = derivative
        design = states[self.observed]
        if self.lambda_reg:
            design = np.vstack((design, np.sqrt(self.lambda_reg) * np.eye(m)))
            target = np.r_[self.targets / self.target_norm, np.zeros(m)]
        else:
            target = self.targets / self.target_norm
        q, upper = np.linalg.qr(design, mode="reduced")
        if upper.shape != (m, m):
            raise RankDeficientError("insufficient rows: use a positive ridge coefficient")
        singular = np.linalg.svd(upper, compute_uv=False)
        tolerance = np.finfo(float).eps * max(design.shape) * singular[0]
        if singular[-1] <= tolerance:
            raise RankDeficientError("inner regression is rank deficient: use positive ridge")
        u = np.linalg.solve(upper, q.T @ target)
        self.states = states
        self.sensitivity = sensitivity
        self.q = q
        self.upper = upper
        self.u = u
        self.g = self.target_norm * u
        self.residual = target - design @ u
        self._rho = rho
        self.n_evaluations += 1
        return self.residual

    def jacobian(self, rho):
        residual = self.evaluate(rho)
        sensitivity = self.sensitivity[self.observed]
        d = sensitivity @ self.u
        if self.lambda_reg:
            d = np.r_[d, np.zeros(self.inputs.shape[1])]
        b = sensitivity.T @ residual[:len(self.targets)]
        # Includes dg/drho, also when the least-squares residual is nonzero.
        return -d + self.q @ (self.q.T @ d) - self.q @ np.linalg.solve(self.upper.T, b)

    def gradient(self, rho):
        residual = self.evaluate(rho)
        # Independent envelope derivative, including the inner ridge optimum.
        return float(-2 * residual[:len(self.targets)] @ (self.sensitivity[self.observed] @ self.u))


@dataclass(frozen=True)
class RhoFit:
    rho: float
    g: np.ndarray
    last_state: np.ndarray
    lambda_reg: float
    loss: float
    normalized_loss: float
    train_mse: float
    target_norm: float
    gradient: float
    criterion: float
    converged: bool
    status: str
    n_steps: int
    n_evaluations: int
    history: np.ndarray

    def diagnostics(self):
        return {
            "lambda_reg": self.lambda_reg, "rho": self.rho,
            "loss": self.loss, "normalized_loss": self.normalized_loss,
            "train_mse": self.train_mse, "target_norm": self.target_norm,
            "gradient": self.gradient, "criterion": self.criterion,
            "converged": self.converged, "status": self.status,
            "n_steps": self.n_steps, "n_evaluations": self.n_evaluations,
        }


def fit_rho(embeddings, targets, lambda_reg=0.0, *, rho_start=0.5,
            bounds=(0.0, 0.99), grad_tol=1e-7, max_iter=300, fixed_rho=None):
    """Bounded scalar Gauss--Newton with Armijo backtracking and honest status."""
    lower, upper = bounds
    initial_rho = rho_start if fixed_rho is None else fixed_rho
    if not 0 <= lower < upper < 1 or not lower <= initial_rho <= upper:
        raise ValueError("require 0 <= lower <= rho_start <= upper < 1")
    if not np.isfinite(grad_tol) or grad_tol <= 0:
        raise ValueError("grad_tol must be finite and positive")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer")
    problem = RhoProblem(embeddings, targets, lambda_reg)
    rho = float(initial_rho)
    history = []
    status = "iteration_limit"
    for iteration in range(max_iter + 1):
        residual = problem.evaluate(rho)
        loss = float(residual @ residual)
        gradient = problem.gradient(rho)
        criterion = abs(float(rho - np.clip(rho - gradient, lower, upper)))
        history.append((rho, loss))
        if fixed_rho is not None:
            status = "fixed_rho"
            break
        if criterion <= grad_tol:
            status = "projected_gradient_tolerance"
            break
        if iteration == max_iter:
            break
        jacobian = problem.jacobian(rho)
        denominator = float(jacobian @ jacobian)
        if not np.isfinite(denominator) or denominator <= np.finfo(float).tiny:
            status = "flat_or_invalid_jacobian"
            break
        direction = -float(jacobian @ residual) / denominator
        if not np.isfinite(direction) or gradient * direction >= 0:
            direction = -gradient
        alpha = 1.0
        accepted = False
        for _ in range(50):
            candidate = float(np.clip(rho + alpha * direction, lower, upper))
            if candidate == rho:
                break
            try:
                trial_residual = problem.evaluate(candidate)
                trial_loss = float(trial_residual @ trial_residual)
            except (RankDeficientError, np.linalg.LinAlgError, FloatingPointError):
                alpha *= 0.5
                continue
            if np.isfinite(trial_loss) and trial_loss <= loss + 1e-4 * gradient * (candidate - rho):
                accepted = True
                rho = candidate
                break
            alpha *= 0.5
        if not accepted:
            status = "line_search_failed"
            break
    residual = problem.evaluate(rho)
    gradient = problem.gradient(rho)
    criterion = 0.0 if fixed_rho is not None else abs(float(rho - np.clip(rho - gradient, lower, upper)))
    data_residual = problem.targets - problem.states[problem.observed] @ problem.g
    raw_loss = float(data_residual @ data_residual + lambda_reg * (problem.g @ problem.g))
    return RhoFit(
        rho=rho, g=problem.g.copy(), last_state=problem.states[-1].copy(),
        lambda_reg=float(lambda_reg), loss=raw_loss,
        normalized_loss=float(residual @ residual),
        train_mse=float(np.mean(data_residual**2)), target_norm=problem.target_norm,
        gradient=gradient, criterion=criterion, converged=criterion <= grad_tol,
        status=status, n_steps=len(history) - 1, n_evaluations=problem.n_evaluations,
        history=np.asarray(history),
    )
