"""EM training for arbitrary linear Gaussian observation sequences."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from model import Parameters, sym
from kalman import filter_states, smooth_sums


def target_covariance(y):
    power = np.mean(y * y, axis=0)
    return np.diag(np.maximum(0.5 * power, 1e-6 * max(1e-30, power.mean())))


def lag_start(y, d):
    """Initialization from lag covariance matrices, used for news embeddings."""
    n, m = y.shape
    if d > m or n < 3:
        raise ValueError("Lag initialization requires d <= m and at least 3 observations")
    C = sym(y.T @ y / n)
    scale = np.trace(C) / m
    C = sym(C + max(1e-30, 1e-7 * scale) * np.eye(m))
    L = np.linalg.cholesky(C)
    white = solve_triangular(L, y.T, lower=True, check_finite=False).T
    l1 = white[1:].T @ white[:-1] / (n - 1)
    l2 = white[2:].T @ white[:-2] / (n - 2)
    U = np.linalg.svd(np.c_[l1, l2], full_matrices=False)[0][:, :d]
    G1 = U.T @ l1 @ U
    G2 = U.T @ l2 @ U
    A = np.linalg.solve(G1 @ G1.T + .03 * np.eye(d), G1 @ G2.T).T
    norm = np.linalg.norm(A, 2)
    A = A * min(1., .94 / max(norm, 1e-20))
    B = np.sqrt(.5) * L @ U
    return Parameters(A, B, sym(np.eye(d) - A @ A.T), sym(C - B @ B.T))


def random_start(y, d, seed=0):
    """Stable random initialization, including cases with d > m."""
    m = y.shape[1]
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    A = (rotation * rng.uniform(.2, .8, d)) @ rotation.T
    covariance = sym(y.T @ y / len(y))
    scale = max(1e-12, float(np.trace(covariance) / m))
    eig, U = np.linalg.eigh(covariance)
    covariance = sym((U * np.maximum(eig, 1e-8 * scale)) @ U.T)
    B = rng.normal(size=(m, d)) * np.sqrt(.25 * scale / d)
    return Parameters(A, B, np.eye(d), .5 * covariance)


def objective(filtered, parameters, shrink, D, n):
    """Observation log-likelihood minus the covariance shrinkage penalty."""
    likelihood = filtered["log_likelihood"]
    if shrink == 0:
        return likelihood
    chol = cho_factor(parameters.R, lower=True, check_finite=False)
    log_det = 2 * np.log(chol[0].diagonal()).sum()
    inverse_diagonal = np.diag(cho_solve(chol, np.eye(len(D)), check_finite=False))
    kl = .5 * (log_det - np.log(np.diag(D)).sum() + inverse_diagonal @ np.diag(D) - len(D))
    return float(likelihood - n * shrink / (1 - shrink) * kl)


def update_from_sums(y, stats, shrink, D):
    """Full M step, with optional shrinkage of measurement covariance R."""
    n = len(y)
    prior = stats["means"][:-1]
    current = stats["means"][1:]
    Px, P0, Pxp = stats["current"], stats["previous"], stats["cross"]
    Sxx = sym(Px + current.T @ current)
    Spp = sym(P0 + prior.T @ prior)
    Sxp = Pxp + current.T @ prior
    Syx = y.T @ current
    A = cho_solve(cho_factor(Spp, lower=True, check_finite=False), Sxp.T, check_finite=False).T
    B = cho_solve(cho_factor(Sxx, lower=True, check_finite=False), Syx.T, check_finite=False).T
    eps = current - prior @ A.T
    Q = sym((eps.T @ eps + Px - A @ Pxp.T - Pxp @ A.T + A @ P0 @ A.T) / n)
    eta = y - current @ B.T
    R = sym((eta.T @ eta + B @ Px @ B.T) / n)
    if shrink:
        R = sym((1 - shrink) * R + shrink * D)
    return Parameters(A, B, Q, R)


@dataclass
class EMResult:
    parameters: Parameters
    history: list[dict]
    status: str
    error: str | None


def fit_em(observations, d, *, max_iter=15, shrink=0.0, initial=None,
           covariance_target=None, initial_mean=None, initial_cov=None,
           seed=0, callback=None, regularize_initial=True):
    """Estimate A,B,Q,R from observations with shape (n, m).

    callback(step, parameters, filtered, row) may score a validation set
    and add fields to row. Do not retain filtered covariance arrays across
    iterations: the memory-efficient smoother consumes them.
    """
    y = np.asarray(observations, dtype=np.float64)
    if y.ndim != 2 or len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("Expected a finite (n, m) observation matrix with n >= 3")
    if d < 1 or max_iter < 1 or not 0 <= shrink < 1:
        raise ValueError("Invalid EM settings")
    D = target_covariance(y) if covariance_target is None else covariance_target
    p = initial
    if p is None:
        p = lag_start(y, d) if d <= y.shape[1] else random_start(y, d, seed)
    if p.A.shape[0] != d:
        raise ValueError("Initial parameters must match d")
    if shrink and regularize_initial:
        p = Parameters(p.A, p.B, p.Q, sym((1 - shrink) * p.R + shrink * D))
    filtered = filter_states(p, y, initial_mean, initial_cov)
    score = objective(filtered, p, shrink, D, len(y))
    history = [dict(step=0, objective=score, log_likelihood=filtered["log_likelihood"])]
    if callback is not None:
        callback(0, p, filtered, history[0])
    streak, status, error = 0, "iteration_limit", None
    for step in range(1, max_iter + 1):
        try:
            stats = smooth_sums(p, filtered)
            proposal = update_from_sums(y, stats, shrink, D)
            del stats
            next_filter = filter_states(proposal, y, initial_mean, initial_cov)
            new_score = objective(next_filter, proposal, shrink, D, len(y))
            relative = (new_score - score) / (1 + abs(score))
            if not np.isfinite(relative) or relative < -3e-8:
                raise FloatingPointError(f"Objective gain {relative}")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            status, error = "numerical_failure", repr(exc)
            break
        p, filtered, score = proposal, next_filter, new_score
        streak = streak + 1 if relative <= 1e-7 else 0
        row = dict(step=step, objective=score, relative_gain=relative,
                   log_likelihood=filtered["log_likelihood"], converged=streak >= 3)
        if callback is not None:
            callback(step, p, filtered, row)
        history.append(row)
        if streak >= 3:
            status = "objective_tolerance"
            break
    return EMResult(p, history, status, error)
