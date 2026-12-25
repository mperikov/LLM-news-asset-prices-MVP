"""Kalman filtering and RTS smoothing used by EM.

observations[0] observes s_1. The returned state arrays start at s_0.
observation_means[t] predicts observations[t] before assimilating it.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from model import sym


def _initial_state(p, initial_mean, initial_cov):
    d = p.A.shape[0]
    mean = np.zeros(d) if initial_mean is None else np.asarray(initial_mean, dtype=np.float64)
    cov = np.zeros((d, d)) if initial_cov is None else np.asarray(initial_cov, dtype=np.float64)
    if mean.shape != (d,) or cov.shape != (d, d):
        raise ValueError("Bad initial state distribution")
    if not np.isfinite(mean).all() or not np.isfinite(cov).all():
        raise ValueError("Nonfinite initial distribution")
    if not np.allclose(cov, cov.T, atol=1e-12) or np.min(np.linalg.eigvalsh(cov)) < -1e-12:
        raise ValueError("Initial covariance is not positive semidefinite")
    return mean, cov


def _direct_filter(p, y, initial_mean, initial_cov):
    n, m = y.shape
    d = p.A.shape[0]
    means = np.empty((n + 1, d))
    covs = np.empty((n + 1, d, d))
    prior_means = np.empty((n, d))
    prior_covs = np.empty((n, d, d))
    obs_means = np.empty((n, m))
    scores = np.empty(n)
    means[0], covs[0] = initial_mean, initial_cov
    eye = np.eye(d)
    constant = m * np.log(2 * np.pi)
    for t, row in enumerate(y):
        mean = p.A @ means[t]
        cov = sym(p.A @ covs[t] @ p.A.T + p.Q)
        observation = p.B @ mean
        S = sym(p.B @ cov @ p.B.T + p.R)
        chol = cho_factor(S, lower=True, check_finite=False)
        innovation = row - observation
        solved = cho_solve(chol, innovation, check_finite=False)
        scores[t] = -0.5 * (constant + 2 * np.log(np.diag(chol[0])).sum() + innovation @ solved)
        gain = cho_solve(chol, p.B @ cov, check_finite=False).T
        means[t + 1] = mean + gain @ innovation
        correction = eye - gain @ p.B
        covs[t + 1] = sym(correction @ cov @ correction.T + gain @ p.R @ gain.T)
        prior_means[t], prior_covs[t], obs_means[t] = mean, cov, observation
    return dict(means=means, covs=covs, prior_means=prior_means,
                prior_covs=prior_covs, observation_means=obs_means,
                log_scores=scores, log_likelihood=float(scores.sum()))


def _wide_filter(p, y, initial_mean, initial_cov):
    """Exact filter after QR rotation of the observation space (m >= d)."""
    m, d = p.B.shape
    n = len(y)
    U, C = np.linalg.qr(p.B, mode="complete")
    C = C[:d]
    rotated_y = y @ U
    rotated_R = sym(U.T @ p.R @ U)
    R = rotated_R[:d, :d]
    adjusted_y = rotated_y[:, :d]
    extra_scores = np.zeros(n)
    if m > d:
        # The remaining coordinates contain measurement noise only.
        noise_chol = cho_factor(rotated_R[d:, d:], lower=True, check_finite=False)
        cross = rotated_R[:d, d:]
        regression = cho_solve(noise_chol, cross.T, check_finite=False).T
        R = sym(R - regression @ cross.T)
        noise = rotated_y[:, d:]
        adjusted_y = adjusted_y - noise @ regression.T
        logdet = 2 * np.log(noise_chol[0].diagonal()).sum()
        energy = np.einsum("ij,ij->i", noise, cho_solve(noise_chol, noise.T, check_finite=False).T)
        extra_scores = -0.5 * ((m - d) * np.log(2 * np.pi) + logdet + energy)
    means = np.empty((n + 1, d))
    covs = np.empty((n + 1, d, d))
    prior_means = np.empty((n, d))
    prior_covs = np.empty((n, d, d))
    scores = np.empty(n)
    means[0], covs[0] = initial_mean, initial_cov
    eye = np.eye(d)
    constant = d * np.log(2 * np.pi)
    for t in range(n):
        mean = p.A @ means[t]
        cov = sym(p.A @ covs[t] @ p.A.T + p.Q)
        Cp = C @ cov
        S = sym(Cp @ C.T + R)
        chol = cho_factor(S, lower=True, check_finite=False)
        innovation = adjusted_y[t] - C @ mean
        gain = cho_solve(chol, Cp, check_finite=False).T
        means[t + 1] = mean + gain @ innovation
        correction = eye - gain @ C
        covs[t + 1] = sym(correction @ cov @ correction.T + gain @ R @ gain.T)
        prior_means[t], prior_covs[t] = mean, cov
        energy = innovation @ cho_solve(chol, innovation, check_finite=False)
        scores[t] = extra_scores[t] - 0.5 * (constant + 2 * np.log(chol[0].diagonal()).sum() + energy)
    return dict(means=means, covs=covs, prior_means=prior_means,
                prior_covs=prior_covs, observation_means=prior_means @ p.B.T,
                log_scores=scores, log_likelihood=float(scores.sum()))


def filter_states(parameters, observations, initial_mean=None, initial_cov=None):
    y = np.asarray(observations, dtype=np.float64)
    m, d = parameters.B.shape
    if y.ndim != 2 or y.shape[1] != m or not np.isfinite(y).all():
        raise ValueError("Bad observation array")
    mean, cov = _initial_state(parameters, initial_mean, initial_cov)
    routine = _wide_filter if m >= d else _direct_filter
    result = routine(parameters, y, mean, cov)
    if not np.isfinite(result["means"]).all() or not np.isfinite(result["log_scores"]).all():
        raise FloatingPointError("Nonfinite filter")
    return result


def smooth_states(parameters, filtered):
    """Full RTS posterior, including covariances of adjacent latent states."""
    mf, Pf = filtered["means"], filtered["covs"]
    mp, Pp = filtered["prior_means"], filtered["prior_covs"]
    n, d = mp.shape
    means, covs = mf.copy(), Pf.copy()
    gains = np.empty((n, d, d))
    for t in range(n - 1, -1, -1):
        chol = cho_factor(Pp[t], lower=True, check_finite=False)
        gain = cho_solve(chol, parameters.A @ Pf[t], check_finite=False).T
        gains[t] = gain
        means[t] = mf[t] + gain @ (means[t + 1] - mp[t])
        covs[t] = sym(Pf[t] + gain @ (covs[t + 1] - Pp[t]) @ gain.T)
    cross = np.matmul(covs[1:], gains.transpose(0, 2, 1))
    return dict(means=means, covs=covs, cross_covs=cross, gains=gains)


def smooth_sums(parameters, filtered):
    """RTS sufficient statistics for EM. Consumes the filter covariance arrays."""
    mf = filtered["means"]
    Pf = filtered.pop("covs")
    mp = filtered["prior_means"]
    Pp = filtered.pop("prior_covs")
    means = mf.copy()
    covariance = Pf[-1].copy()
    d = len(covariance)
    sum_current = np.zeros((d, d))
    sum_previous = np.zeros((d, d))
    sum_cross = np.zeros((d, d))
    for t in range(len(mp) - 1, -1, -1):
        chol = cho_factor(Pp[t], lower=True, check_finite=False)
        gain = cho_solve(chol, parameters.A @ Pf[t], check_finite=False).T
        means[t] = mf[t] + gain @ (means[t + 1] - mp[t])
        previous = sym(Pf[t] + gain @ (covariance - Pp[t]) @ gain.T)
        sum_current += covariance
        sum_previous += previous
        sum_cross += covariance @ gain.T
        covariance = previous
    return dict(means=means, current=sum_current, previous=sum_previous, cross=sum_cross)
