"""Parameters and simulator for a linear Gaussian state-space model."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor


def sym(matrix):
    return (matrix + matrix.T) * 0.5


@dataclass
class Parameters:
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        for key in ("A", "B", "Q", "R"):
            setattr(self, key, np.array(getattr(self, key), dtype=np.float64, copy=True))
        d, m = self.A.shape[0], self.B.shape[0]
        if (self.A.shape != (d, d) or self.B.shape != (m, d)
                or self.Q.shape != (d, d) or self.R.shape != (m, m)):
            raise ValueError("Inconsistent state and observation dimensions")
        for key in ("A", "B", "Q", "R"):
            if not np.isfinite(getattr(self, key)).all():
                raise ValueError(f"Nonfinite {key}")
        for key in ("Q", "R"):
            value = getattr(self, key)
            if not np.allclose(value, value.T, atol=1e-12, rtol=1e-12):
                raise ValueError(f"{key} is not symmetric")
            cho_factor(value, lower=True, check_finite=False)

    def arrays(self):
        return {key: getattr(self, key).copy() for key in ("A", "B", "Q", "R")}

    @property
    def radius(self):
        return float(np.max(abs(np.linalg.eigvals(self.A))))


def simulate(parameters, n, seed=0):
    """Generate observations and latent states from specified parameters."""
    rng = np.random.default_rng(np.random.SeedSequence([20261213, int(seed), 17]))
    d, m = parameters.A.shape[0], parameters.B.shape[0]
    states = np.zeros((n + 1, d))
    observations = np.empty((n, m))
    process = rng.standard_normal((n, d)) @ np.linalg.cholesky(parameters.Q).T
    measurement = rng.standard_normal((n, m)) @ np.linalg.cholesky(parameters.R).T
    for t in range(n):
        states[t + 1] = parameters.A @ states[t] + process[t]
        observations[t] = parameters.B @ states[t + 1] + measurement[t]
    return dict(observations=observations, states=states,
                process_noise=process, measurement_noise=measurement)
