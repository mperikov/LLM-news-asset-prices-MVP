from abc import ABC, abstractmethod

import numpy as np
from threadpoolctl import threadpool_limits

from .rho_identity import check_embeddings


def apply_matrix(matrix, rows):
    """Apply a diagonal vector or a dense matrix to each row."""
    return rows * matrix if matrix.ndim == 1 else rows @ matrix.T


def propagate(a, inputs, initial):
    """Return s_0 through s_T, including the state before the first observation."""
    history = np.empty((len(inputs) + 1, inputs.shape[1]))
    history[0] = initial
    for t, observation in enumerate(inputs):
        history[t + 1] = apply_matrix(a, history[t]) + observation
    return history


class NewsDynamics(ABC):
    """Predict s_t from s_(t-1), then update it with the observed input e_t."""

    def __init__(self, *, warmup=20, max_abs_a=0.99):
        if type(warmup) is not int or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer")
        if not isinstance(max_abs_a, (int, float)) or not 0 < max_abs_a < 1:
            raise ValueError("max_abs_a must be strictly between 0 and 1")
        self.warmup = warmup
        self.max_abs_a = max_abs_a
        self.train_state_ = None
        self.validation_state_ = None

    @abstractmethod
    def _fit(self, inputs):
        """Return A and B fitted on the training sequence."""

    def _rollout(self, inputs, initial):
        history = propagate(self.a_, inputs, initial)
        return history[1:], apply_matrix(self.b_, history[:-1])

    def train(self, embeddings):
        """Fit both matrices on training rows after warmup, starting from zero."""
        inputs = check_embeddings(embeddings)
        if self.warmup >= len(inputs):
            raise ValueError("warmup must be smaller than the number of training sessions")
        # Sequential matrix-vector products are faster with one BLAS thread.
        with threadpool_limits(limits=1, user_api="blas"):
            self.a_, self.b_ = self._fit(inputs)
            states, predictions = self._rollout(inputs, np.zeros(inputs.shape[1]))
        self.train_state_ = states[-1].copy()
        self.validation_state_ = None
        return states, predictions

    def validate(self, embeddings):
        """Forecast each validation session with frozen parameters and training history."""
        if self.train_state_ is None:
            raise RuntimeError("call train before validate")
        inputs = check_embeddings(embeddings, n_features=len(self.a_))
        states, predictions = self._rollout(inputs, self.train_state_)
        self.validation_state_ = states[-1].copy()
        return states, predictions

    def test(self, embeddings):
        """Forecast from the final validation state, updating after each observation."""
        if self.validation_state_ is None:
            raise RuntimeError("call train and validate before test")
        inputs = check_embeddings(embeddings, n_features=len(self.a_))
        return self._rollout(inputs, self.validation_state_)
