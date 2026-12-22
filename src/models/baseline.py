import numpy as np

from .rho_identity import RankDeficientError, check_embeddings, check_targets, fit_rho, propagate


class BaselineModel:
    def __init__(self, lambdas=(0.0, 0.1, 1.0, 10.0, 100.0, 1000.0), *,
                 rho_start=0.5, bounds=(0.0, 0.99), grad_tol=1e-7, max_iter=300,
                 fixed_rho=None):
        values = np.asarray(lambdas, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("lambdas must be a nonempty sequence of finite nonnegative values")
        self.lambdas = tuple(sorted(set(float(value) for value in values)))
        self.rho_start = rho_start
        self.bounds = tuple(bounds)
        self.grad_tol = grad_tol
        self.max_iter = max_iter
        self.fixed_rho = fixed_rho
        self._trained = False
        self._validated = False

    def train(self, embeddings: np.ndarray, targets: np.ndarray) -> None:
        inputs = check_embeddings(embeddings)
        targets = check_targets(targets, len(inputs), allow_missing=True)
        self._trained = self._validated = False
        self.n_features_in_ = inputs.shape[1]
        self.n_train_ = len(inputs)
        self.candidates_ = []
        self.candidate_diagnostics_ = []
        for coefficient in self.lambdas:
            try:
                fit = fit_rho(
                    inputs, targets, coefficient, rho_start=self.rho_start,
                    bounds=self.bounds, grad_tol=self.grad_tol, max_iter=self.max_iter,
                    fixed_rho=self.fixed_rho,
                )
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                self.candidate_diagnostics_.append({
                    "lambda_reg": coefficient, "status": "numerical_failure",
                    "error": str(error), "converged": False,
                })
                continue
            except RankDeficientError as error:
                self.candidate_diagnostics_.append({
                    "lambda_reg": coefficient, "status": "rank_deficient",
                    "error": str(error), "converged": False,
                })
                continue
            self.candidates_.append(fit)
            self.candidate_diagnostics_.append(fit.diagnostics())
        if not self.candidates_:
            raise RuntimeError("all training candidates failed; inspect candidate_diagnostics_")
        self._trained = True

    def validate(self, embeddings: np.ndarray, targets: np.ndarray) -> np.ndarray:
        if not self._trained:
            raise RuntimeError("call train before validate")
        inputs = check_embeddings(embeddings, n_features=self.n_features_in_)
        targets = check_targets(targets, len(inputs), allow_missing=True)
        observed = np.isfinite(targets)
        self._validated = False
        scored = []
        for fit in self.candidates_:
            states, last_state = propagate(inputs, fit.rho, fit.last_state)
            prediction = states @ fit.g
            mse = float(np.mean((prediction[observed] - targets[observed])**2))
            diagnostic = next(row for row in self.candidate_diagnostics_ if row["lambda_reg"] == fit.lambda_reg)
            diagnostic["validation_mse"] = mse if np.isfinite(mse) else None
            if np.isfinite(mse):
                scored.append((mse, fit.lambda_reg, fit, last_state, prediction))
        if not scored:
            raise RuntimeError("all validation predictions failed")
        mse, coefficient, fit, state, prediction = min(scored, key=lambda row: (row[0], row[1]))
        self.fit_ = fit
        self.rho_ = fit.rho
        self.g_ = fit.g.copy()
        self.lambda_ = coefficient
        self.train_state_ = fit.last_state.copy()
        self.validation_state_ = state.copy()
        self.validation_mse_ = mse
        self.diagnostics_ = {
            **fit.diagnostics(), "validation_mse": mse,
            "n_train": self.n_train_, "n_validation": len(inputs),
            "n_features": self.n_features_in_, "refit_after_validation": False,
        }
        self._validated = True
        return prediction.copy()

    def test(self, embeddings: np.ndarray) -> np.ndarray:
        if not self._validated:
            raise RuntimeError("call train and validate before test")
        inputs = check_embeddings(embeddings, n_features=self.n_features_in_)
        states, _ = propagate(inputs, self.rho_, self.validation_state_)
        prediction = states @ self.g_
        if not np.isfinite(prediction).all():
            raise FloatingPointError("test predictions must be finite")
        return prediction
