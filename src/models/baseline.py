import numpy as np


class BaselineModel:
    """Baseline dynamics and regression for chronological trading-session splits."""

    def train(self, embeddings: np.ndarray, targets: np.ndarray) -> None:
        """Fit model parameters on the training split.

        embeddings contains one mean headline vector per session. targets[i]
        is the log return realized at the close following embeddings[i].
        """
        raise NotImplementedError("Implement training for the baseline model.")

    def validate(self, embeddings: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Select hyperparameters and return one prediction per validation row.

        Both arrays contain only the validation split and are aligned by row.
        """
        raise NotImplementedError("Implement validation for the baseline model.")

    def test(self, embeddings: np.ndarray) -> np.ndarray:
        """Apply the selected model and return one prediction per test row.

        embeddings contains only the test split.
        """
        raise NotImplementedError("Implement testing for the baseline model.")
