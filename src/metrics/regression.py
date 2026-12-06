import numpy as np


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float | None]:
    """Compute MAE, RMSE and centered R² for aligned, finite vectors.
    """
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if targets.ndim != 1 or targets.size == 0 or predictions.shape != targets.shape:
        raise ValueError("Targets and predictions must be nonempty vectors of the same length")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Targets and predictions must be finite")

    errors = predictions - targets
    r2 = None
    if targets.size >= 2 and np.any(targets != targets[0]):
        centered = targets - np.mean(targets)
        scale = float(np.max(np.abs(centered)))
        residual_sum = float(np.sum(np.square(errors / scale)))
        total_sum = float(np.sum(np.square(centered / scale)))
        r2 = float(1.0 - residual_sum / total_sum)
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "r2": r2,
    }
