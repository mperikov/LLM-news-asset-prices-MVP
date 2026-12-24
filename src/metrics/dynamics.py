import numpy as np


def vector_r2(targets, predictions):
    """Pooled R² across all coordinates, centered per coordinate."""
    if targets.ndim != 2 or not len(targets) or predictions.shape != targets.shape:
        raise ValueError("Expected aligned, nonempty matrices")
    if np.all(targets == targets[0]):
        return None
    centered = targets - targets.mean(axis=0)
    return float(1 - np.sum((targets - predictions) ** 2) / np.sum(centered ** 2))
