import numpy as np


def configure_pca(settings, seed):
    """Build the optional PCA from the experiment configuration."""
    if settings is None:
        return None
    if not isinstance(settings, dict):
        raise ValueError("reduction must be a mapping")

    method = settings.get("method", "none")
    if method == "none" and settings.keys() <= {"method"}:
        return None
    if method != "pca":
        raise ValueError("Set reduction.method to pca to use PCA settings, or none to disable it")
    unknown = settings.keys() - {"method", "n_components", "whiten", "svd_solver"}
    if unknown:
        raise ValueError(f"Unknown reduction settings: {', '.join(sorted(unknown))}")

    components = settings.get("n_components")
    is_count = type(components) is int and components > 0
    is_fraction = type(components) is float and 0 < components < 1
    if not (is_count or is_fraction):
        raise ValueError("reduction.n_components must be a positive integer or a fraction between 0 and 1")
    whiten = settings.get("whiten", False)
    if not isinstance(whiten, bool):
        raise ValueError("reduction.whiten must be a boolean")
    solver = settings.get("svd_solver", "full")
    if solver not in ("full", "randomized"):
        raise ValueError("reduction.svd_solver must be full or randomized")
    if is_fraction and solver != "full":
        raise ValueError("A variance fraction requires reduction.svd_solver: full")

    from sklearn.decomposition import PCA

    return PCA(n_components=components, whiten=whiten, svd_solver=solver, random_state=seed)


def reduce_with_pca(embeddings, train_rows, news_rows, pca):
    """Fit on training sessions with headlines and keep missing-news rows at zero."""
    training = embeddings[train_rows & news_rows].astype(np.float64)
    max_components = min(len(training) - 1, embeddings.shape[1])
    if max_components < 1:
        raise ValueError("PCA requires at least two training sessions with headlines")
    if isinstance(pca.n_components, int) and pca.n_components > max_components:
        raise ValueError(f"PCA can fit at most {max_components} components for this training split")
    if np.all(training == training[0]):
        raise ValueError("PCA requires variation across the training session embeddings")

    pca.fit(training)
    if pca.whiten:
        singular_values = pca.singular_values_
        tolerance = np.finfo(training.dtype).eps * max(training.shape) * singular_values[0]
        if singular_values[-1] <= tolerance:
            raise ValueError("PCA whitening requires nonzero variance in all retained components")

    reduced = np.zeros((len(embeddings), pca.n_components_), dtype=np.float32)
    reduced[news_rows] = pca.transform(embeddings[news_rows])
    return reduced, {
        "method": "pca",
        "input_dimension": embeddings.shape[1],
        "training_sessions": len(training),
        "explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
    }
