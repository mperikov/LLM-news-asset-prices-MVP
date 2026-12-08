import unittest

import numpy as np

from src.embeddings.reduction import configure_pca, reduce_with_pca


class PCAReductionTest(unittest.TestCase):
    def test_fit_uses_only_training_rows_with_news(self):
        embeddings = np.array([[1, 3], [0, 0], [3, 3], [2, 1_000], [0, 0]], dtype=np.float32)
        pca = configure_pca({"method": "pca", "n_components": 0.95, "whiten": True}, seed=42)
        reduced, metadata = reduce_with_pca(
            embeddings,
            np.array([True, True, True, False, False]),
            np.array([True, False, True, True, False]),
            pca,
        )

        self.assertEqual(reduced.shape, (5, 1))
        self.assertEqual(reduced.dtype, np.float32)
        np.testing.assert_array_equal(pca.mean_, [2, 3])
        np.testing.assert_allclose(np.abs(reduced[[0, 2], 0]), np.sqrt(0.5))
        np.testing.assert_array_equal(reduced[[1, 3, 4], 0], [0, 0, 0])
        self.assertEqual(metadata["training_sessions"], 2)
        self.assertAlmostEqual(metadata["explained_variance_ratio"], 1.0)

    def test_too_many_components_is_rejected(self):
        pca = configure_pca({"method": "pca", "n_components": 2}, seed=42)
        rows = np.array([True, True])
        with self.assertRaisesRegex(ValueError, "at most 1 components"):
            reduce_with_pca(np.eye(2, dtype=np.float32), rows, rows, pca)
