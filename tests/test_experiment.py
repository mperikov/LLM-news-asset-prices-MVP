import unittest
from unittest.mock import Mock

import numpy as np

from src.run_experiment import run_model


class ExperimentTest(unittest.TestCase):
    def test_stages_receive_only_their_split(self):
        embeddings = np.arange(12, dtype=np.float32).reshape(6, 2)
        targets = np.array([0.0, 1.0, 2.0, 3.0, 4.0, np.nan])
        model = Mock()
        model.validate.return_value = np.array([2.0])
        model.test.return_value = np.array([4.0, 6.0])

        metrics = run_model(
            model, embeddings, targets, {"train": 2, "validation": 1, "test": 2}
        )

        self.assertEqual([call[0] for call in model.mock_calls], ["train", "validate", "test"])
        train, validation, test = model.mock_calls
        np.testing.assert_array_equal(train.args[0], embeddings[:2])
        np.testing.assert_array_equal(train.args[1], targets[:2])
        np.testing.assert_array_equal(validation.args[0], embeddings[2:3])
        np.testing.assert_array_equal(validation.args[1], targets[2:3])
        self.assertEqual(validation.kwargs, {})
        self.assertEqual(len(test.args), 1)
        np.testing.assert_array_equal(test.args[0], embeddings[3:5])
        self.assertEqual(test.kwargs, {})
        self.assertEqual(metrics["validation"], {"mae": 0.0, "rmse": 0.0, "r2": None})
        self.assertEqual(metrics["test"]["mae"], 1.5)
        self.assertAlmostEqual(metrics["test"]["rmse"], 2.5**0.5)
        self.assertEqual(metrics["test"]["r2"], -9.0)
