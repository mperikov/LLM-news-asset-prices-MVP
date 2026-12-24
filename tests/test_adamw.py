from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import yaml

from src.models.dynamics import propagate
from src.models.matrix import MatrixDynamics, _Fit
from src.run_log_return_grid import encode, jobs, predict_returns


VARIANTS = [
    ("diagonal", "diagonal"), ("diagonal", "full"),
    ("full", "diagonal"), ("full", "full"),
]


class AdamWTest(unittest.TestCase):
    def test_joint_gradients_including_warmup(self):
        rng = np.random.default_rng(42)
        news = rng.normal(size=(12, 3))

        def score(a, b):
            return _Fit.score(propagate(a, news, 0.0), 3, a, b)

        for a_type, b_type in VARIANTS:
            with self.subTest(a=a_type, b=b_type):
                a, b = [
                    rng.normal(scale=0.15, size=3 if kind == "diagonal" else (3, 3))
                    for kind in (a_type, b_type)
                ]
                fit = score(a, b)
                for param, grad in [(a, fit.gradient(3)), (b, fit.gradient_b(3))]:
                    numerical = np.zeros_like(param)
                    for index in np.ndindex(param.shape):
                        original = param[index]
                        param[index] = original + 1e-6
                        plus = score(a, b).loss
                        param[index] = original - 1e-6
                        minus = score(a, b).loss
                        param[index] = original
                        numerical[index] = (plus - minus) / 2e-6
                    np.testing.assert_allclose(grad, numerical, atol=1e-8)

    def test_adamw_decays_both_matrices(self):
        model = MatrixDynamics(a_type="diagonal", b_type="full", warmup=1,
                               max_iter=1, learning_rate=.05, weight_decay=.2)
        model.train(np.ones((2, 1)))
        start = .5 * (1 - .05 * .2)
        change = .05 * 2 / (2 + 1e-8)
        self.assertAlmostEqual(model.a_[0], start - change)
        self.assertAlmostEqual(model.b_[0, 0], start + change)

    def test_forecast_precedes_current_observation(self):
        model = MatrixDynamics(a_type="full", b_type="diagonal", warmup=1,
                               max_iter=2, weight_decay=.1)
        data = np.random.default_rng(42).normal(size=(12, 3))
        model.train(data[:6])
        model.validate(data[6:9])
        _, predictions = model.test(data[9:])
        changed = data[9:].copy()
        changed[1] += 10
        _, updated = model.test(changed)
        np.testing.assert_array_equal(predictions[:2], updated[:2])
        self.assertFalse(np.allclose(predictions[2], updated[2]))

    def test_readout_excludes_warmup_and_future_returns(self):
        forecasts = np.arange(10.)[:, None]
        expected = 3 * forecasts[:, 0] + 1
        values = expected.copy()
        values[:2] = values[6:] = -100.
        predicted = predict_returns("news", forecasts, None, values, 2, 6, 1.)
        np.testing.assert_allclose(predicted, expected)

    def test_joint_pca_preserves_return_channel(self):
        raw = np.random.default_rng(42).normal(size=(10, 5))
        values = np.arange(10.)
        inputs, scale, pca = encode("joint", raw, values, 6, 2, 42)
        np.testing.assert_allclose(pca.mean_, raw[:6].mean(axis=0))
        self.assertAlmostEqual(inputs[:6, -1].var(), raw[:6].var(axis=0).sum())
        np.testing.assert_allclose(inputs[:, -1] / scale, values)

    def test_archived_scores_cover_grid(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((root / "configs/log_return_grid_adamw_decay.yaml").read_text())
        folder = root / "output/adamw_report"
        results = pd.read_csv(folder / "test_results.csv")
        keys = ["mode", "pca", "pair"]
        expected = [(mode, k or 0, pair, wd) for _, _, mode, k, pair, wd in jobs(config, root)]
        self.assertEqual(len(expected), 500)
        self.assertEqual(list(results[keys + ["weight_decay"]].itertuples(index=False, name=None)),
                         expected)
