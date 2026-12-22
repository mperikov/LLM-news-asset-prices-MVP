from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.datasets.daily_targets import TARGETS, build_daily_sessions
from src.datasets.sessions import assign_articles
from src.models.baseline import BaselineModel
from src.models.rho_identity import propagate


class DailyTargetsTest(unittest.TestCase):
    def test_calendar_keeps_weekends_and_labels_the_following_day(self):
        days = pd.date_range("2023-12-01", "2023-12-04")
        series = pd.DataFrame(
            [[6, 10, 85.0], [7, 11, np.nan], [8, 12, np.nan], [9, 13, 83.3]],
            columns=TARGETS,
            index=days.rename("date"),
        )
        split = {
            "train_end": "2023-12-02",
            "validation_end": "2023-12-03",
            "test_end": "2023-12-04",
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "targets.csv"
            series.to_csv(path)
            sessions = build_daily_sessions(path, days[0], days[-1], split)

        self.assertEqual(sessions["session_date"].tolist(), list(days))
        self.assertEqual(sessions["split"].tolist(), ["train", "validation", "test", "unlabeled"])
        self.assertEqual(sessions["wikipedia_views"].iloc[:3].tolist(), [11, 12, 13])
        brent_column = "brent_price_usd_per_barrel"
        self.assertEqual(sessions[brent_column].notna().tolist(), [False, False, True, False])
        self.assertAlmostEqual(sessions.loc[2, brent_column], 83.3)
        published = pd.to_datetime(["2023-12-02T00:00:00Z", "2023-12-03T00:00:00Z"])
        self.assertEqual(assign_articles(sessions, published).tolist(), [1, 2])

    def test_missing_labels_remain_in_state_but_do_not_affect_fit(self):
        inputs = np.array([[1.0], [4.0], [2.0], [1.0], [3.0], [2.0]])
        states, _ = propagate(inputs, rho=0.5)
        targets = 3 * states[:, 0]
        targets[[1, 3]] = np.nan
        model = BaselineModel(lambdas=(0.0,), fixed_rho=0.5)
        model.train(inputs[:3], targets[:3])
        validation = model.validate(inputs[3:5], targets[3:5])
        np.testing.assert_allclose(validation, 3 * states[3:5, 0])
        np.testing.assert_allclose(model.test(inputs[5:]), targets[5:])
        self.assertEqual(model.rho_, 0.5)
