import unittest

import pandas as pd

from src.datasets.sessions import assign_articles, build_sessions


class SessionAlignmentTest(unittest.TestCase):
    def test_early_close_weekend_and_split_boundary(self):
        days = pd.to_datetime(["2023-11-22", "2023-11-24", "2023-11-27"])
        prices = pd.DataFrame({"Close": [100.0, 101.0, 103.0]}, index=days)
        split = {
            "train_end": "2023-11-22",
            "validation_end": "2023-11-24",
            "test_end": "2023-11-27",
        }
        sessions = build_sessions(prices, days[0], days[-1], "XNYS", split)
        published = pd.to_datetime(
            [
                "2023-11-23 20:00:00",
                "2023-11-24 18:00:00",
                "2023-11-24 18:00:01",
                "2023-11-25 16:00:00",
            ],
            utc=True,
        )
        self.assertEqual(assign_articles(sessions, published).tolist(), [1, 1, 2, 2])
        self.assertEqual(sessions["split"].tolist(), ["validation", "test", "unlabeled"])
        self.assertEqual(sessions.loc[0, "target_date"], days[1])
        self.assertAlmostEqual(sessions.loc[1, "target_log_return"], 0.0196084713883763)
        self.assertTrue(pd.isna(sessions.loc[2, "target_log_return"]))
