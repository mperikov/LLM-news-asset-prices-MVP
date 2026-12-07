import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml

from src.datasets import fnspid
from src.embeddings.cache import daily_chunks, embedding_chunks
from src.run_experiment import prepare, run


class FNSPIDTest(TestCase):
    def test_publication_times(self):
        dates = fnspid.publication_times(pd.Series([
            "2020-06-05 06:30:54 UTC", "2020-06-05", "2020-06-05 00:00:00 UTC",
            "2020-06-05 12:00:00", "2020-06-05T12:00:00-04:00", "invalid",
        ]))
        expected = pd.to_datetime([
            "2020-06-05 06:30:54+00:00", "2020-06-06 04:00:00+00:00",
            "2020-06-06 04:00:00+00:00", "2020-06-06 04:00:00+00:00",
            "2020-06-05 16:00:00+00:00", None,
        ], utc=True)
        pd.testing.assert_index_equal(pd.DatetimeIndex(dates), expected)

    def test_news_cache_and_deduplication(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "source.parquet"
            pd.DataFrame({
                "Date": ["2020-06-05 06:30:54 UTC"] * 2 + ["2020-06-07", "2021-01-01"],
                "Article_title": ["headline", " headline ", "weekend", "out of range"],
            }).to_parquet(path)
            with patch.object(fnspid, "RAW_DIR", Path(temp) / "cache"):
                with patch.object(fnspid, "raw_paths", return_value=iter([path])):
                    start = pd.Timestamp("2020-06-01", tz="UTC")
                    end = pd.Timestamp("2020-06-09", tz="UTC")
                    frames = list(fnspid.iter_news(start, end, "headline"))
                    self.assertEqual(frames[0]["headline"].tolist(), ["headline", "weekend"])
                with patch.object(fnspid, "raw_paths", side_effect=AssertionError("cache miss")):
                    cached = list(fnspid.iter_news(start, end, "headline"))
                pd.testing.assert_frame_equal(frames[0], cached[0])

    def test_raw_paths_local_only(self):
        with TemporaryDirectory() as temp:
            raw = Path(temp)
            with patch.object(fnspid, "RAW_DIR", raw):
                with self.assertRaises(FileNotFoundError):
                    list(fnspid.raw_paths())
                for name in fnspid.FILES:
                    (raw / name).touch()
                self.assertEqual(list(fnspid.raw_paths()), [raw / name for name in fnspid.FILES])

    def test_compact_cache_resume(self):
        config = {
            "backend": "finbert",
            "dimension": 2,
            "batch_size": 2,
            "model": "test",
            "revision": "test",
            "normalize": True,
        }
        texts = pd.Series(["a", "b", "c"])
        ids = np.array([0, 0, 1])
        vectors = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        with TemporaryDirectory() as temp:
            with patch("src.embeddings.cache.FinBERTEncoder") as encoder:
                encoder.return_value.encode.return_value = vectors
                first = list(daily_chunks(texts, ids, config, Path(temp), {}))
            with patch("src.embeddings.cache.FinBERTEncoder", side_effect=AssertionError("cache miss")):
                second = list(daily_chunks(texts, ids, config, Path(temp), {}))
            np.testing.assert_array_equal(first[0][0], [0, 1])
            np.testing.assert_array_equal(first[0][1], [[4, 6], [5, 6]])
            np.testing.assert_array_equal(second[0][1], first[0][1])
            self.assertFalse(first[0][2])
            self.assertTrue(second[0][2])

    def test_sentence_transformer_cache_key_unchanged(self):
        config = {
            "model": "test",
            "revision": "test",
            "dimension": 2,
            "normalize": True,
            "batch_size": 2,
        }
        settings = {
            "format": 1,
            "model": "test",
            "revision": "test",
            "normalize": True,
            "prefix": "",
            "dimension": 2,
        }
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        texts = pd.Series(["a", "b"])
        expected = np.eye(2, dtype=np.float32)
        module = Mock()
        module.SentenceTransformer.return_value.encode.return_value = expected
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.dict("sys.modules", {"sentence_transformers": module}):
                first = list(embedding_chunks(texts, config, directory))
                second = list(embedding_chunks(texts, config, directory))
            module.SentenceTransformer.assert_called_once()
            self.assertTrue((directory / key).is_dir())
            self.assertFalse(first[0][2])
            self.assertTrue(second[0][2])
            np.testing.assert_array_equal(second[0][1], expected)

    def test_download_only_missing_files(self):
        with TemporaryDirectory() as temp:
            raw = Path(temp)
            local = raw / fnspid.FILES[0]
            local.touch()
            downloaded = raw / "Stock_news" / fnspid.FILES[1]

            def fake_download(**kwargs):
                self.assertEqual(kwargs["revision"], fnspid.REVISION)
                self.assertEqual(kwargs["filename"], f"Stock_news/{fnspid.FILES[1]}")
                downloaded.parent.mkdir()
                downloaded.touch()
                return str(downloaded)

            config = {"raw_dir": str(raw), "download": True}
            with patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as download:
                self.assertEqual(list(fnspid.raw_paths(config)), [local, downloaded])
                self.assertEqual(list(fnspid.raw_paths(config)), [local, downloaded])
            download.assert_called_once()

    def test_full_pipeline_with_local_files_and_cached_encoder(self):
        config = yaml.safe_load(Path("configs/fnspid_finbert.yaml").read_text())
        config["dataset"].update(start="2023-11-20", end="2023-11-28", download=False)
        config["split"].update(train_end="2023-11-22", validation_end="2023-11-24",
                               test_end="2023-11-28")
        config["embedding"].update(dimension=2, checkpoint_size=2)
        config["dataset"]["max_news_per_session"] = 2
        days = pd.to_datetime(["2023-11-20", "2023-11-21", "2023-11-22",
                               "2023-11-24", "2023-11-27", "2023-11-28"])
        prices = pd.DataFrame({"Close": [100., 101., 99., 102., 100., 103.]}, index=days)
        news = pd.DataFrame({
            "Date": [f"{day:%Y-%m-%d} 12:00:00 UTC" for day in days for _ in range(3)],
            "Article_title": [f"headline {i}" for i in range(18)],
        })
        cwd = Path.cwd()
        with TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                raw = Path("data/raw")
                raw.mkdir(parents=True)
                news.iloc[:10].to_parquet(raw / fnspid.FILES[0])
                news.iloc[9:].to_parquet(raw / fnspid.FILES[1])

                def fake_encode(texts, batch_size):
                    values = np.array([int(t.rsplit(" ", 1)[1]) for t in texts], dtype=np.float32)
                    return np.column_stack((values, np.ones_like(values)))

                with patch("src.run_experiment.load_prices", return_value=prices):
                    with patch("src.embeddings.cache.FinBERTEncoder") as encoder:
                        encoder.return_value.encode.side_effect = fake_encode
                        sessions, means, summary = prepare(config)
                    self.assertEqual(summary["articles"], 12)
                    self.assertEqual(summary["max_news_per_session"], 2)
                    self.assertEqual(sessions["news_count"].tolist(), [2] * 6)
                    self.assertEqual(means.shape, (6, 2))
                    self.assertEqual(summary["embedding_cache_chunks"]["computed"], 6)
                    with patch("src.embeddings.cache.FinBERTEncoder",
                               side_effect=AssertionError("encoder cache miss")):
                        with patch("src.datasets.fnspid.iter_sampling_frames",
                                   side_effect=AssertionError("sample cache miss")):
                            directory = run(config)
                    self.assertTrue((directory / "metrics.json").is_file())
                    np.testing.assert_array_equal(np.load(directory / "embeddings.npy"), means)
            finally:
                os.chdir(cwd)

    def test_global_cap_and_reproducibility(self):
        frame = pd.DataFrame({
            "date": pd.to_datetime(
                ["2020-01-02 12:00Z"] * 10 + ["2020-01-03 12:00Z"] * 8
            ),
            "headline": [f"news {i}" for i in range(18)],
        })
        duplicate = frame.iloc[[2, 10]]
        assign = lambda dates: (dates.dt.day - 2).to_numpy()
        start = pd.Timestamp("2020-01-02", tz="UTC")
        end = pd.Timestamp("2020-01-04", tz="UTC")
        sample = lambda batches: fnspid.sample_frames(batches, assign, start, end, 3, 42)
        a = sample([frame.iloc[:5], frame.iloc[5:13], frame.iloc[13:], duplicate])
        b = sample([duplicate, frame.sample(frac=1, random_state=1)])
        pd.testing.assert_frame_equal(a, b)
        np.testing.assert_array_equal(a.groupby("session").size(), [3, 3])
