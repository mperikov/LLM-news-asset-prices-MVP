import argparse
from datetime import datetime, timezone
from importlib import import_module
import json
import logging
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import yaml

from .datasets.nyt import load_news
from .datasets.sessions import assign_articles, build_sessions
from .datasets.yahoo import load_prices
from .embeddings.cache import embedding_chunks
from .metrics.regression import regression_metrics


LOGGER = logging.getLogger(__name__)


def prepare(config):
    dataset = config["dataset"]
    market = config["market"]
    split = config["split"]
    aggregation = config["aggregation"]
    start, end = pd.Timestamp(dataset["start"]), pd.Timestamp(dataset["end"])
    train_end, validation_end, test_end = (
        pd.Timestamp(split[key]) for key in ("train_end", "validation_end", "test_end")
    )
    if start > end or not train_end < validation_end < test_end or end > test_end:
        raise ValueError("Check dataset dates and chronological split boundaries")
    if (dataset["name"], market["source"], market["target"]) != ("nyt", "yahoo", "close"):
        raise ValueError("Expected the NYT dataset and Yahoo close prices")
    if (aggregation["method"], aggregation["frequency"]) != ("mean", "daily"):
        raise ValueError("Expected daily mean aggregation")
    if (market["calendar"], aggregation["timezone"]) != ("XNYS", "America/New_York"):
        raise ValueError("Expected the XNYS calendar in America/New_York")

    LOGGER.info("Loading Yahoo prices for %s", market["ticker"])
    prices = load_prices(market["ticker"], start, end)
    sessions = build_sessions(prices, start, end, market["calendar"], split)
    start_utc = start.tz_localize(aggregation["timezone"]).tz_convert("UTC")
    end_utc = sessions["close_utc"].iloc[-1]
    text = dataset["text"]
    LOGGER.info("Loading NYT articles")
    news = load_news(start_utc, end_utc, text)
    indices = assign_articles(sessions, news["date"])
    counts = np.bincount(indices, minlength=len(sessions))
    sessions["news_count"] = counts

    encoding = config["embedding"]
    sums = np.zeros((len(sessions), encoding["dimension"]), dtype=np.float64)
    hits = total = 0
    for offset, vectors, hit in embedding_chunks(news[text], encoding, Path("data/embeddings")):
        np.add.at(sums, indices[offset : offset + len(vectors)], vectors)
        total += 1
        hits += int(hit)
    means = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    summary = {
        "articles": len(news),
        "sessions": len(sessions),
        "sessions_without_news": int((counts == 0).sum()),
        "embedding_dimension": means.shape[1],
        "embedding_cache_chunks": {"hits": hits, "computed": total - hits},
        "splits": {
            key: int((sessions["split"] == key).sum())
            for key in ("train", "validation", "test", "unlabeled")
        },
    }
    return sessions, means, summary


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_model(model, embeddings, targets, split_counts):
    train_end = split_counts["train"]
    validation_end = train_end + split_counts["validation"]
    test_end = validation_end + split_counts["test"]
    if not 0 < train_end < validation_end < test_end:
        raise ValueError("Model runs require nonempty train, validation, and test splits")

    model.train(embeddings[:train_end], targets[:train_end])
    validation_targets = targets[train_end:validation_end]
    validation_predictions = model.validate(
        embeddings[train_end:validation_end], validation_targets
    )
    validation_metrics = regression_metrics(validation_targets, validation_predictions)
    test_predictions = model.test(embeddings[validation_end:test_end])
    return {
        "validation": validation_metrics,
        "test": regression_metrics(targets[validation_end:test_end], test_predictions),
    }


def run(config, *, prepare_only=False):
    experiment = config["experiment"]
    model = experiment.get("model")
    if not isinstance(model, str):
        raise ValueError("experiment.model must identify a class as module:ClassName")
    module, separator, class_name = model.partition(":")
    if not separator or not module or not class_name:
        raise ValueError("experiment.model must use module:ClassName")

    model_instance = None
    if not prepare_only:
        model_class = getattr(import_module(module), class_name)
        if not isinstance(model_class, type):
            raise ValueError("experiment.model must identify a model class")
        model_instance = model_class()
        if not all(
            callable(getattr(model_instance, method, None))
            for method in ("train", "validate", "test")
        ):
            raise ValueError("Model classes must implement train, validate, and test")

    name = experiment["name"]
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("experiment.name must be a directory name")
    results = Path("results") / name
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(mkdtemp(prefix=f"{stamp}-", dir=results))
    LOGGER.info("Run directory: %s", run_dir)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    sessions, embeddings, summary = prepare(config)
    sessions.to_csv(run_dir / "sessions.csv", index=False)
    np.save(run_dir / "embeddings.npy", embeddings, allow_pickle=False)
    summary["model"] = None
    if model_instance is not None:
        summary["model"] = model
        metrics = run_model(
            model_instance,
            embeddings,
            sessions["target_log_return"].to_numpy(dtype=np.float64),
            summary["splits"],
        )
        write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "summary.json", summary)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Prepare NYT/S&P 500 features and run an experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML configuration")
    parser.add_argument("--start", help="Override the first local date (YYYY-MM-DD)")
    parser.add_argument("--end", help="Override the last local date (YYYY-MM-DD)")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare data and embeddings")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for key in ("start", "end"):
        override = getattr(args, key)
        if override is not None:
            config["dataset"][key] = override
    print(run(config, prepare_only=args.prepare_only))


if __name__ == "__main__":
    main()
