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
from .datasets.daily_targets import OUTPUT, TARGETS, build_daily_sessions
from .datasets.fnspid import iter_news as iter_fnspid, load_sample
from .datasets.sessions import assign_articles, build_sessions
from .datasets.yahoo import load_prices
from .embeddings.cache import embedding_chunks, daily_chunks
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
    if dataset["name"] not in {"nyt", "fnspid"}:
        raise ValueError("Expected NYT or FNSPID news")
    if (aggregation["method"], aggregation["frequency"]) != ("mean", "daily"):
        raise ValueError("Expected daily mean aggregation")
    if market["source"] == "daily":
        if aggregation["timezone"] != "UTC":
            raise ValueError("Daily targets require a UTC news calendar")
        path = Path(market.get("path", OUTPUT))
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run python -m src.datasets.daily_targets")
        sessions = build_daily_sessions(path, start, end, split)
    elif (market["source"], market["target"]) == ("yahoo", "close"):
        if (market["calendar"], aggregation["timezone"]) != ("XNYS", "America/New_York"):
            raise ValueError("Expected the XNYS calendar in America/New_York")
        LOGGER.info("Loading Yahoo prices for %s", market["ticker"])
        prices = load_prices(market["ticker"], start, end)
        sessions = build_sessions(prices, start, end, market["calendar"], split)
    else:
        raise ValueError("Expected daily targets or Yahoo close prices")
    start_utc = start.tz_localize(aggregation["timezone"]).tz_convert("UTC")
    end_utc = sessions["close_utc"].iloc[-1]
    text = dataset["text"]
    LOGGER.info("Loading %s articles", dataset["name"])
    cap = dataset.get("max_news_per_session")
    if dataset["name"] == "fnspid" and cap is not None:
        if text != "headline":
            raise ValueError("FNSPID supports headlines only")
        selected = load_sample(
            sessions, lambda dates: assign_articles(sessions, dates),
            start_utc, end_utc, int(cap), int(config["experiment"].get("seed", 42)), dataset,
        )
        frames = (selected,)
    else:
        frames = (
            (load_news(start_utc, end_utc, text),)
            if dataset["name"] == "nyt"
            else iter_fnspid(start_utc, end_utc, text, dataset)
        )

    encoding = config["embedding"]
    sums = np.zeros((len(sessions), encoding["dimension"]), dtype=np.float64)
    counts = np.zeros(len(sessions), dtype=np.int64)
    hits = total = 0
    encoder_state = {}
    for news in frames:
        indices = assign_articles(sessions, news["date"])
        counts += np.bincount(indices, minlength=len(sessions))
        if encoding.get("backend") == "finbert":
            for days, partial, hit in daily_chunks(
                news[text], indices, encoding, Path("data/daily_cache"), encoder_state
            ):
                sums[days] += partial
                total += 1
                hits += int(hit)
        else:
            for offset, vectors, hit in embedding_chunks(
                news[text], encoding, Path("data/embeddings"), encoder_state=encoder_state
            ):
                np.add.at(sums, indices[offset : offset + len(vectors)], vectors)
                total += 1
                hits += int(hit)
    sessions["news_count"] = counts
    means = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    summary = {
        "articles": int(counts.sum()),
        "max_news_per_session": int(counts.max()),
        "news_cap": cap,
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
    observed = np.isfinite(validation_targets)
    validation_metrics = regression_metrics(validation_targets[observed], validation_predictions[observed])
    test_predictions = model.test(embeddings[validation_end:test_end])
    test_targets = targets[validation_end:test_end]
    observed = np.isfinite(test_targets)
    if not observed.any():
        raise ValueError("No observed targets in the test split")
    return {
        "validation": validation_metrics,
        "test": regression_metrics(test_targets[observed], test_predictions[observed]),
    }


def run(config, *, prepare_only=False):
    experiment = config["experiment"]
    model = experiment.get("model")
    if not isinstance(model, str):
        raise ValueError("experiment.model must identify a class as module:ClassName")
    module, separator, class_name = model.partition(":")
    if not separator or not module or not class_name:
        raise ValueError("experiment.model must use module:ClassName")

    market = config["market"]
    daily = market["source"] == "daily"
    if daily and market["target"] not in (*TARGETS, "all"):
        raise ValueError(f"Daily target must be one of {TARGETS} or 'all'")
    model_class = None
    if not prepare_only:
        model_class = getattr(import_module(module), class_name)
        if not isinstance(model_class, type):
            raise ValueError("experiment.model must identify a model class")
        if not all(
            callable(getattr(model_class, method, None))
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
    if model_class is not None:
        summary["model"] = model
        selected = market["target"] if daily else "target_log_return"
        columns = TARGETS if selected == "all" else (selected,)
        metrics = {}
        for column in columns:
            metrics[column] = run_model(
                model_class(**experiment.get("model_kwargs", {})),
                embeddings,
                sessions[column].to_numpy(dtype=np.float64),
                summary["splits"],
            )
        if daily:
            summary["target_observations"] = {
                column: {
                    split: int(sessions.loc[sessions["split"] == split, column].count())
                    for split in ("train", "validation", "test")
                }
                for column in columns
            }
        else:
            metrics = metrics[selected]
        write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "summary.json", summary)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Prepare news features and run a time-series experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML configuration")
    parser.add_argument("--start", help="Override the first local date (YYYY-MM-DD)")
    parser.add_argument("--end", help="Override the last local date (YYYY-MM-DD)")
    parser.add_argument("--target", choices=(*TARGETS, "all"), help="Override the daily target")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare data and embeddings")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.target is not None:
        if config["market"]["source"] != "daily":
            parser.error("--target requires a daily target configuration")
        config["market"]["target"] = args.target
    for key in ("start", "end"):
        override = getattr(args, key)
        if override is not None:
            config["dataset"][key] = override
    print(run(config, prepare_only=args.prepare_only))


if __name__ == "__main__":
    main()
