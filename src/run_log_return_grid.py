"""Reproduce the AdamW study of next-session S&P 500 log returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from .datasets.yahoo import load_prices
from .embeddings.reduction import configure_pca
from .metrics.dynamics import vector_r2
from .metrics.regression import regression_metrics
from .models.dynamics import apply_matrix
from .run_experiment import prepare, write_json


def log_returns(close, previous_close):
    """Return ending at each session, including the first day of the sample."""
    prices = np.r_[previous_close, close]
    if not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("Log returns require positive finite closes")
    return np.log(prices[1:] / prices[:-1])


def prepare_inputs(config, root):
    sessions, raw, _ = prepare(config)
    sessions = sessions[["session_date", "close", "news_count"]].copy()
    first = sessions.session_date.iloc[0]
    history = load_prices(config["market"]["ticker"], first - pd.Timedelta(days=14),
                          first - pd.Timedelta(days=1))
    sessions["log_return"] = log_returns(sessions.close.to_numpy(), history.Close.iloc[-1])
    # Here row t contains the return ending at t, forecast from t-1.
    sessions["split"] = np.select(
        [sessions.session_date <= pd.Timestamp(config["split"][key])
         for key in ("train_end", "validation_end")],
        ["train", "validation"], default="test")
    sessions.to_csv(root / "sessions.csv", index=False)
    np.save(root / "embeddings.npy", raw)


def encode(mode, raw, values, end, k, seed):
    """Keep the scalar channel invertible. Match block variance on train only."""
    if mode == "return":
        return values[:, None], 1., None
    scale = 1.
    if mode == "joint":
        scale = np.sqrt(raw[:end].var(axis=0).sum()) / values[:end].std()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Both training blocks need positive variance")
    pca = None
    news = raw
    if k is not None:
        pca = configure_pca(dict(method="pca", n_components=k), seed)
        pca.fit(raw[:end])
        news = pca.transform(raw).astype(np.float32).astype(float)
    inputs = np.column_stack((news, values * scale)) if mode == "joint" else news
    return inputs, scale, pca


def predict_returns(mode, forecasts, innovations, values, warmup, end, scale):
    if mode != "news":
        return innovations[:, -1] / scale
    # Fit the affine readout only on training forecasts after warmup.
    design = np.column_stack((forecasts, np.ones(len(forecasts))))
    train = slice(warmup, end)
    coef = np.linalg.lstsq(design[train], values[train], rcond=None)[0]
    return design @ coef


def return_scores(actual, predicted):
    score = regression_metrics(actual, predicted)
    return dict(mae_pct=100 * score["mae"], rmse_pct=100 * score["rmse"], return_r2=score["r2"])


def run_one(job):
    root, experiment, mode, k, pair, decay = job
    sessions = pd.read_csv(root / "sessions.csv", converters={"log_return": float})
    raw = np.load(root / "embeddings.npy").astype(float)
    values = sessions.log_return.to_numpy()
    end = int((sessions.split == "train").sum())
    val = end + int((sessions.split == "validation").sum())
    if not 0 < end < val < len(raw):
        raise ValueError("All three chronological splits must be nonempty")
    module, cls = experiment["model"].split(":")
    types = {"D": "diagonal", "F": "full"}
    model = getattr(import_module(module), cls)(
        a_type=types[pair[0]], b_type=types[pair[1]], weight_decay=decay,
        **experiment["model_params"])
    with threadpool_limits(limits=1):
        inputs, scale, pca = encode(mode, raw, values, end, k, experiment["seed"])
        pieces = [model.train(inputs[:end]), model.validate(inputs[end:val]), model.test(inputs[val:])]
        states, forecast = (np.vstack(blocks) for blocks in zip(*pieces))
        previous = np.vstack((np.zeros(inputs.shape[1]), states[:-1]))
        innovations = forecast - apply_matrix(model.a_, previous)
        pred = predict_returns(mode, forecast, innovations, values, model.warmup, end, scale)

        # Score inputs in their original space, including the scaled return in joint mode.
        truth, reconstructed = inputs[val:], innovations[val:]
        if pca is not None:
            truth = raw[val:]
            reconstructed = pca.inverse_transform(innovations[val:, :k])
            if mode == "joint":
                truth = np.column_stack((truth, values[val:] * scale))
                reconstructed = np.column_stack((reconstructed, innovations[val:, -1]))
        return dict(mode=mode, pca=k or 0, pair=pair, weight_decay=decay,
                    state_r2=vector_r2(states[val:], forecast[val:]),
                    input_r2=vector_r2(truth, reconstructed),
                    **return_scores(values[val:], pred[val:]))


def jobs(config, root):
    for mode in config["inputs"]:
        if mode not in {"return", "news", "joint"}:
            raise ValueError(f"Unknown input mode {mode}")
        for k in ([None] if mode == "return" else config["news_components"]):
            for pair in config["matrices"]:
                for decay in config["weight_decays"]:
                    yield root, config["experiment"], mode, k, pair, decay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    Path("results").mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix="adamw_", dir="results"))
    print(root, flush=True)
    write_json(root / "settings.json", config)
    prepare_inputs(config, root)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        frame = pd.DataFrame(pool.map(run_one, jobs(config, root)))
    frame.to_csv(root / "test_results.csv", index=False)


if __name__ == "__main__":
    main()
