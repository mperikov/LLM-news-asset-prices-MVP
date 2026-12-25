"""Test metrics and paired moving-block bootstrap."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from market_data import prepare, moving_average, news_average_baseline
from utils import csv_write, save_npz

GOALS = {"price": ("prices", "news", "joint_price"),
         "return": ("returns", "news", "joint_return")}
LABELS = {
    "prices": "EM: цены",
    "returns": "EM: логдоходности",
    "news": "EM: новости + регрессия",
    "joint_price": "EM: новости + цены",
    "joint_return": "EM: новости + логдоходности",
    "mean5_news": "Среднее 5 эмбеддингов + регрессия",
    "mean5": "Среднее за 5 дней",
    "last_close": "Последнее закрытие",
}


def metric(actual, prediction, goal):
    error = prediction - actual
    mse = float(np.mean(error**2))
    variance = float(np.mean((actual-actual.mean())**2))
    return dict(mse=mse, rmse=float(np.sqrt(mse)), mae=float(np.mean(abs(error))),
                r2=float(1-mse/variance) if variance else None,
                mape=float(100*np.mean(abs(error/actual))) if goal == "price" else None)


def block_weights(n, block=20, repeats=2000, seed=20261222):
    """Sample consecutive blocks of dates with replacement, truncated to n."""
    rng = np.random.default_rng(seed)
    length = min(block, n)
    starts = rng.integers(0, n-length+1, size=(repeats, int(np.ceil(n/length)), 1))
    indices = (starts+np.arange(length)).reshape(repeats, -1)[:, :n]
    return np.stack([np.bincount(row, minlength=n) for row in indices]).astype(np.float64)


def paired_bootstrap(actual, first, second, block=20, repeats=2000, seed=20261222):
    """Intervals for MSE difference and percentage change, paired by date."""
    x, z = (first-actual)**2, (second-actual)**2
    w = block_weights(len(actual), block, repeats, seed)
    delta = w @ (x-z) / len(actual)
    ratio = (w @ x / (w @ z) - 1) * 100
    lo, hi = np.quantile(delta, [.025, .975])
    rlo, rhi = np.quantile(ratio, [.025, .975])
    return dict(delta_mse=float((x-z).mean()), low=float(lo), high=float(hi),
                change_percent=float((x.mean()/z.mean()-1)*100),
                percent_low=float(rlo), percent_high=float(rhi),
                repeats=repeats, block=block, n=len(actual))


def baseline_predictions(directory=None):
    split = prepare("news")
    v, end = split.v, split.end
    rows, choices = [], []
    for goal, actual in split.targets.items():
        if goal == "price":
            average = moving_average(actual)[v-1:end-1]
            last = actual[v-1:end-1]
        else:
            average = moving_average(actual[1:])[v-2:end-2]
            last = np.zeros(end-v)
        news, settings, arrays = news_average_baseline(split, goal)
        choices.append(dict(goal=goal, mode="mean5_news", **settings))
        if directory is not None:
            save_npz(Path(directory)/f"mean5_news_{goal}.npz", **arrays)
        for mode, forecast in (("mean5", average), ("last_close", last), ("mean5_news", news)):
            rows.extend(dict(goal=goal, mode=mode, d=0, date=str(split.dates[i]),
                             actual=float(actual[i]), prediction=float(value))
                        for i, value in enumerate(forecast, v))
    return rows, choices


def summarize(predictions, choices):
    split = prepare("news")
    v, end = split.v, split.end
    groups = defaultdict(list)
    for r in predictions:
        groups[r["goal"], r["mode"], int(r["d"])].append(r)
    metrics, data = [], {}
    for (goal, mode, d), rows in groups.items():
        rows.sort(key=lambda r: r["date"])
        np.testing.assert_array_equal([r["date"] for r in rows], split.dates[v:end])
        actual = np.array([float(r["actual"]) for r in rows])
        forecast = np.array([float(r["prediction"]) for r in rows])
        np.testing.assert_allclose(actual, split.targets[goal][v:end], rtol=1e-12, atol=1e-12)
        data[goal, mode, d] = (actual, forecast)
        metrics.append(dict(goal=goal, mode=mode, d=d, n=len(actual),
                            **metric(actual, forecast, goal)))
    for r in choices:
        key = (r["goal"], r["mode"], int(r["d"]))
        actual, forecast = data[key]
        data[r["goal"], r["mode"], -1] = (actual, forecast)
        metrics.append(dict(goal=r["goal"], mode=r["mode"], d=-1, n=len(actual),
                            **metric(actual, forecast, r["goal"])))
    pairs = []
    for goal, modes in GOALS.items():
        joint = modes[2]
        for a, b, d2 in [(joint, modes[0], -1), (joint, "last_close", 0),
                         (modes[0], "last_close", 0), ("news", "mean5_news", 0)]:
            if (goal, a, -1) not in data or (goal, b, d2) not in data:
                continue
            actual, first = data[goal, a, -1]
            _, second = data[goal, b, d2]
            for block in (10, 20, 40):
                pairs.append(dict(goal=goal, first=a, second=b,
                                  **paired_bootstrap(actual, first, second, block)))
    return metrics, pairs


def write_report(directory, metrics, choices, pairs, max_iter=15):
    directory = Path(directory)
    lookup = {(r["goal"], r["mode"], int(r["d"])): r for r in metrics}
    dimensions = {(r["goal"], r["mode"]): r["d"] for r in choices}
    text = ["# Сравнение EM на исходном разбиении MVP",
            "Train 2013, validation 754, test 1006 целевых дат (2020–2023). "
            f"Лимит EM {max_iter}, выбор шага и размерности по валидации."]
    for goal, modes in GOALS.items():
        title = "Цена закрытия" if goal=="price" else "Логдоходность"
        headers = ["Модель", "d", "MSE", "RMSE", "MAE", "R²"]
        if goal == "price":
            headers.append("MAPE, %")
        table = ["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |"]
        for mode in (*modes, "mean5_news", "mean5", "last_close"):
            d = -1 if mode in modes else 0
            if (goal, mode, d) not in lookup:
                continue
            r = lookup[goal, mode, d]
            label = "Нулевой прогноз" if goal=="return" and mode=="last_close" else LABELS[mode]
            values = [label, str(dimensions.get((goal, mode), "—")),
                      f"{r['mse']:.{2 if goal=='price' else 8}f}",
                      f"{r['rmse']:.6f}", f"{r['mae']:.6f}", f"{r['r2']:.6f}"]
            if goal == "price":
                values.append(f"{r['mape']:.3f}")
            table.append("| "+" | ".join(values)+" |")
        text.extend([f"## {title}", "\n".join(table)])
    text.append("## Парный бутстрэп (блок 20, 2000 повторов)")
    table = ["| Цель | Модель | Сравнение | ΔMSE, % | 95% ДИ, % |",
             "| --- | --- | --- | --- | --- |"]
    for r in pairs:
        if int(r["block"]) != 20:
            continue
        title = "Цена" if r["goal"]=="price" else "Логдоходность"
        second = ("Нулевой прогноз" if r["goal"]=="return" and r["second"]=="last_close"
                  else LABELS[r["second"]])
        table.append(f"| {title} | {LABELS[r['first']]} | {second} | {r['change_percent']:+.3f} | "
                     f"[{r['percent_low']:+.3f}, {r['percent_high']:+.3f}] |")
    text.append("\n".join(table))
    if plot_dimensions(directory, metrics):
        text.append("![MSE по размерностям](mse_by_dimension.png)")
    (directory/"RESULTS.md").write_text("\n\n".join(text)+"\n")


def plot_dimensions(directory, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["goal"], r["mode"], int(r["d"])): r for r in metrics}
    dimensions = sorted({d for _, _, d in lookup if d > 0})
    if not dimensions:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for ax, (goal, modes) in zip(axes, GOALS.items()):
        for mode, color in zip(modes, ("#2369b5", "#b66a36", "#238266")):
            d = [i for i in dimensions if (goal, mode, i) in lookup]
            if d:
                ax.plot(d, [lookup[goal, mode, i]["mse"] for i in d], "o-",
                        label=LABELS[mode], color=color)
        ax.axhline(lookup[goal, "last_close", 0]["mse"], ls="--", color="#777777",
                   label="Последнее закрытие" if goal=="price" else "Нулевой прогноз")
        ax.set(xscale="log", xticks=dimensions, xlabel="Размерность скрытого состояния",
               ylabel="MSE", title="Цена закрытия" if goal=="price" else "Логдоходность")
        ax.set_xticklabels(dimensions)
        if goal == "price":
            ax.set_yscale("log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Исходное разбиение MVP · 1006 тестовых дней")
    fig.savefig(Path(directory)/"mse_by_dimension.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def save_evaluation(directory, predictions, choices, max_iter=15):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    baseline, settings = baseline_predictions(directory)
    predictions = list(predictions) + baseline
    metrics, pairs = summarize(predictions, choices)
    csv_write(directory/"predictions.csv", predictions)
    csv_write(directory/"metrics.csv", metrics)
    csv_write(directory/"validation_choices.csv", choices)
    csv_write(directory/"baseline_choices.csv", settings)
    csv_write(directory/"bootstrap.csv", pairs)
    write_report(directory, metrics, choices, pairs, max_iter)
    return metrics, pairs
