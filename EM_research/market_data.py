"""NYT/S&P 500 data, model initialization and linear forecast readout."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from model import Parameters, sym
from em import lag_start, target_covariance
from utils import DATA, csv_read

MVP_FOLD = ("mvp", 2017, 2020, 2024)
EARLIER_FOLDS = (
    ("2018-2019", 2016, 2018, 2020),
    ("2020-2021", 2018, 2020, 2022),
    ("2022-2023", 2020, 2022, 2024),
)
RIDGE_GRID = (0., .001, .01, .1, 1., 10., 100.)
EWMA_GRID = (.02, .05, .1, .2, .35, .5, .75, 1.)


@dataclass
class MarketSplit:
    observations: np.ndarray
    targets: dict
    dates: np.ndarray
    n: int
    v: int
    end: int
    offset: int
    location: float
    scale: float
    news_scale: float


def prepare(mode, fold=MVP_FOLD):
    """Prepare observations through each close and next-close target dates.

    The raw first return is undefined, so market-return observation models
    begin at the second session. n and v index the original session dates.
    """
    rows = csv_read(DATA / "sessions.csv")
    dates = np.array([r["session_date"] for r in rows])
    prices = np.array([float(r["close"]) for r in rows])
    raw_news = np.load(DATA / "embeddings.npy", mmap_mode="r")
    assert raw_news.shape == (len(rows), 384)
    assert np.all(dates[1:] > dates[:-1]) and np.all(prices > 0)
    np.testing.assert_array_equal(dates[1:], [r["target_date"] for r in rows[:-1]])
    returns = np.r_[np.nan, np.log(prices[1:] / prices[:-1])]
    np.testing.assert_allclose(returns[1:], [float(r["target_log_return"]) for r in rows[:-1]],
                               rtol=1e-10, atol=1e-12)
    n, v, end = (int(np.sum(dates < str(year))) for year in fold[1:])
    news = np.asarray(raw_news[:end], dtype=np.float64)
    mean = news[:n].mean(axis=0)
    news_scale = float(np.sqrt(np.mean((news[:n] - mean) ** 2)))
    news = (news - mean) / news_scale
    targets = {"price": prices[:end], "return": returns[:end]}
    offset = int(mode in ("returns", "joint_return"))
    goal = "return" if offset else "price"
    values = targets[goal][offset:]
    location, scale = float(values[:n-offset].mean()), float(values[:n-offset].std())
    scalar = ((values - location) / scale)[:, None]
    if mode == "news":
        observations = news
    elif mode in ("prices", "returns"):
        observations = scalar
    elif mode in ("joint_price", "joint_return"):
        observations = np.column_stack((news[offset:], scalar))
    else:
        raise ValueError(mode)
    return MarketSplit(observations, targets, dates[:end], n, v, end, offset,
                       location, scale, news_scale)


def scalar_start(y, d, returns=False):
    x = y[:, 0]
    ar = (x[1:] @ x[:-1]) / (x[:-1] @ x[:-1])
    ar = np.clip(ar, -.95, .95) if returns else np.clip(ar, .8, .9999)
    rates = np.r_[ar, np.linspace(.08, .92, d-1)]
    B = np.ones((1, d))
    B[:, 1:] = .05 / np.sqrt(max(1, d-1))
    power = float(np.mean(x*x)) if returns else float(np.mean(np.diff(x)**2))
    power = max(power, 1e-8)
    ratio = .2 if returns else .1
    return Parameters(np.diag(rates), B, np.eye(d) * power * .8,
                      np.array([[ratio*power]]))


def market_initial(y, d, mode):
    if mode in ("prices", "returns"):
        return scalar_start(y, d, returns=(mode=="returns"))
    if mode == "news":
        return lag_start(y, d)
    scalar = scalar_start(y[:, -1:], 1, returns=(mode=="joint_return"))
    if d == 1:
        m = y.shape[1] - 1
        B = np.r_[np.zeros(m), 1.][:, None]
        R = block_diag(sym(y[:, :-1].T @ y[:, :-1] / len(y)) + 1e-6*np.eye(m), scalar.R)
        return Parameters(scalar.A, B, scalar.Q, R)
    news = lag_start(y[:, :-1], d-1)
    return Parameters(block_diag(news.A, scalar.A), block_diag(news.B, scalar.B),
                      block_diag(news.Q, scalar.Q), block_diag(news.R, scalar.R))


def market_covariance_target(train, mode):
    D = target_covariance(train)
    if mode in ("prices", "joint_price"):
        D[-1, -1] = max(.1*np.mean(np.diff(train[:, -1])**2), 1e-8)
    return D


def _ridge_fit(x, y, penalty):
    gram = sym(x.T @ x)
    scale = float(np.trace(gram) / len(gram))
    matrix = gram + max(scale, 1e-30) * penalty * np.eye(len(gram))
    return cho_solve(cho_factor(matrix, lower=True, check_finite=False),
                     x.T @ y, check_finite=False)


def regress(train_states, targets, val_states, val_targets):
    """Select linear ridge regression on validation forecast MSE."""
    mean, std = train_states.mean(axis=0), train_states.std(axis=0)
    scale = np.where(std > 1e-12, std, 1.)
    train = (train_states - mean) / scale
    val = (val_states - mean) / scale
    intercept = float(targets.mean())
    centered = targets-intercept
    best = None
    for penalty in RIDGE_GRID:
        coef = (np.linalg.lstsq(train, centered, rcond=None)[0] if penalty == 0
                else _ridge_fit(train, centered, penalty))
        error = float(np.mean((intercept + val @ coef - val_targets)**2))
        if best is None or error < best[0]:
            best = error, penalty, coef
    error, penalty, coef = best
    return error, penalty, dict(reg_mean=mean, reg_scale=scale, reg_beta=coef,
                                reg_intercept=np.array(intercept))


def predict_readout(states, arrays):
    z = (states-arrays["reg_mean"])/arrays["reg_scale"]
    return float(arrays["reg_intercept"]) + z @ arrays["reg_beta"]


def moving_average(values, window=5):
    sums = np.cumsum(values, axis=0)
    sums[window:] -= sums[:-window]
    counts = np.minimum(np.arange(1, len(values)+1), window)
    shape = (len(values),) + (1,) * (values.ndim-1)
    return sums / counts.reshape(shape)


def weighted_average(values, alpha):
    result = np.empty_like(values)
    current = values[0].copy()
    for t, value in enumerate(values):
        current = (1-alpha)*current + alpha*value
        result[t] = current
    return result


def news_average_baseline(split, goal, exponential=False):
    """Average embedding features, fit the same linear regression as news EM."""
    news, targets = split.observations, split.targets[goal]
    n, v = split.n, split.v
    candidates = ([(a, weighted_average(news, a)) for a in EWMA_GRID] if exponential
                  else [(None, moving_average(news))])
    alternatives = []
    for alpha, features in candidates:
        error, penalty, arrays = regress(features[:n-1], targets[1:n],
                                         features[n-1:v-1], targets[n:v])
        alternatives.append((error, alpha, penalty, arrays, features))
    error, alpha, penalty, arrays, features = min(alternatives, key=lambda item: item[0])
    forecast = predict_readout(features[v-1:-1], arrays)
    return forecast, dict(val_mse=error, alpha=alpha, ridge=penalty), arrays
