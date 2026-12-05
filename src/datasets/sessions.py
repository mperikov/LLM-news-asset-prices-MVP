import exchange_calendars as xcals
import numpy as np
import pandas as pd


def build_sessions(prices, start, end, calendar_name, split):
    calendar = xcals.get_calendar(
        calendar_name,
        start=start - pd.Timedelta(days=14),
        end=end + pd.Timedelta(days=14),
    )
    closes = calendar.schedule.loc[start:end, "close"]
    if closes.empty:
        raise ValueError("The dataset range contains no trading sessions")
    if not prices.index.equals(closes.index):
        missing = closes.index.difference(prices.index)
        unexpected = prices.index.difference(closes.index)
        raise ValueError(
            "Yahoo price dates do not match the exchange calendar. "
            f"Missing: {missing.strftime('%Y-%m-%d').tolist()}; "
            f"unexpected: {unexpected.strftime('%Y-%m-%d').tolist()}; "
            f"duplicates: {int(prices.index.duplicated().sum())}"
        )
    close = prices["Close"].astype("float64")
    if (close <= 0).any() or not np.isfinite(close).all():
        raise ValueError("Close prices must be finite and positive")

    sessions = pd.DataFrame(
        {
            "session_date": closes.index,
            "close_utc": closes.array,
            "close": close.to_numpy(),
        }
    )
    sessions["target_date"] = sessions["session_date"].shift(-1)
    sessions["target_log_return"] = np.log(sessions["close"].shift(-1) / sessions["close"])

    # Assign by the date when the label becomes observable.
    target_date = sessions["target_date"]
    sessions["split"] = np.select(
        [
            target_date <= pd.Timestamp(split["train_end"]),
            target_date <= pd.Timestamp(split["validation_end"]),
            target_date <= pd.Timestamp(split["test_end"]),
        ],
        ["train", "validation", "test"],
        default="unlabeled",
    )
    return sessions


def assign_articles(sessions, timestamps):
    """Assign to the first close at or after publication."""
    closes = pd.DatetimeIndex(sessions["close_utc"])
    return closes.searchsorted(pd.DatetimeIndex(timestamps), side="left")
