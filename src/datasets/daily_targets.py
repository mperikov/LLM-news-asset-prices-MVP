"""Download daily targets and align them with the news calendar."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


TARGETS = ("temperature_max_c", "wikipedia_views", "brent_price_usd_per_barrel")
OUTPUT = Path("data/daily_targets.csv")
WIKIPEDIA_START = pd.Timestamp("2015-07-01")
USER_AGENT = "LLM-news-asset-prices-MVP/1.0 (https://github.com/mperikov/LLM-news-asset-prices-MVP)"


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=45) as response:
        return response.read()


def download_targets(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start < WIKIPEDIA_START or end < start:
        raise ValueError("Choose a date range starting on or after 2015-07-01")

    parameters = urlencode({
        "dataset": "daily-summaries", "stations": "USW00094728",
        "startDate": start.date(), "endDate": end.date(),
        "dataTypes": "TMAX", "units": "metric", "format": "csv",
    })
    weather = pd.read_csv(BytesIO(fetch(
        f"https://www.ncei.noaa.gov/access/services/data/v1?{parameters}"
    )), parse_dates=["DATE"]).set_index("DATE")["TMAX"].rename(TARGETS[0])

    views = []
    for year in range(start.year, end.year + 1):
        first = max(start, pd.Timestamp(year, 1, 1)).strftime("%Y%m%d00")
        last = min(end, pd.Timestamp(year, 12, 31)).strftime("%Y%m%d00")
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
               f"en.wikipedia.org/all-access/user/daily/{first}/{last}")
        views.extend(json.loads(fetch(url))["items"])
    wikipedia = pd.DataFrame(views)
    wikipedia.index = pd.to_datetime(wikipedia["timestamp"], format="%Y%m%d%H")
    wikipedia = wikipedia["views"].astype("Int64").rename(TARGETS[1])

    brent = pd.read_csv(BytesIO(fetch(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU"
    )), parse_dates=["observation_date"]).set_index("observation_date")["DCOILBRENTEU"]
    brent = brent.rename(TARGETS[2])

    dates = pd.date_range(start, end, name="date")
    table = pd.concat([weather, wikipedia, brent], axis=1).reindex(dates)
    if table.notna().sum().eq(0).any() or np.isinf(table.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("The downloaded targets contain an empty or invalid series")
    return table


def build_daily_sessions(path, start, end, split):
    targets = pd.read_csv(path, parse_dates=["date"]).set_index("date")[list(TARGETS)]
    if not targets.index.is_unique or targets.index.hasnans:
        raise ValueError("Target dates must be unique and nonempty")
    dates = pd.date_range(start, end)
    # News days are UTC, so Wikipedia's next-day count starts at the forecast cut-off.
    close = (dates + pd.Timedelta(days=1, nanoseconds=-1)).tz_localize("UTC")
    sessions = pd.DataFrame({"session_date": dates, "close_utc": close})
    sessions["target_date"] = sessions["session_date"].shift(-1)
    for target in TARGETS:
        sessions[target] = targets[target].reindex(sessions["target_date"]).to_numpy()
    target_date = sessions["target_date"]
    sessions["split"] = np.select(
        [target_date <= pd.Timestamp(split[key])
         for key in ("train_end", "validation_end", "test_end")],
        ["train", "validation", "test"], default="unlabeled",
    )
    return sessions


def main():
    parser = argparse.ArgumentParser(description="Download daily NYT prediction targets.")
    parser.add_argument("--start", default="2015-07-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    table = download_targets(args.start, args.end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output)
    print(f"{args.output}: {len(table)} days, observations: {table.count().to_dict()}")


if __name__ == "__main__":
    main()
