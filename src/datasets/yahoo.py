from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import pandas as pd


RAW_DIR = Path("data/raw")
SP500 = RAW_DIR / "sp500_1999_2023.parquet"
OHLC = ["Open", "High", "Low", "Close"]


def load_prices(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if (
        ticker == "^GSPC"
        and SP500.is_file()
        and pd.Timestamp("1999-01-01") <= start <= end <= pd.Timestamp("2023-12-31")
    ):
        path = SP500
    else:
        path = RAW_DIR / f"yahoo_{quote(ticker, safe='')}_{start.date()}_{end.date()}.parquet"

    if path.is_file():
        prices = pd.read_parquet(path, columns=OHLC)
    else:
        import yfinance as yf

        prices = yf.download(
            ticker,
            start=str(start.date()),
            end=str((end + pd.Timedelta(days=1)).date()),
            interval="1d",
            auto_adjust=False,
            multi_level_index=False,
            progress=False,
        )
        if prices is None or prices.empty:
            raise RuntimeError(f"Yahoo Finance returned no prices for {ticker}")
        prices = prices[OHLC].dropna()
        if prices.empty:
            raise RuntimeError(f"Yahoo Finance returned no valid OHLC rows for {ticker}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            prices.to_parquet(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices.index.name = "Date"
    return prices.sort_index().loc[start:end]
