from pathlib import Path

import pandas as pd


REPO = "bguzzo2k/nyt_100y_news_headlines"
REVISION = "eb600a9e11a68adec10e62bf998709812db0dc9a"
RAW_DIR = Path("data/raw")
COMBINED = RAW_DIR / "nyt_1999_2023.parquet"


def load_news(start_utc: pd.Timestamp, end_utc: pd.Timestamp, text: str) -> pd.DataFrame:
    """Load articles in the inclusive UTC interval."""
    if text not in {"headline", "abstract"}:
        raise ValueError("dataset.text must be headline or abstract")
    columns = ["date", text]
    if COMBINED.is_file() and start_utc.year >= 1999 and end_utc < pd.Timestamp(
        "2024-01-01", tz="UTC"
    ):
        paths = [COMBINED]
    else:
        from huggingface_hub import hf_hub_download

        paths = [
            hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                revision=REVISION,
                filename=f"yearly_parquet/nyt_{year}.parquet",
            )
            for year in range(start_utc.year, end_utc.year + 1)
        ]
    filters = [("date", ">=", start_utc), ("date", "<=", end_utc)]
    news = pd.concat(
        (pd.read_parquet(path, columns=columns, filters=filters) for path in paths),
        ignore_index=True,
    )
    news[text] = news[text].astype("string").str.strip()
    keep = news[text].notna() & news[text].ne("")
    return news.loc[keep].sort_values("date", kind="stable").reset_index(drop=True)
