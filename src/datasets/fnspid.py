from contextlib import ExitStack
import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)
REPO = "beachside1234/FNSPID"
REVISION = "749c61187fb353c62c91a36f775a909de8c1ecb2"
FILES = ("All_external.parquet", "nasdaq_exteral_data.parquet")
RAW_DIR = Path("data/raw")


def publication_times(values):
    """Use explicit offsets; defer ambiguous/date-only news to the next local midnight."""
    raw = values.astype("string").str.strip()
    day = pd.to_datetime(raw.str[:10], format="%Y-%m-%d", errors="coerce")
    fallback = (day + pd.Timedelta(days=1)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    precise = (
        raw.str.contains(r"\d{2}:\d{2}", na=False)
        & raw.str.contains(r"(?:UTC|GMT|Z|[+-]\d{2}:?\d{2})$", case=False, na=False)
        & ~raw.str.contains(r"[T ]00:00(?::00(?:\.0+)?)?(?:\s|Z|[+-]|$)", na=False)
    )
    parsed = pd.to_datetime(raw.where(precise), format="mixed", errors="coerce", utc=True)
    return parsed.fillna(fallback)


def raw_paths(dataset=None):
    """Reuse local Parquet files or download the pinned FNSPID release once."""
    dataset = dataset or {}
    raw_dir = Path(dataset.get("raw_dir", RAW_DIR)).expanduser()
    for name in FILES:
        flat = raw_dir / name
        nested = raw_dir / "Stock_news" / name
        if flat.is_file():
            path = flat
        elif nested.is_file():
            path = nested
        elif dataset.get("download", False):
            from huggingface_hub import hf_hub_download

            LOGGER.info("Downloading FNSPID %s into %s", name, raw_dir)
            path = Path(hf_hub_download(
                repo_id=REPO, repo_type="dataset", revision=REVISION,
                filename=f"Stock_news/{name}", local_dir=str(raw_dir),
            ))
        else:
            raise FileNotFoundError(
                f"{flat} not found; set dataset.raw_dir or dataset.download: true"
            )
        LOGGER.info("Using existing FNSPID: %s", path.resolve())
        yield path


def prepare_years(first_year, last_year, dataset=None):
    """Scan only dates and titles; keep a reusable, partitioned disk cache."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("date", pa.timestamp("ns", tz="UTC")), ("headline", pa.string())])
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    directory = RAW_DIR / f"fnspid_{REVISION[:12]}_v1_{first_year}_{last_year}"
    if directory.is_dir():
        return directory
    start = pd.Timestamp(f"{first_year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{last_year + 1}-01-01", tz="UTC")
    with TemporaryDirectory(dir=RAW_DIR) as temporary:
        stage = Path(temporary) / "prepared"
        stage.mkdir()
        with ExitStack() as stack:
            writers = {}
            for path in raw_paths(dataset):
                parquet = pq.ParquetFile(path)
                LOGGER.info("Reading %s (%d rows)", path, parquet.metadata.num_rows)
                scanned = 0
                for batch in parquet.iter_batches(batch_size=100_000, columns=["Date", "Article_title"]):
                    scanned += len(batch)
                    if scanned % 1_000_000 == 0:
                        LOGGER.info("Scanned %d rows", scanned)
                    frame = batch.to_pandas()
                    frame["date"] = publication_times(frame["Date"])
                    frame["headline"] = frame["Article_title"].astype("string").str.strip()
                    keep = (
                        frame["date"].ge(start)
                        & frame["date"].lt(end)
                        & frame["headline"].notna()
                        & frame["headline"].ne("")
                    )
                    frame = frame.loc[keep, ["date", "headline"]]
                    for year, part in frame.groupby(frame["date"].dt.year):
                        if year not in writers:
                            writers[year] = stack.enter_context(
                                pq.ParquetWriter(stage / f"{year}.parquet", schema, compression="zstd")
                            )
                        writers[year].write_table(
                            pa.Table.from_pandas(part, schema=schema, preserve_index=False)
                        )
        stage.rename(directory)
    return directory


def iter_news(start_utc, end_utc, text, dataset=None):
    """Yield sorted yearly frames in the same format as the NYT loader."""
    if text != "headline":
        raise ValueError("FNSPID supports dataset.text: headline")
    directory = prepare_years(start_utc.year, end_utc.year, dataset)
    for year in range(start_utc.year, end_utc.year + 1):
        path = directory / f"{year}.parquet"
        if path.is_file():
            news = pd.read_parquet(path, filters=[("date", ">=", start_utc), ("date", "<=", end_utc)])
            news = news.drop_duplicates(["date", "headline"])
            if not news.empty:
                yield news.sort_values(["date", "headline"], kind="stable").reset_index(drop=True)


def iter_sampling_frames(start_utc, end_utc, dataset=None):
    import pyarrow.parquet as pq

    first, last = start_utc.year, end_utc.year
    prefix = f"fnspid_{REVISION[:12]}_v1_"
    # Previous runs publish this directory only after completing preparation.
    for directory in sorted(RAW_DIR.glob(prefix + "*")):
        if not directory.is_dir():
            continue
        try:
            a, b = map(int, directory.name[len(prefix):].split("_"))
        except ValueError:
            continue
        if a <= first and last <= b:
            LOGGER.info("Reusing prepared FNSPID: %s", directory)
            for year in range(first, last + 1):
                path = directory / f"{year}.parquet"
                if path.is_file():
                    parquet = pq.ParquetFile(path)
                    for batch in parquet.iter_batches(batch_size=100_000, columns=["date", "headline"]):
                        yield batch.to_pandas()
            return

    for path in raw_paths(dataset):
        parquet = pq.ParquetFile(path)
        LOGGER.info("Sampling existing %s (%d rows)", path.name, parquet.metadata.num_rows)
        scanned = 0
        for batch in parquet.iter_batches(batch_size=100_000, columns=["Date", "Article_title"]):
            scanned += len(batch)
            if scanned % 1_000_000 == 0:
                LOGGER.info("%s: read %d/%d rows", path.name, scanned, parquet.metadata.num_rows)
            raw = batch.to_pandas()
            dates = raw["Date"].astype("string").str.strip()
            # Include neighboring years because of UTC conversion and date-only deferral.
            years = dates.str[:4]
            keep = years.ge(str(first - 1)) & years.le(str(last + 1))
            raw = raw.loc[keep.fillna(False)]
            if raw.empty:
                continue
            yield pd.DataFrame({
                "date": publication_times(raw["Date"]),
                "headline": raw["Article_title"].astype("string").str.strip(),
            })


def keep_top(frame, limit):
    return (
        frame.drop_duplicates(["session", "date", "headline"])
        .sort_values(["session", "priority", "date", "headline"], kind="stable")
        .groupby("session", sort=False).head(limit)
        .reset_index(drop=True)
    )


def sample_frames(frames, assign, start_utc, end_utc, limit, seed):
    """Exact deterministic global top-k per session, independent of batch boundaries."""
    if limit <= 0:
        raise ValueError("News cap must be positive")
    candidates = []
    candidate_count = 0
    for frame in frames:
        keep = (
            frame["date"].ge(start_utc)
            & frame["date"].le(end_utc)
            & frame["headline"].notna()
            & frame["headline"].ne("")
        )
        part = frame.loc[keep, ["date", "headline"]].copy()
        if part.empty:
            continue
        part["date"] = part["date"].astype("datetime64[ns, UTC]")
        part["headline"] = part["headline"].astype("string")
        part["session"] = assign(part["date"])
        part["priority"] = pd.util.hash_pandas_object(
            part[["date", "headline"]], index=False, hash_key=f"{seed:016x}"
        ).to_numpy(dtype=np.uint64)
        part = keep_top(part, limit)
        candidates.append(part)
        candidate_count += len(part)
        if candidate_count >= 200_000:
            candidates = [keep_top(pd.concat(candidates, ignore_index=True), limit)]
            candidate_count = len(candidates[0])
    if not candidates:
        raise ValueError("No FNSPID headlines in requested date range")
    selected = keep_top(pd.concat(candidates, ignore_index=True), limit)
    assert selected.groupby("session").size().max() <= limit
    return selected.sort_values(["date", "headline"], kind="stable").reset_index(drop=True)


def load_sample(sessions, assign, start_utc, end_utc, limit, seed, dataset=None):
    sources = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in raw_paths(dataset)]
    meta = {
        "version": 1, "sources": sources, "start": str(start_utc), "end": str(end_utc),
        "closes": sessions["close_utc"].astype(str).tolist(),
        "limit": limit, "seed": seed,
    }
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path("data/raw")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"fnspid_sample_{key}.parquet"
    if path.is_file():
        selected = pd.read_parquet(path)
        actual = np.asarray(assign(selected["date"]))
        if (
            np.array_equal(actual, selected["session"].to_numpy())
            and selected.groupby("session").size().max() <= limit
        ):
            LOGGER.info("Reusing sampled headlines: %d (%s)", len(selected), path)
            return selected
        raise ValueError(f"Invalid saved sample: {path}")
    selected = sample_frames(
        iter_sampling_frames(start_utc, end_utc, dataset), assign, start_utc, end_utc, limit, seed
    )
    with NamedTemporaryFile(dir=directory, suffix=".parquet", delete=False) as file:
        temporary = Path(file.name)
    try:
        selected.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    LOGGER.info("Selected %d headlines, up to %d per session; saved %s", len(selected), limit, path)
    return selected
