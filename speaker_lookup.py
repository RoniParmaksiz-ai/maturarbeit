"""Resolve transcript IDs to speaker PersonNumbers via the OData API.

The cleaned transcript file drops speaker columns (including PersonNumber),
so speaker-grouped splitting needs this lookup by transcript ID.
"""

from pathlib import Path

import polars as pl
from swissparlpy import SwissParlClient
from tqdm import tqdm


def fetch_person_numbers(ids: list[int], batch: int = 50) -> dict[int, int]:
    """Map transcript ID -> PersonNumber via batched OData 'or' filters."""
    client = SwissParlClient(backend="odata")
    result: dict[int, int] = {}
    for start in tqdm(range(0, len(ids), batch), desc="Fetching speakers", unit="batch"):
        chunk = ids[start : start + batch]
        filt = " or ".join(f"ID eq {int(i)}" for i in chunk)
        for row in client.get_data("Transcript", filter=filt):
            pid = row.get("PersonNumber")
            if pid is not None and row["ID"] not in result:
                result[row["ID"]] = int(pid)
    return result


def load_or_fetch_speakers(ids: list[int], cache_path: Path) -> dict[int, int]:
    """Return ID -> PersonNumber for ids, fetching and caching any missing."""
    cached: dict[int, int] = {}
    if cache_path.is_file():
        frame = pl.read_parquet(cache_path)
        cached = {
            int(i): int(p)
            for i, p in zip(frame.get_column("ID").to_list(), frame.get_column("PersonNumber").to_list())
        }
    missing = [i for i in ids if int(i) not in cached]
    if missing:
        print(f"Fetching speakers for {len(missing):,} transcript IDs (cache: {cache_path})")
        cached.update(fetch_person_numbers(missing))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {
                "ID": pl.Series(cached.keys(), dtype=pl.Int64),
                "PersonNumber": pl.Series(cached.values(), dtype=pl.Int64),
            }
        ).sort("ID").write_parquet(cache_path)
    return cached
