"""Build a balanced, speaker-spread sample for the linear-probe check.

Samples PER_CLASS rows per left/middle/right class from the cleaned
transcripts. Speaker identities (PersonNumber) were stripped from the
cleaned file, so they are re-fetched for a candidate pool from the
parlament.ch OData API (swissparlpy) and used (a) to cap how many speeches
any one speaker contributes and (b) as CV groups in linear_probe.py.
"""

import argparse
from collections import Counter
from pathlib import Path

import polars as pl

from speaker_lookup import fetch_person_numbers
from test_model import PARTY_TO_CLASS_ALL as PARTY_TO_CLASS

DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/probe_sample.parquet")


def select_spread(candidates: pl.DataFrame, per_class: int, max_per_speaker: int) -> pl.DataFrame:
    chosen: list[dict] = []
    for label in ("left", "middle", "right"):
        pool = candidates.filter(pl.col("label") == label).to_dicts()  # already shuffled
        counts: Counter = Counter()
        picked = []
        for cap in (max_per_speaker, 5, 10**9):
            picked = []
            counts = Counter()
            for row in pool:
                if counts[row["PersonNumber"]] < cap:
                    picked.append(row)
                    counts[row["PersonNumber"]] += 1
                if len(picked) == per_class:
                    break
            if len(picked) == per_class:
                break
        if len(picked) < per_class:
            raise ValueError(f"Only {len(picked)} {label} candidates with speakers; need {per_class}")
        print(f"{label}: picked {len(picked)} from {len(counts)} speakers (max {max(counts.values())}/speaker)")
        chosen.extend(picked)
    return pl.DataFrame(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--pool-per-class", type=int, default=1500)
    parser.add_argument("--max-per-speaker", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cols = ["ID", "Text", "MeetingDate", "MemberPartyName", "MemberPartyAbbreviation"]
    df = pl.read_parquet(args.input, columns=cols).with_columns(
        pl.col("MemberPartyAbbreviation").str.strip_chars().map_elements(PARTY_TO_CLASS.get, return_dtype=pl.String).alias("label")
    ).drop_nulls(subset=["label"])
    print(f"Rows with mapped party label: {df.height:,}")
    print(df.group_by("label").len().sort("label"))

    shuffled = df.sample(fraction=1.0, shuffle=True, seed=args.seed)
    pool = pl.concat([shuffled.filter(pl.col("label") == lab).head(args.pool_per_class) for lab in ("left", "middle", "right")])
    speakers = fetch_person_numbers(pool.get_column("ID").to_list())
    print(f"Speakers resolved for {len(speakers):,} / {pool.height:,} pool rows")
    pool = pool.with_columns(pl.col("ID").replace_strict(speakers, default=None, return_dtype=pl.Int64).alias("PersonNumber")).drop_nulls(subset=["PersonNumber"])
    pool = pool.sort(pl.col("ID").hash().mod(100000))  # stable shuffle independent of frame order
    sample = select_spread(pool, args.per_class, args.max_per_speaker)
    sample = sample.with_columns(pl.col("PersonNumber").cast(pl.Int64))
    sample.write_parquet(args.output)
    counts = sample.group_by("PersonNumber").len()
    print(f"Saved {sample.height:,} rows to {args.output}")
    print(f"Unique speakers: {sample.get_column('PersonNumber').n_unique()}; speeches/speaker max={counts.get_column('len').max()}, median={counts.get_column('len').median()}")


if __name__ == "__main__":
    main()
