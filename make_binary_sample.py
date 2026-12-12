"""Build a balanced left/right sample (default 15k/class) for the large scrubbed re-embed.

Speakers are resolved via speaker_lookup (cached next to the output) so the
embedding output carries PersonNumber for speaker-grouped splitting.
"""

import argparse
from collections import Counter
from pathlib import Path

import polars as pl

from speaker_lookup import load_or_fetch_speakers
from test_model import PARTY_TO_CLASS

DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/binary_sample_30k.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=15_000)
    parser.add_argument("--pool-per-class", type=int, default=16_500)
    parser.add_argument("--max-per-speaker", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cols = ["ID", "Text", "MeetingDate", "MemberPartyName", "MemberPartyAbbreviation"]
    df = pl.read_parquet(args.input, columns=cols).with_columns(
        pl.col("MemberPartyAbbreviation").str.strip_chars()
        .map_elements(PARTY_TO_CLASS.get, return_dtype=pl.String).alias("label")
    ).drop_nulls(subset=["label"])
    print(f"Binary-labelled rows: {df.height:,}")
    print(df.group_by("label").len().sort("label"))

    shuffled = df.sample(fraction=1.0, shuffle=True, seed=args.seed)
    pool = pl.concat([
        shuffled.filter(pl.col("label") == lab).head(args.pool_per_class)
        for lab in ("left", "right")
    ])
    cache = args.output.with_name(args.output.stem + ".speakers.parquet")
    speakers = load_or_fetch_speakers(pool.get_column("ID").to_list(), cache)
    print(f"Speakers resolved for {len(speakers):,} / {pool.height:,} pool rows")
    pool = pool.with_columns(
        pl.col("ID").replace_strict(speakers, default=None, return_dtype=pl.Int64).alias("PersonNumber")
    ).drop_nulls(subset=["PersonNumber"])
    pool = pool.sample(fraction=1.0, shuffle=True, seed=args.seed + 1)

    chosen: list[dict] = []
    for lab in ("left", "right"):
        rows = pool.filter(pl.col("label") == lab).to_dicts()
        picked, counts = [], Counter()
        for cap in (args.max_per_speaker, 300, 10**9):
            picked, counts = [], Counter()
            for row in rows:
                if counts[row["PersonNumber"]] < cap:
                    picked.append(row); counts[row["PersonNumber"]] += 1
                if len(picked) == args.per_class:
                    break
            if len(picked) == args.per_class:
                break
        if len(picked) < args.per_class:
            raise ValueError(f"Only {len(picked)} {lab} rows available, need {args.per_class}")
        print(f"{lab}: picked {len(picked):,} from {len(counts):,} speakers (max {max(counts.values())}/speaker)")
        chosen.extend(picked)

    sample = pl.DataFrame(chosen).with_columns(pl.col("PersonNumber").cast(pl.Int64))
    sample.write_parquet(args.output)
    per = sample.group_by("PersonNumber").len()
    print(f"Saved {sample.height:,} rows to {args.output}")
    print(f"Unique speakers: {sample.get_column('PersonNumber').n_unique()}; speeches/speaker median={per.get_column('len').median()}, max={per.get_column('len').max()}")


if __name__ == "__main__":
    main()
