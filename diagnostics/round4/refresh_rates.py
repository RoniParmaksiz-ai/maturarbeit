"""Refresh per-speech normalization counts on previously scored specifications.

Use only when normalization affects counts but not that specification's text;
for v3A, v3B and N1, the N2 salutation rule does not alter the fitted texts.
"""
from pathlib import Path
import polars as pl

OUT = Path(__file__).resolve().parent


def main():
    a = pl.read_parquet(OUT / "normalized_texts.parquet").select("ID", "n1_repl", "n2_del")
    b = pl.read_parquet(OUT / "middle_texts_v4.parquet").select("ID", "n1_repl", "n2_del")
    counts = pl.concat([a, b], how="vertical_relaxed")
    assert counts["ID"].n_unique() == counts.height
    for spec in ("v3a", "v3b", "n1"):
        path = OUT / f"placement_scores_{spec}.parquet"
        frame = pl.read_parquet(path)
        fixed = frame.drop("n1_repl", "n2_del").join(counts, on="ID", how="left", validate="1:1")
        assert fixed.height == frame.height and fixed["n1_repl"].null_count() == 0
        assert fixed["ID"].to_list() == frame["ID"].to_list()
        fixed.write_parquet(path)
        print(spec, "refreshed counts", fixed.height)


if __name__ == "__main__": main()
