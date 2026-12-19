"""Round 3 shared loader: prepared rows in split.json order + v3 texts + covariates."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DROP_CODES = {"P-M", "P-F", "1VP-M", "1VP-F", "2VP-M", "2VP-F", "BR-M", "BR-F", "BPR-M", "VPBR-M"}


def period_of(year: int) -> str:
    starts = [2023, 2019, 2015, 2011, 2007, 2003, 1999]
    for s in starts:
        if year >= s:
            return f"{s}-{s + 4}"
    return "pre-1999"


def load_all():
    df = pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet")
    split = json.loads((ROOT / "diagnostics/split.json").read_text())
    scrub = pl.read_parquet(OUT / "scrubbed_v3_texts.parquet")
    assert scrub.get_column("ID").to_list() == df.get_column("ID").to_list()
    md = pl.read_parquet(ROOT / "parlament_data/binary_sample_30k.parquet", columns=["ID", "MeetingDate"])
    df = df.join(md, on="ID", how="left")
    year = df.get_column("MeetingDate").str.slice(0, 4).cast(pl.Int64).to_numpy()
    funcs = df.get_column("Function").fill_null("").to_list()
    gender = np.array(["F" if f.endswith("-F") else "M" if f.endswith("-M") else "unknown" for f in funcs])
    return {
        "df": df, "y": np.array([0 if v == "left" else 1 for v in df.get_column("label").to_list()]),
        "texts_raw": df.get_column("Text").to_list(),
        "text_a": scrub.get_column("text_v3a").to_list(),
        "text_b": scrub.get_column("text_v3b").to_list(),
        "speakers": df.get_column("PersonNumber").to_numpy(),
        "ids": df.get_column("ID").to_numpy(),
        "funcs": funcs, "gender": gender, "year": year,
        "period": np.array([period_of(int(y)) for y in year]),
        "charlen": df.get_column("CharLen").to_numpy(),
        "clean_mask": np.array([f not in DROP_CODES for f in funcs]),
        "split": {k: np.array(split[k]) for k in ("train_idx", "val_idx", "test_idx")},
        "meeting_date": df.get_column("MeetingDate").to_list(),
    }


def clean_indices(data):
    m = data["clean_mask"]
    return {k: v[m[v]] for k, v in data["split"].items()}
