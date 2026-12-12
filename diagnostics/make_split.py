"""Diagnostics step 1: integrity, composition, exact split replication.

Replicates test_model.load_sample row order/filters (seed 42, all data),
calls test_model.split_data(np.arange(n), targets, speakers, 42) for the
exact train/val/test row indices, asserts embedding equality, joins raw
text (binary_sample_30k) + Function/Type (cleaned file) by ID, scrubs text
with embed_v2's scrubber, computes speech-type flags, and writes
diagnostics/prepared_30k.parquet + diagnostics/split.json + step-1 tables.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl

import test_model
from embed_v2 import build_scrub_regex, scrub_party_mentions

EMB = Path("parlament_data/transcript_embeddings_binary30k_scrubbed.parquet")
SAMPLE = Path("parlament_data/binary_sample_30k.parquet")
CLEANED = Path("parlament_data/all_transcripts_de_cleaned.parquet")
OUT = Path("diagnostics")
SEED = 42

PROCEDURAL_RE = re.compile(r"(Das Wort hat|Wir kommen zur Abstimmung|Wir stimmen ab)", re.IGNORECASE)
COMMISSION_RE = re.compile(
    r"(für die Kommission|im Namen der Kommission|Berichterstatter(in)?|Sprecher(in)? der Kommission)",
    re.IGNORECASE,
)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    schema = {}
    for name, path in (("embeddings", EMB), ("binary_sample", SAMPLE), ("cleaned", CLEANED)):
        names = pl.scan_parquet(path).collect_schema().names()
        schema[name] = {"path": str(path), "columns": names}
    (OUT / "schema.json").write_text(json.dumps(schema, indent=2))
    print("Schemas:", {k: v["columns"] for k, v in schema.items()})

    features, targets, class_names, speakers = test_model.load_sample(EMB, None, SEED)
    print(f"load_sample: features={features.shape}, classes={class_names}, speakers={len(np.unique(speakers))}")

    scan = pl.scan_parquet(EMB)
    ours = (
        scan.filter(pl.col("embedding").is_not_null() & pl.col("MemberPartyAbbreviation").is_not_null())
        .select(
            "ID",
            pl.col("MemberPartyAbbreviation").cast(pl.String).str.strip_chars().alias("party"),
            "PersonNumber",
            "embedding",
        )
        .filter(pl.col("party").is_in(list(test_model.PARTY_TO_CLASS)))
        .collect()
    )
    our_targets = np.array([test_model.CLASS_TO_INDEX[test_model.PARTY_TO_CLASS[p]] for p in ours.get_column("party").to_list()])
    our_features = np.asarray(ours.get_column("embedding").to_list(), dtype=np.float32)
    assert np.array_equal(our_targets, targets), "target mismatch vs load_sample"
    assert np.array_equal(our_features, features), "embedding mismatch vs load_sample"
    assert np.array_equal(ours.get_column("PersonNumber").cast(pl.Int64).to_numpy(), speakers), "speaker mismatch"
    print("Row order / targets / embeddings / speakers identical to load_sample.")
    _tr, _, _va, _, _te, _ = test_model.split_data(np.arange(len(targets)), targets, speakers, SEED)
    train_idx, val_idx, test_idx = _tr, _va, _te
    f_train, _, f_val, _, f_test, _ = test_model.split_data(features, targets, speakers, SEED)
    assert np.array_equal(f_train, features[train_idx])
    assert np.array_equal(f_val, features[val_idx])
    assert np.array_equal(f_test, features[test_idx])
    print(f"split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    frame = ours.with_row_index("_row")
    sample = pl.read_parquet(SAMPLE, columns=["ID", "Text"])
    frame = frame.join(sample, on="ID", how="left").sort("_row")
    if "label" not in frame.columns:
        frame = frame.with_columns(pl.col("party").map_elements(test_model.PARTY_TO_CLASS.get, return_dtype=pl.String).alias("label"))
    role = pl.read_parquet(CLEANED, columns=["ID", "Function", "Type"])
    frame = frame.join(role, on="ID", how="left").sort("_row").drop("_row")
    assert frame.get_column("Text").is_not_null().all(), "missing text after join"

    scrubbed, n_changed = scrub_party_mentions(frame.get_column("Text").to_list(), build_scrub_regex(sample))
    frame = frame.with_columns(
        pl.Series("TextScrubbed", scrubbed),
        pl.col("Text").str.len_chars().alias("CharLen"),
    )
    print(f"scrubbed texts changed: {n_changed:,}")

    texts = frame.get_column("Text").to_list()
    funcs = frame.get_column("Function").fill_null("").to_list()
    flags = pl.DataFrame({
        "flag_procedural": [bool(PROCEDURAL_RE.search(t)) for t in texts],
        "flag_commission": [bool(COMMISSION_RE.search(t)) for t in texts],
        "flag_short200": [len(t) < 200 for t in texts],
        "flag_federal_council": [("BR" in f) for f in funcs],
    }).with_columns(pl.all().cast(pl.Boolean))
    frame = frame.with_columns(flags)
    frame = frame.with_columns(
        (pl.col("flag_procedural") | pl.col("flag_commission") | pl.col("flag_short200") | pl.col("flag_federal_council")).alias("flag_any")
    )
    split_arr = np.empty(len(targets), dtype=object); split_arr[:] = "train"
    split_arr[val_idx] = "val"; split_arr[test_idx] = "test"
    frame = frame.with_columns(pl.Series("split", split_arr))
    frame.write_parquet(OUT / "prepared_30k.parquet")
    split_json = {
        "seed": SEED,
        "input": str(EMB),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "speakers": {
            "train": sorted(set(speakers[train_idx].tolist())),
            "val": sorted(set(speakers[val_idx].tolist())),
            "test": sorted(set(speakers[test_idx].tolist())),
        },
    }
    (OUT / "split.json").write_text(json.dumps(split_json))
    print("wrote diagnostics/split.json and prepared_30k.parquet")

    integrity = {
        "rows": frame.height,
        "unique_ids": frame.get_column("ID").n_unique(),
        "null_text": int(frame.get_column("Text").is_null().sum()),
        "null_label": int(frame.get_column("label").is_null().sum()),
        "null_speaker": int(frame.get_column("PersonNumber").is_null().sum()),
        "null_embedding": int(frame.get_column("embedding").is_null().sum()),
        "scrubbed_texts_changed": int(n_changed),
    }
    (OUT / "integrity.json").write_text(json.dumps(integrity, indent=2))
    print("integrity:", integrity)

    crosstab = frame.group_by(["party", "label"]).len().sort(["label", "party"])
    crosstab.write_csv(OUT / "party_label_crosstab.csv")
    print(crosstab)

    top = (
        frame.group_by("PersonNumber")
        .agg(
            pl.col("party").mode().first().alias("party"),
            pl.col("label").mode().first().alias("label"),
            pl.len().alias("n"),
            pl.col("CharLen").median().alias("median_chars"),
            pl.col("CharLen").quantile(0.10).alias("p10_chars"),
        )
        .sort("n", descending=True).head(20)
    )
    top.write_csv(OUT / "top_speakers.csv")
    print(top)

    flag_rows = []
    for col in ("flag_procedural", "flag_commission", "flag_short200", "flag_federal_council", "flag_any"):
        for lab in ("left", "right", "ALL"):
            sub = frame if lab == "ALL" else frame.filter(pl.col("label") == lab)
            n_flag = int(sub.get_column(col).sum())
            flag_rows.append({"flag": col, "label": lab, "n": n_flag, "share": n_flag / sub.height})
    pl.DataFrame(flag_rows).write_csv(OUT / "flag_counts.csv")
    print(pl.DataFrame(flag_rows))

    quantiles = np.percentile(frame.get_column("CharLen").to_numpy(), [0, 10, 25, 50, 75, 90, 99, 100]).tolist()
    func_counts = frame.group_by("Function").len().sort("len", descending=True)
    type_counts = frame.group_by("Type").len().sort("Type")
    extra = {"charlen_quantiles": quantiles, "function_counts": func_counts.to_dicts(), "type_counts": type_counts.to_dicts()}
    (OUT / "data_diagnostics.json").write_text(json.dumps(extra, indent=2, default=str))
    print("charlen quantiles:", quantiles)
    print(func_counts.head(15))
    print(type_counts)


if __name__ == "__main__":
    main()
