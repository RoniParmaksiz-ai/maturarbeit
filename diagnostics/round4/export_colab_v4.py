"""Export main-spec Colab data and a config-only copy of the round-3 notebook.

The middle-party notebook file retains round-3's speaker exclusion from binary
train+validation; otherwise the notebook's single fitted model would score
speakers it has trained on. The separate switcher export includes overlap and
is NOT out-of-speaker for a single fine-tuned model: cross-fitting is required
before using its scores in an analysis.
"""
import json
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def main():
    spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
    if spec not in ("v3a", "n3"): raise ValueError(spec)
    original = pl.read_parquet(OUT.parent / "round3/colab_data.parquet")
    if spec == "v3a":
        texts = pl.read_parquet(OUT.parent / "round3/scrubbed_v3_texts.parquet").select("ID", pl.col("text_v3a").alias("newtext"))
    else:
        texts = pl.read_parquet(OUT / "normalized_texts.parquet").select("ID", pl.col("text_n3").alias("newtext"))
    binary = original.join(texts, on="ID", how="left", validate="1:1")
    assert binary["newtext"].null_count() == 0
    binary = binary.with_columns(pl.col("newtext").alias("text"), pl.col("newtext").str.len_chars().alias("n_chars")).drop("newtext")
    binary.write_parquet(OUT / "colab_data_v4.parquet")
    # Retain the exact speaker-safe round-3 middle ID set for the unchanged notebook.
    middle = pl.read_parquet(OUT.parent / "round3/middle_party_data.parquet")
    col = "text_v3a" if spec == "v3a" else "n3"
    mt = pl.read_parquet(OUT / "middle_texts_v4.parquet").select("ID",pl.col(col).alias("newtext"))
    middle = middle.join(mt,on="ID",how="left",validate="1:1")
    assert middle["newtext"].null_count()==0
    training_speakers = set(binary.filter(pl.col("split").is_in(["train","val"]))["speaker"].to_list())
    assert not training_speakers.intersection(middle["speaker"].to_list())
    middle = middle.with_columns(pl.col("newtext").alias("text"),pl.col("newtext").str.len_chars().alias("n_chars")).drop("newtext")
    middle.write_parquet(OUT / "middle_party_data_v4.parquet")
    switch = pl.read_parquet(OUT / "switcher_texts_v4.parquet")
    switch = switch.with_columns(
        pl.col("PersonNumber").alias("speaker"), pl.col("MemberPartyAbbreviation").fill_null("unknown").alias("label"),
        pl.lit("switchers").alias("split"),
        pl.when(pl.col("Function").fill_null("").str.ends_with("-F")).then(pl.lit("F"))
          .when(pl.col("Function").fill_null("").str.ends_with("-M")).then(pl.lit("M"))
          .otherwise(pl.lit("unknown")).alias("gender"),
        pl.col("Function").fill_null(""), pl.col("text").str.len_chars().alias("n_chars"))
    switch = switch.select(original.columns).sort("ID")
    switch.write_parquet(OUT / "switchers_data_v4.parquet")
    # Do not change notebook logic; only file/path values in CONFIG.
    nb = json.loads((OUT.parent / "round3/colab/finetune.ipynb").read_text())
    edited = 0
    for cell in nb["cells"]:
        s = "".join(cell.get("source", []))
        if s.startswith("# --- CONFIG"):
            s = s.replace('/content/drive/MyDrive/maturarbeit"', '/content/drive/MyDrive/maturarbeit_round4"')
            s = s.replace('/colab_data.parquet', '/colab_data_v4.parquet')
            s = s.replace('/middle_party_data.parquet', '/middle_party_data_v4.parquet')
            cell["source"] = s.splitlines(keepends=True)
            edited += 1
    assert edited == 1
    dest = OUT / "colab/finetune_v4.ipynb"; dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1) + "\n")
    meta = {"spec":spec,"binary_rows":binary.height,"middle_rows":middle.height,"switcher_rows":switch.height,
            "excluded_middle_rows":mt.height-middle.height,
            "middle_speaker_overlap_trainval":0,
            "switcher_speakers_overlapping_trainval":len(training_speakers.intersection(switch["speaker"].to_list())),
            "switcher_warning":"Switcher export overlaps model training speakers; single-model fine-tuned scores are NOT out-of-sample. Use speaker cross-fitting.",
            "notebook_warning":"Notebook logic and narrative are unchanged from round 3; use the round 4 benchmark and separate run directory."}
    (OUT / "colab_export_summary.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))


if __name__ == "__main__": main()
