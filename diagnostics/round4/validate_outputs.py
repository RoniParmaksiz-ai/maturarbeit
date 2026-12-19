"""Focused cross-file integrity checks for completed Round 4 artifacts."""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "round3"))
from common3 import clean_indices, load_all


def main():
    data = load_all(); idx = clean_indices(data)
    expected = {int(data["ids"][i]): k.replace("_idx", "") for k, ii in idx.items() for i in ii}
    binary = pl.read_parquet(OUT / "colab_data_v4.parquet")
    assert dict(zip(binary["ID"], binary["split"])) == expected
    assert binary["ID"].n_unique() == binary.height == 27739
    norm = pl.read_parquet(OUT / "normalized_texts.parquet")
    spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
    if spec == "n3":
        joined = binary.select("ID", "text").join(norm.select("ID", "text_n3"), on="ID", validate="1:1")
        assert (joined["text"] == joined["text_n3"]).all()
    training = set(binary.filter(pl.col("split").is_in(["train", "val"]))["speaker"])
    middle_export = pl.read_parquet(OUT / "middle_party_data_v4.parquet")
    assert not training.intersection(set(middle_export["speaker"]))
    assert middle_export.height == 51363
    frames = {}
    for s in ("v3a", "v3b", "n1", "n2", "n3"):
        q = pl.read_parquet(OUT / f"placement_scores_{s}.parquet")
        assert q.height == 80558 and q["ID"].n_unique() == q.height
        assert q.group_by("PersonNumber").agg(pl.col("fold").n_unique().alias("n"))["n"].max() == 1
        assert np.isfinite(q["logodds"].to_numpy()).all()
        frames[s] = q
        for m in ("word12", "wordchar"):
            res = json.loads((OUT / f"results_b4_{s}_{m}.json").read_text())[f"{s}__{m}"]
            grid = [float(x) for x in res["trace"]]
            assert min(grid) < res["C"] < max(grid), f"grid-edge optimum {s}/{m}"
    sw = pl.read_parquet(OUT / f"switcher_scores_{spec}.parquet")
    assert sw.height == 24530 and sw["ID"].n_unique() == sw.height
    assert sw.group_by("PersonNumber").agg(pl.col("fold").n_unique().alias("n"))["n"].max() == 1
    merged = sw.join(frames[spec].select("ID",pl.col("fold").alias("base_fold"),pl.col("logodds").alias("base_score")),on="ID",how="inner")
    assert (merged["fold"] == merged["base_fold"]).all()
    assert np.allclose(merged["logodds"], merged["base_score"], atol=1e-10)
    for start in range(1999,2024,4):
        period = f"{start}-{start+4}"
        q = pl.read_parquet(OUT / f"period_scores_{period}.parquet")
        assert q["period"].unique().to_list() == [period]
        assert q.group_by("PersonNumber").agg(pl.col("fold").n_unique().alias("n"))["n"].max() == 1
        assert np.isfinite(q["logodds"].to_numpy()).all()
    # Only the notebook CONFIG code cell is allowed to differ.
    old = json.loads((OUT.parent / "round3/colab/finetune.ipynb").read_text())
    new = json.loads((OUT / "colab/finetune_v4.ipynb").read_text())
    assert len(old["cells"]) == len(new["cells"])
    changes = [i for i,(a,b) in enumerate(zip(old["cells"],new["cells"])) if a != b]
    assert len(changes) == 1 and "# --- CONFIG" in "".join(old["cells"][changes[0]]["source"])
    print("PASS: original split, v4 text, speaker exclusions, 5 pooled folds, 7 period folds, switcher overlap, interior grids, config-only notebook")


if __name__ == "__main__": main()
