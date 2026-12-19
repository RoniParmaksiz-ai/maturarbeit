"""Fit one period-specific speaker-cross-fitted model and score its centre.

Run once per period after all pooled placement scores and benchmark assembly.
The specification, TF-IDF configuration and C are fixed from the pooled
validation decision; each vectorizer and classifier is fit within its fold.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "round2"))
sys.path.insert(0, str(OUT.parent / "round3"))
from benchmark4 import spec_texts
from common import bootstrap_ci
from common3 import load_all
from crossfit_placement import fold_for_middle_only
from run_tuned import char_vec, word_vec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", required=True, help="e.g. 2007-2011")
    args = parser.parse_args()
    summary = json.loads((OUT / "benchmark4_summary.json").read_text())
    spec = summary["decision"]["main_spec"]
    results = {m: json.loads((OUT / f"results_b4_{spec}_{m}.json").read_text())[f"{spec}__{m}"]
               for m in ("word12", "wordchar")}
    model = max(results, key=lambda m: results[m]["val_macro_f1"])
    C = results[model]["C"]
    frame = pl.read_parquet(OUT / f"placement_scores_{spec}.parquet").filter(pl.col("period") == args.period)
    binary = frame.filter(pl.col("label") != "middle")
    centre = frame.filter(pl.col("label") == "middle")
    d = load_all(); texts = spec_texts(d, spec)
    text_lookup = dict(zip(d["ids"].tolist(), texts))
    mid = pl.read_parquet(OUT / "middle_texts_v4.parquet")
    col = {"v3a":"text_v3a", "v3b":"text_v3b", "n1":"n1", "n2":"n2", "n3":"n3"}[spec]
    middle_lookup = dict(zip(mid["ID"].to_list(), mid[col].to_list()))
    bt = [text_lookup[i] for i in binary["ID"]]
    mt = [middle_lookup[i] for i in centre["ID"]]
    y = np.array([0 if x == "left" else 1 for x in binary["label"]])
    speakers, mspeakers = binary["PersonNumber"].to_numpy(), centre["PersonNumber"].to_numpy()
    assert len(np.unique(speakers)) >= 5 and len(np.unique(y)) == 2
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    splits = list(cv.split(np.zeros(len(y)), y, speakers))
    fold = np.full(len(y), -1, dtype=np.int8); speaker_fold = {}
    for k, (tr, te) in enumerate(splits):
        if len(np.unique(y[tr])) != 2:
            raise ValueError(f"{args.period}, fold {k}: only one training class")
        assert not set(speakers[tr]).intersection(speakers[te])
        fold[te] = k
        speaker_fold.update({s: k for s in np.unique(speakers[te])})
    mf = np.array([speaker_fold.get(s, fold_for_middle_only(s)) for s in mspeakers], dtype=np.int8)
    pred, mpred = np.full(len(y), np.nan), np.full(len(mt), np.nan)
    for k, (tr, te) in enumerate(splits):
        mi = np.flatnonzero(mf == k)
        assert not set(speakers[tr]).intersection(mspeakers[mi])
        vecs = [word_vec((1, 2))] + ([char_vec()] if model == "wordchar" else [])
        Xtr = sparse.hstack([v.fit_transform([bt[j] for j in tr]) for v in vecs]).tocsr()
        clf = LogisticRegression(class_weight="balanced", max_iter=3000, C=C).fit(Xtr, y[tr])
        def score(items):
            return clf.decision_function(sparse.hstack([v.transform(items) for v in vecs]).tocsr())
        pred[te] = score([bt[j] for j in te])
        for start in range(0, len(mi), 2000):
            part = mi[start:start+2000]
            mpred[part] = score([mt[j] for j in part])
        print(f"{args.period} fold {k+1}/5: train={len(tr)} binary={len(te)} middle={len(mi)}", flush=True)
    assert np.isfinite(pred).all() and np.isfinite(mpred).all()
    out = pl.concat([binary.with_columns(pl.Series("logodds", pred), pl.Series("fold", fold)),
                     centre.with_columns(pl.Series("logodds", mpred), pl.Series("fold", mf))])
    out.write_parquet(OUT / f"period_scores_{args.period}.parquet")
    prediction = (pred >= 0).astype(int)
    ci = bootstrap_ci(y, prediction, speakers, np.random.default_rng(42), n_boot=1000)
    rec = {"period": args.period, "spec": spec, "model": model, "C": C,
           "n_speeches": len(y), "n_speakers": len(np.unique(speakers)),
           "crossfit_macro_f1": float(f1_score(y, prediction, average="macro")), "ci95": ci,
           "caveat": "C/model were selected on pooled validation, including some cross-fitted speakers."}
    (OUT / f"period_metrics_{args.period}.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__": main()
