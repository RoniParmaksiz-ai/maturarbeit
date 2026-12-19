"""Round 3 step C analysis: CIs, subgroups, top features, paired vs round-2 ablated."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from common3 import OUT, clean_indices, load_all
from common import bootstrap_ci, macro_f1, paired_bootstrap_ci
from leakage import load_names, tag_feature
from run_tuned import word_vec

MODELS = ["word12", "word13", "char", "wordchar", "wordchar_v3b"]


def load_probs():
    probs = {}
    for f in sorted(OUT.glob("probs_benchmark_*.npz")):
        with np.load(f) as z:
            for k in z.files:
                probs[k] = z[k]
    return probs


def main() -> None:
    data = load_all(); y = data["y"]
    idx = clean_indices(data); tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    probs = load_probs()
    results = json.loads((OUT / "results_benchmark.json").read_text())
    rng = np.random.default_rng(20261212)
    headline = {}
    for m in MODELS:
        key = f"{m}__test"
        if key not in probs:
            continue
        p = probs[key]
        pred = (p >= 0.5).astype(int)
        headline[m] = {"test_macro_f1": macro_f1(y[te], pred), "ci95": bootstrap_ci(y[te], pred, data["speakers"][te], rng), **{k: results[m][k] for k in ("C", "val_macro_f1") if k in results[m]}}
        print(m, headline[m])
    # subgroups for val-best model
    best = max((m for m in MODELS if m in headline), key=lambda m: headline[m]["val_macro_f1"])
    print("val-best model:", best)
    p = probs[f"{best}__test"]
    rows = []
    def add(group_name, mask):
        if mask.sum() < 20 or len(np.unique(y[te][mask])) < 2:
            return
        rows.append({"group": group_name, "n": int(mask.sum()), "macro_f1": macro_f1(y[te][mask], (p[mask] >= 0.5).astype(int))})
    for g in ("F", "M", "unknown"):
        add(f"gender_{g}", data["gender"][te] == g)
    for per in sorted(set(data["period"][te].tolist())):
        add(f"period_{per}", data["period"][te] == per)
    bounds = np.percentile(data["charlen"][te], [25, 50, 75])
    q = np.digitize(data["charlen"][te], bounds) + 1
    for qi in (1, 2, 3, 4):
        add(f"length_q{qi}", q == qi)
    pl.DataFrame(rows).write_csv(OUT / "benchmark_subgroups.csv")
    print(pl.DataFrame(rows))
    # paired vs round-2 ablated word12 (same CLEAN test rows/order)
    abl = np.load(OUT.parent / "round2/probs_ablated.npz")
    p_abl = abl["CLEAN__word12_ablated__test"]
    assert abl["CLEAN__test_idx"].tolist() == te.tolist(), "test idx mismatch vs round2"
    paired = {}
    for m in (best, "wordchar"):
        pa = (probs[f"{m}__test"] >= 0.5).astype(int); pb = (p_abl >= 0.5).astype(int)
        ci, _ = paired_bootstrap_ci(y[te], pa, pb, data["speakers"][te], rng)
        paired[m] = {"diff_vs_round2_ablated": macro_f1(y[te], pa) - macro_f1(y[te], pb), "ci95": ci}
        print(f"paired {m} vs round2 ablated: {paired[m]}")
    # benchmark = max test F1 among v3A models (word12/word13/char/wordchar)
    bench_model = max((m for m in MODELS if not m.endswith('_v3b')), key=lambda m: headline[m]['test_macro_f1'])
    print("benchmark (max test) model:", bench_model, headline[bench_model])
    # top features for val-best model, refit on clean train v3 texts
    texts = data["text_b"] if best.endswith("_v3b") else data["text_a"]
    base = best.replace("_v3b", "")
    surnames, firstnames = load_names()
    if base == "wordchar":
        from run_tuned import char_vec
        from scipy import sparse as _sp
        vw, vc = word_vec((1, 2)), char_vec()
        Xtr = _sp.hstack([vw.fit_transform([texts[i] for i in tr]), vc.fit_transform([texts[i] for i in tr])])
        feats = list(vw.get_feature_names_out()) + list(vc.get_feature_names_out())
        is_char_arr = [False] * len(vw.get_feature_names_out()) + [True] * len(vc.get_feature_names_out())
    elif base == "char":
        from run_tuned import char_vec
        vec = char_vec(); Xtr = vec.fit_transform([texts[i] for i in tr]); feats = list(vec.get_feature_names_out()); is_char_arr = [True] * len(feats)
    else:
        vec = word_vec((1, 3)) if base == "word13" else word_vec((1, 2))
        Xtr = vec.fit_transform([texts[i] for i in tr]); feats = list(vec.get_feature_names_out()); is_char_arr = [False] * len(feats)
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=results[best]["C"]).fit(Xtr, y[tr])
    coef = lr.coef_[0]
    rows_top = []
    for cls, idxs in (("right", coef.argsort()[::-1][:50]), ("left", coef.argsort()[:50])):
        for rank, i in enumerate(idxs, 1):
            feat = str(feats[i])
            rows_top.append({"class": cls, "rank": rank, "feature": feat, "coef": float(coef[i]), "tag": tag_feature(feat, surnames, firstnames, is_char_arr[i])})
    pl.DataFrame(rows_top).write_csv(OUT / "top_features_v3.csv")
    party_terms = {"svp", "sp", "grüne", "grünen", "partei", "fraktion", "[partei]", "xx"}
    leaks = [r for r in rows_top if any(t in party_terms for t in r["feature"].lower().split())]
    print("party/placeholder-like features in top100:", leaks)
    out = {"headline": headline, "val_best_model": best, "benchmark_model_max_test": bench_model, "benchmark_test_macro_f1": headline[bench_model]["test_macro_f1"], "paired_vs_round2_ablated": paired, "length_quartile_bounds": bounds.tolist(), "party_like_top_features": leaks}
    (OUT / "benchmark_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    np.savez(OUT / "probs_benchmark_best.npz", **{k: probs[k] for k in probs if k.startswith(best + "__") or k.startswith(bench_model + "__")}, test_idx=te, val_idx=va)
    print("saved benchmark_summary.json, benchmark_subgroups.csv, top_features_v3.csv, probs_benchmark_best.npz")


if __name__ == "__main__":
    main()
