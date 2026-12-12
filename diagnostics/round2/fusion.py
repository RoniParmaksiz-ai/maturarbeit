"""Round 2 step E: do embeddings add anything on top of ablated TF-IDF (CLEAN)?

1. Late fusion: p = w*p_tfidf + (1-w)*p_emb, w in {0,0.1,...,1} tuned on val.
   p_tfidf = ablated word12 (best ablated TF-IDF by val), p_emb = embeddings LR (CLEAN).
2. Early fusion: hstack(ablated TF-IDF, alpha * scaled embeddings),
   alpha in {0.1,0.3,1,3}, C tuned on val (grid extended at edges).
Paired-bootstrap CIs vs ablated TF-IDF alone are computed in speaker_final.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.preprocessing import StandardScaler

from common import OUT, condition_indices, load_all, macro_f1, tune_lr_grid
from run_tuned import word_vec


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=None, help="run only this early-fusion alpha (default: late fusion only)")
    args = ap.parse_args()
    data = load_all(); y = data["y"]
    tr, va, te = condition_indices(data, "CLEAN")
    abl = np.load(OUT / "probs_ablated.npz")
    emb = np.load(OUT / "probs_emb.npz")
    p_tfidf_va, p_tfidf_te = abl["CLEAN__word12_ablated__val"], abl["CLEAN__word12_ablated__test"]
    p_emb_va, p_emb_te = emb["CLEAN__emb__val"], emb["CLEAN__emb__test"]
    probs, results = {}, {}
    # Late fusion
    trace = {}
    best_w, best_f1 = None, -1.0
    for wi in range(11):
        w = wi / 10
        f1 = macro_f1(y[va], ((w * p_tfidf_va + (1 - w) * p_emb_va) >= 0.5).astype(int))
        trace[w] = f1
        print(f"late w={w:.1f} val={f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_w = f1, w
    p_te = best_w * p_tfidf_te + (1 - best_w) * p_emb_te
    probs["CLEAN__latefusion__val"] = best_w * p_tfidf_va + (1 - best_w) * p_emb_va
    probs["CLEAN__latefusion__test"] = p_te
    results["late_fusion"] = {"w": best_w, "val_macro_f1": best_f1, "test_macro_f1": macro_f1(y[te], (p_te >= 0.5).astype(int)), "trace": trace}
    print(f"late fusion best w={best_w} val={best_f1:.4f} test={results['late_fusion']['test_macro_f1']:.4f}")
    np.savez(OUT / "probs_late.npz", **probs)
    (OUT / "results_late.json").write_text(json.dumps({"late_fusion": results["late_fusion"], "ablated_tfidf_reference": {"val_macro_f1": macro_f1(y[va], (p_tfidf_va >= 0.5).astype(int)), "test_macro_f1": macro_f1(y[te], (p_tfidf_te >= 0.5).astype(int))}}, indent=2))
    print("saved probs_late.npz / results_late.json")
    if args.alpha is None:
        return
    # Early fusion
    abl_texts_df = pl.read_parquet(OUT / "ablated_texts.parquet")
    abl_texts = abl_texts_df.get_column("TextAblated").to_list()
    assert abl_texts_df.get_column("ID").to_list() == data["ids"].tolist()
    vec = word_vec((1, 2))
    Ttr = vec.fit_transform([abl_texts[i] for i in tr])
    Tva = vec.transform([abl_texts[i] for i in va]); Tte = vec.transform([abl_texts[i] for i in te])
    scaler = StandardScaler().fit(data["X"][tr])
    Etr = sparse.csr_matrix(scaler.transform(data["X"][tr]).astype(np.float32))
    Eva = sparse.csr_matrix(scaler.transform(data["X"][va]).astype(np.float32))
    Ete = sparse.csr_matrix(scaler.transform(data["X"][te]).astype(np.float32))
    best = None
    for alpha in (args.alpha,):
        print(f"early alpha={alpha} tuning ...", flush=True)
        Xtr = sparse.hstack([Ttr, alpha * Etr]); Xva = sparse.hstack([Tva, alpha * Eva]); Xte = sparse.hstack([Tte, alpha * Ete])
        tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
        p_va, p_te2 = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
        rec = {"alpha": alpha, **tune, "test_macro_f1": macro_f1(y[te], (p_te2 >= 0.5).astype(int))}
        print(f"  alpha={alpha} C={tune['C']} val={tune['val_macro_f1']:.4f} test={rec['test_macro_f1']:.4f}", flush=True)
        if best is None or tune["val_macro_f1"] > best[0]:
            best = (tune["val_macro_f1"], rec, p_va, p_te2)
    _, rec, p_va, p_te2 = best
    probs["CLEAN__earlyfusion__val"], probs["CLEAN__earlyfusion__test"] = p_va, p_te2
    results["early_fusion_best"] = rec
    results["ablated_tfidf_reference"] = {"val_macro_f1": macro_f1(y[va], (p_tfidf_va >= 0.5).astype(int)), "test_macro_f1": macro_f1(y[te], (p_tfidf_te >= 0.5).astype(int))}
    tag = str(args.alpha).replace(".", "p")
    np.savez(OUT / f"probs_early_{tag}.npz", **probs)
    (OUT / f"results_early_{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"saved probs_early_{tag}.npz / results_early_{tag}.json")


if __name__ == "__main__":
    main()
