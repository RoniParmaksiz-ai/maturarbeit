"""Round 2 step C: properly tuned baselines on FULL and CLEAN.

Models: tfidf word(1,2), word(1,3), char_wb(3,5), word+char hstack, embeddings LR.
TF-IDF params as round 1: word min_df=3; char min_df=3, max_features=200k, sublinear.
Grids per task; tune_lr_grid extends by x3.16 while the optimum is at an edge.
Usage: uv run python diagnostics/round2/run_tuned.py --model word12|word13|char|wordchar|emb
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from common import OUT, condition_indices, load_all, macro_f1, tune_lr_grid

TFIDF_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
EMB_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]


def word_vec(ngram):
    return TfidfVectorizer(analyzer="word", ngram_range=ngram, min_df=3)


def char_vec():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200_000, sublinear_tf=True)


def matrices(model, data, tr, va, te, texts=None):
    texts = data["texts"] if texts is None else texts
    pick = lambda idx: [texts[i] for i in idx]
    if model == "emb":
        scaler = StandardScaler().fit(data["X"][tr])
        return tuple(scaler.transform(data["X"][i]) for i in (tr, va, te))
    if model == "word12":
        v = word_vec((1, 2)); return v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))
    if model == "word13":
        v = word_vec((1, 3)); return v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))
    if model == "char":
        v = char_vec(); return v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))
    if model == "wordchar":
        vw, vc = word_vec((1, 2)), char_vec()
        parts = []
        for vec in (vw, vc):
            parts.append((vec.fit_transform(pick(tr)), vec.transform(pick(va)), vec.transform(pick(te))))
        return tuple(sparse.hstack([p[k] for p in parts]) for k in range(3))
    raise ValueError(model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["word12", "word13", "char", "wordchar", "emb"])
    args = ap.parse_args()
    data = load_all(); y = data["y"]
    grid = EMB_GRID if args.model == "emb" else TFIDF_GRID
    probs, results = {}, {}
    for cond in ("FULL", "CLEAN"):
        tr, va, te = condition_indices(data, cond)
        print(f"[{cond}] {args.model} fitting vectorizer/scaler ...", flush=True)
        Xtr, Xva, Xte = matrices(args.model, data, tr, va, te)
        print(f"[{cond}] {args.model} tuning C ...", flush=True)
        tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], grid)
        p_va, p_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
        key = f"{cond}__{args.model}"
        results[key] = {**tune, "test_macro_f1": macro_f1(y[te], (p_te >= 0.5).astype(int)), "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
        probs[key + "__val"], probs[key + "__test"] = p_va, p_te
        probs[cond + "__val_idx"], probs[cond + "__test_idx"], probs[cond + "__train_idx"] = va, te, tr
        print(f"[{cond}] {args.model}: C={tune['C']} val={results[key]['val_macro_f1']:.4f} test={results[key]['test_macro_f1']:.4f}", flush=True)
    np.savez(OUT / f"probs_{args.model}.npz", **probs)
    (OUT / f"results_{args.model}.json").write_text(json.dumps(results, indent=2))
    print(f"saved probs_{args.model}.npz / results_{args.model}.json")


if __name__ == "__main__":
    main()
