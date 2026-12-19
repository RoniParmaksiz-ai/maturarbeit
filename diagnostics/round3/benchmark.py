"""Round 3 step C: TF-IDF benchmark on CLEAN with scrub v3.

Models word12/word13/char/wordchar on v3A texts; --model v3b_best reruns the
best-by-val v3A configuration on v3B texts (surnames additionally deleted).
Wide C grid with extension (round2 tune_lr_grid). Saves probs + results here.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import sparse

from common3 import OUT, clean_indices, load_all  # inserts diagnostics/round2 on sys.path
from common import macro_f1, tune_lr_grid  # round2 utilities
from run_tuned import TFIDF_GRID, char_vec, word_vec

VECS = {"word12": lambda: word_vec((1, 2)), "word13": lambda: word_vec((1, 3)), "char": char_vec}


def matrices(model, texts, tr, va, te):
    pick = lambda idx: [texts[i] for i in idx]
    if model in VECS:
        v = VECS[model]()
        return v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))
    if model == "wordchar":
        parts = []
        for v in (word_vec((1, 2)), char_vec()):
            parts.append((v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))))
        return tuple(sparse.hstack([p[k] for p in parts]) for k in range(3))
    raise ValueError(model)


def run_one(model_key, base_model, texts, data, probs, results):
    idx = clean_indices(data); tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]; y = data["y"]
    print(f"[{model_key}] fitting vectorizer ...", flush=True)
    Xtr, Xva, Xte = matrices(base_model, texts, tr, va, te)
    print(f"[{model_key}] tuning C ...", flush=True)
    tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], TFIDF_GRID)
    def f1(p): 
        from common import macro_f1
        return macro_f1(y[te], (p >= 0.5).astype(int))
    p_va, p_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    probs[model_key + "__val"], probs[model_key + "__test"] = p_va, p_te
    probs["CLEAN__train_idx"], probs["CLEAN__val_idx"], probs["CLEAN__test_idx"] = tr, va, te
    results[model_key] = {**tune, "base_model": base_model, "test_macro_f1": f1(p_te), "n_test": int(len(te))}
    print(f"[{model_key}] C={tune['C']} val={tune['val_macro_f1']:.4f} test={results[model_key]['test_macro_f1']:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=["word12", "word13", "char", "wordchar", "v3b_best"])
    args = ap.parse_args()
    data = load_all()
    results_path = OUT / "results_benchmark.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    probs = {}
    if args.model == "v3b_best":
        best_key = max((k for k in results if not k.endswith("_v3b")), key=lambda k: results[k]["val_macro_f1"])
        base = results[best_key]["base_model"]
        run_one(f"{base}_v3b", base, data["text_b"], data, probs, results)
        np.savez(OUT / "probs_benchmark_v3b.npz", **probs)
    else:
        run_one(args.model, args.model, data["text_a"], data, probs, results)
        np.savez(OUT / f"probs_benchmark_{args.model}.npz", **probs)
    results_path.write_text(json.dumps(results, indent=2))
    print("saved", results_path)


if __name__ == "__main__":
    main()
