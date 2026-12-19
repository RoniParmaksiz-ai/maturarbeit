"""Round 4 step B: tuned TF-IDF benchmarks under each normalization spec.

Specs: v3a (round-3 texts), v3b, n1 (v3B+N1), n2 (v3B+N2), n3 (v3B+N3).
Models: word12, wordchar. C tuned on val with the wide grid + extension.
Usage: uv run python diagnostics/round4/benchmark4.py --spec v3a --model word12
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "diagnostics/round2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round3"))

import numpy as np
import polars as pl
from scipy import sparse

from common import macro_f1, tune_lr_grid
from common3 import DROP_CODES, OUT as R3OUT, clean_indices, load_all
from run_tuned import TFIDF_GRID, char_vec, word_vec

OUT = Path(__file__).resolve().parent


def spec_texts(data, spec):
    if spec == "v3a":
        return data["text_a"]
    if spec == "v3b":
        return data["text_b"]
    norm = pl.read_parquet(OUT / "normalized_texts.parquet")
    assert norm.get_column("ID").to_list() == data["ids"].tolist()
    return norm.get_column({"n1": "text_n1", "n2": "text_n2", "n3": "text_n3"}[spec]).to_list()


def matrices(model, texts, tr, va, te):
    pick = lambda idx: [texts[i] for i in idx]
    if model == "word12":
        v = word_vec((1, 2))
        return v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))
    if model == "wordchar":
        parts = []
        for v in (word_vec((1, 2)), char_vec()):
            parts.append((v.fit_transform(pick(tr)), v.transform(pick(va)), v.transform(pick(te))))
        return tuple(sparse.hstack([p[k] for p in parts]) for k in range(3))
    raise ValueError(model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=["v3a", "v3b", "n1", "n2", "n3"])
    ap.add_argument("--model", required=True, choices=["word12", "wordchar"])
    args = ap.parse_args()
    data = load_all(); y = data["y"]
    idx = clean_indices(data); tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    texts = spec_texts(data, args.spec)
    print(f"[{args.spec}/{args.model}] fitting ...", flush=True)
    Xtr, Xva, Xte = matrices(args.model, texts, tr, va, te)
    tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], TFIDF_GRID)
    p_va, p_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    key = f"{args.spec}__{args.model}"
    rec = {**tune, "test_macro_f1": macro_f1(y[te], (p_te >= 0.5).astype(int)), "n_test": int(len(te))}
    print(f"[{key}] C={tune['C']} val={tune['val_macro_f1']:.4f} test={rec['test_macro_f1']:.4f}", flush=True)
    probs = {key + "__val": p_va, key + "__test": p_te, "train_idx": tr, "val_idx": va, "test_idx": te}
    np.savez(OUT / f"probs_b4_{args.spec}_{args.model}.npz", **probs)
    (OUT / f"results_b4_{args.spec}_{args.model}.json").write_text(json.dumps({key: rec}, indent=2))
    print("saved")


if __name__ == "__main__":
    main()
