"""Shared round-2 utilities: data loading, CLEAN mask, tuned LR, bootstraps."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LABELS = [0, 1]

DROP_CODES = {"P-M", "P-F", "1VP-M", "1VP-F", "2VP-M", "2VP-F", "BR-M", "BR-F", "BPR-M", "VPBR-M"}
KEEP_CODES = {"Mit-M", "Mit-F", "MIT-M", "MIT-F", "*", "", "B"}


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0))


def load_all():
    df = pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet")
    split = json.loads((ROOT / "diagnostics/split.json").read_text())
    funcs = df.get_column("Function").fill_null("").to_list()
    clean_mask = np.array([f in KEEP_CODES for f in funcs])
    assert all(f in KEEP_CODES or f in DROP_CODES for f in set(funcs))
    data = {
        "df": df,
        "y": np.array([0 if v == "left" else 1 for v in df.get_column("label").to_list()]),
        "X": np.asarray(df.get_column("embedding").to_list(), dtype=np.float32),
        "texts": df.get_column("TextScrubbed").to_list(),
        "speakers": df.get_column("PersonNumber").to_numpy(),
        "charlen": df.get_column("CharLen").to_numpy(),
        "ids": df.get_column("ID").to_numpy(),
        "funcs": funcs,
        "clean_mask": clean_mask,
        "split": {k: np.array(split[k]) for k in ("train_idx", "val_idx", "test_idx")},
    }
    return data


def condition_indices(data, condition):
    tr, va, te = data["split"]["train_idx"], data["split"]["val_idx"], data["split"]["test_idx"]
    if condition == "FULL":
        return tr, va, te
    if condition == "CLEAN":
        m = data["clean_mask"]
        return tr[m[tr]], va[m[va]], te[m[te]]
    raise ValueError(condition)


def tune_lr_grid(Xtr, ytr, Xva, yva, grid, max_iter=3000):
    """Fit LR for each C; extend grid by x3.16 steps while optimum at edge."""
    grid = list(grid)
    evaluated = {}
    best = None
    ext = 0
    while True:
        for C in grid:
            if C in evaluated:
                continue
            lr = LogisticRegression(class_weight="balanced", max_iter=max_iter, C=C)
            lr.fit(Xtr, ytr)
            f1 = macro_f1(yva, lr.predict(Xva))
            evaluated[C] = f1
            print(f"    C={C:g} val={f1:.4f}", flush=True)
        best_C = max(evaluated, key=evaluated.get)
        lo, hi = min(grid), max(grid)
        if best_C == hi and ext < 6:
            grid.append(round(hi * 3.1623, 6)); ext += 1; continue
        if best_C == lo and ext < 6:
            grid.insert(0, round(lo / 3.1623, 6)); ext += 1; continue
        break
    best_C = max(evaluated, key=evaluated.get)
    lr = LogisticRegression(class_weight="balanced", max_iter=max_iter, C=best_C)
    lr.fit(Xtr, ytr)
    return {"C": best_C, "val_macro_f1": evaluated[best_C], "trace": {str(k): v for k, v in sorted(evaluated.items())}, "extended": ext}, lr


def bootstrap_ci(y_test, pred, speakers_test, rng, n_boot=1000):
    uniq = np.unique(speakers_test)
    pos = {s: np.flatnonzero(speakers_test == s) for s in uniq}
    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pos[s] for s in sampled])
        scores.append(macro_f1(y_test[idx], pred[idx]))
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def paired_bootstrap_ci(y_test, pred_a, pred_b, speakers_test, rng, n_boot=1000):
    """CI for macroF1(a) - macroF1(b) resampling the same speakers for both."""
    uniq = np.unique(speakers_test)
    pos = {s: np.flatnonzero(speakers_test == s) for s in uniq}
    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pos[s] for s in sampled])
        diffs.append(macro_f1(y_test[idx], pred_a[idx]) - macro_f1(y_test[idx], pred_b[idx]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], float(np.mean(diffs))


def speaker_level_accuracy(y_test, p_right, speakers_test):
    uniq = np.unique(speakers_test)
    correct = []
    for s in uniq:
        m = speakers_test == s
        true_label = int(round(float(y_test[m].mean())))
        correct.append(int(int(p_test_mean(p_right[m]) >= 0.5) == true_label))
    return float(np.mean(correct)), len(uniq)


def p_test_mean(x):
    return float(np.mean(x))
