"""Round 4 step B assembly: test F1 [CI] per spec x model, paired diffs vs v3A,
main-spec decision, and top-50 features for v3B+N3 word+char."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "diagnostics/round2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round3"))

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from benchmark4 import spec_texts
from common import bootstrap_ci, paired_bootstrap_ci
from common3 import clean_indices, load_all
from leakage import load_names, tag_feature
from run_tuned import char_vec, word_vec

OUT = Path(__file__).resolve().parent
SPECS = ["v3a", "v3b", "n1", "n2", "n3"]
MODELS = ["word12", "wordchar"]


def main() -> None:
    data = load_all(); y = data["y"]
    idx = clean_indices(data); tr, va, te = idx["train_idx"], idx["val_idx"], idx["test_idx"]
    rng = np.random.default_rng(7)
    probs, results, table = {}, {}, []
    for spec in SPECS:
        for model in MODELS:
            key = f"{spec}__{model}"
            probs[key] = np.load(OUT / f"probs_b4_{spec}_{model}.npz")[key + "__test"]
            results[key] = json.loads((OUT / f"results_b4_{spec}_{model}.json").read_text())[key]
    for model in MODELS:
        base_pred = (probs[f"v3a__{model}"] >= 0.5).astype(int)
        for spec in SPECS:
            key = f"{spec}__{model}"
            pred = (probs[key] >= 0.5).astype(int)
            ci = bootstrap_ci(y[te], pred, data["speakers"][te], rng)
            row = {"spec": spec, "model": model, "C": results[key]["C"], "extended": results[key].get("extended", False),
                   "val_macro_f1": results[key]["val_macro_f1"], "test_macro_f1": results[key]["test_macro_f1"], "test_ci95": ci}
            if spec != "v3a":
                pci, _ = paired_bootstrap_ci(y[te], pred, base_pred, data["speakers"][te], rng)
                row["paired_diff_vs_v3a"] = float(f1_score(y[te], pred, average="macro") - f1_score(y[te], base_pred, average="macro"))
                row["paired_ci95_vs_v3a"] = pci
            table.append(row)
            print(row, flush=True)
    selected = {spec: max(MODELS, key=lambda model: results[f"{spec}__{model}"]["val_macro_f1"]) for spec in SPECS}
    baseline_key = f"v3a__{selected['v3a']}"
    val_diff = results[f"n3__{selected['n3']}"]["val_macro_f1"] - results[baseline_key]["val_macro_f1"]
    main_spec = "n3" if val_diff >= -0.02 else "v3a"
    selected_comparisons = {}
    baseline = (probs[baseline_key] >= 0.5).astype(int)
    for spec in SPECS:
        key = f"{spec}__{selected[spec]}"
        pred = (probs[key] >= 0.5).astype(int)
        ci = bootstrap_ci(y[te], pred, data["speakers"][te], rng)
        pci, _ = paired_bootstrap_ci(y[te], pred, baseline, data["speakers"][te], rng)
        selected_comparisons[spec] = {"model": selected[spec], "C": results[key]["C"],
            "val_macro_f1": results[key]["val_macro_f1"], "test_macro_f1": results[key]["test_macro_f1"],
            "test_ci95": ci, "test_diff_vs_selected_v3a": float(f1_score(y[te], pred, average="macro") - f1_score(y[te], baseline, average="macro")),
            "paired_ci95_vs_selected_v3a": pci}
    decision = {"rule": "v3B+N3 unless its best validation F1 is >0.02 below v3A's best validation F1",
                "n3_val_minus_v3a": val_diff, "main_spec": main_spec, "main_model": selected[main_spec],
                "main_C": results[f"{main_spec}__{selected[main_spec]}"]["C"]}
    # Top features for the validation-selected N3 model, fit on CLEAN train.
    texts = spec_texts(data, "n3")
    pick = lambda ii: [texts[i] for i in ii]
    wv = word_vec((1, 2))
    Xtr = wv.fit_transform(pick(tr))
    names = list(wv.get_feature_names_out())
    is_char = np.zeros(len(names), dtype=bool)
    if selected["n3"] == "wordchar":
        cv = char_vec()
        Xtr = sparse.hstack([Xtr, cv.fit_transform(pick(tr))])
        cn = list(cv.get_feature_names_out())
        names += cn
        is_char = np.concatenate([is_char, np.ones(len(cn), dtype=bool)])
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=results[f"n3__{selected['n3']}"]["C"]).fit(Xtr, y[tr])
    surnames, firstnames = load_names()
    topo = {}
    for cls, lab in ((0, "left"), (1, "right")):
        coef = lr.coef_[0] * (1 if cls == 1 else -1)
        order = np.argsort(-coef)[:50]
        topo[lab] = [{"feature": names[j], "coef_toward_class": float(coef[j]),
                      "char": bool(is_char[j]), "tag": tag_feature(names[j], surnames, firstnames, bool(is_char[j]))} for j in order]
    pl.DataFrame([{"class": lab, **r} for lab, rows in topo.items() for r in rows]).write_csv(OUT / "top_features_n3.csv")
    summary = {"table": table, "decision": decision, "selected_comparisons": selected_comparisons, "top_features_n3": topo,
               "main_spec_C": {"word12": results[f"{main_spec}__word12"]["C"], "wordchar": results[f"{main_spec}__wordchar"]["C"]}}
    (OUT / "benchmark4_summary.json").write_text(json.dumps(summary, indent=2))
    print("decision:", decision)
    print("wrote benchmark4_summary.json + top_features_n3.csv")


if __name__ == "__main__":
    main()
