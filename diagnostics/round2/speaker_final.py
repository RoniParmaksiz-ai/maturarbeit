"""Round 2 steps C/E/F assembly: headline CIs, paired diffs, speaker curves.

Loads probs_*.npz from run_tuned / leakage / fusion stages. For every
headline model: test macro F1 [speaker-bootstrap CI] and speaker-level
accuracy [bootstrap CI]. Paired bootstrap diffs for ablation and fusion
vs ablated TF-IDF. Step F first-k speaker curve for ablated TF-IDF, best
fusion (by val), and embeddings LR — all on CLEAN, speeches ordered by ID
(chronological proxy) within speaker.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from common import OUT, bootstrap_ci, condition_indices, load_all, macro_f1, paired_bootstrap_ci

KS = [1, 5, 10, 25, None]  # None = all


def load_probs():
    probs = {}
    for f in sorted(OUT.glob("probs_*.npz")):
        with np.load(f) as z:
            for k in z.files:
                probs[k] = z[k]
    return probs


def speaker_correctness(y_te, p, spk_te):
    uniq = np.unique(spk_te)
    correct, means = [], {}
    for s in uniq:
        m = spk_te == s
        true_label = int(round(float(y_te[m].mean())))
        means[s] = float(p[m].mean())
        correct.append(int(int(means[s] >= 0.5) == true_label))
    return np.array(uniq), np.array(correct, dtype=float), means


def speaker_acc_ci(y_te, p, spk_te, rng, n_boot=1000):
    uniq, correct, _ = speaker_correctness(y_te, p, spk_te)
    acc = float(correct.mean())
    boots = []
    for _ in range(n_boot):
        boots.append(correct[rng.integers(0, len(correct), len(correct))].mean())
    return acc, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def first_k_accuracy(y_te, p, spk_te, ids_te, k):
    order = np.argsort(ids_te)
    correct = []
    for s in np.unique(spk_te):
        idx = [i for i in order if spk_te[i] == s]
        if k is not None:
            idx = idx[:k]
        true_label = int(round(float(y_te[idx].mean())))
        correct.append(int(int(float(p[idx].mean()) >= 0.5) == true_label))
    return float(np.mean(correct)), len(correct)


def main() -> None:
    data = load_all(); y = data["y"]
    probs = load_probs()
    # probs_early_<alpha>.npz all use the same keys; pin the best-by-val alpha explicitly
    _early_files = {}
    for _f in sorted(OUT.glob("results_early_*.json")):
        _early_files[_f.stem] = json.loads(_f.read_text())["early_fusion_best"]
    if _early_files:
        _best_tag = max(_early_files, key=lambda t: _early_files[t]["val_macro_f1"]).replace("results_", "")
        with np.load(OUT / f"probs_{_best_tag}.npz") as _z:
            for _k in ("CLEAN__earlyfusion__val", "CLEAN__earlyfusion__test"):
                probs[_k] = _z[_k]
        print(f"early fusion pinned to best-by-val alpha file: probs_{_best_tag}.npz")
    rng = np.random.default_rng(20261212)
    headline = {}
    # (condition, model_name, prob_key)
    entries = []
    for cond in ("FULL", "CLEAN"):
        for model in ("word12", "word13", "char", "wordchar", "emb"):
            key = f"{cond}__{model}"
            if key + "__test" in probs:
                entries.append((cond, model, key))
    entries += [
        ("CLEAN", "word12_ablated", "CLEAN__word12_ablated"),
        ("CLEAN", "char_ablated", "CLEAN__char_ablated"),
        ("CLEAN", "latefusion", "CLEAN__latefusion"),
    ]
    # best early fusion by val among completed alphas
    early = {}
    for f in sorted(OUT.glob("results_early_*.json")):
        rec = json.loads(f.read_text())
        early[f.stem] = rec["early_fusion_best"]
    if early:
        best_tag = max(early, key=lambda t: early[t]["val_macro_f1"])
        entries.append(("CLEAN", f"earlyfusion_{early[best_tag]['alpha']}", "CLEAN__earlyfusion"))
        print("best early:", best_tag, early[best_tag])
    curves = {}
    for cond, model, key in entries:
        te = condition_indices(data, cond)[2]
        p = probs[key + "__test"]
        assert len(p) == len(te), (key, len(p), len(te))
        pred = (p >= 0.5).astype(int)
        f1 = macro_f1(y[te], pred)
        ci = bootstrap_ci(y[te], pred, data["speakers"][te], rng)
        spk_acc, spk_ci = speaker_acc_ci(y[te], p, data["speakers"][te], rng)
        headline[key] = {"test_macro_f1": f1, "ci95": ci, "speaker_level_accuracy": spk_acc, "speaker_acc_ci95": spk_ci, "n_test": int(len(te)), "n_test_speakers": int(len(np.unique(data['speakers'][te])))}
        print(f"{key}: F1={f1:.4f} CI=[{ci[0]:.3f},{ci[1]:.3f}] spk={spk_acc:.3f} [{spk_ci[0]:.3f},{spk_ci[1]:.3f}]", flush=True)

    te_clean = condition_indices(data, "CLEAN")[2]
    def paired(key_a, key_b, label):
        pa = (probs[key_a + "__test"] >= 0.5).astype(int)
        pb = (probs[key_b + "__test"] >= 0.5).astype(int)
        ci, mean_diff = paired_bootstrap_ci(y[te_clean], pa, pb, data["speakers"][te_clean], rng)
        point = macro_f1(y[te_clean], pa) - macro_f1(y[te_clean], pb)
        print(f"paired {label}: diff={point:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] excludes0={ci[0] > 0 or ci[1] < 0}", flush=True)
        return {"diff": point, "ci95": ci, "excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}

    paired_diffs = {
        "ablated_word12_minus_word12": paired("CLEAN__word12_ablated", "CLEAN__word12", "ablation word12"),
        "ablated_char_minus_char": paired("CLEAN__char_ablated", "CLEAN__char", "ablation char"),
        "latefusion_minus_ablated_word12": paired("CLEAN__latefusion", "CLEAN__word12_ablated", "late fusion"),
    }
    if early:
        paired_diffs["earlyfusion_minus_ablated_word12"] = paired("CLEAN__earlyfusion", "CLEAN__word12_ablated", "early fusion")
        best_fusion_key = "CLEAN__earlyfusion" if headline["CLEAN__earlyfusion"]["test_macro_f1"] >= headline["CLEAN__latefusion"]["test_macro_f1"] else "CLEAN__latefusion"
        # best fusion for step F is by validation (selection metric), recomputed below from results files
    # Step F: final three models on CLEAN
    fusion_results = {}
    if (OUT / "results_late.json").exists():
        fusion_results["late"] = json.loads((OUT / "results_late.json").read_text())["late_fusion"]
    if early:
        fusion_results["early"] = max(early.values(), key=lambda r: r["val_macro_f1"])
    best_fusion = max(fusion_results, key=lambda k: fusion_results[k]["val_macro_f1"]) if fusion_results else None
    best_fusion_key = {"late": "CLEAN__latefusion", "early": "CLEAN__earlyfusion"}.get(best_fusion)
    final_models = {"ablated_tfidf_word12": "CLEAN__word12_ablated", "emb_lr": "CLEAN__emb"}
    if best_fusion_key:
        final_models[f"best_fusion_{best_fusion}"] = best_fusion_key
    curve_rows = []
    for name, key in final_models.items():
        p = probs[key + "__test"]
        for k in KS:
            acc, nspk = first_k_accuracy(y[te_clean], p, data["speakers"][te_clean], data["ids"][te_clean], k)
            curve_rows.append({"model": name, "k": "all" if k is None else k, "speaker_accuracy": acc, "n_speakers": nspk})
            print(f"curve {name} k={k}: {acc:.3f}", flush=True)
    pl.DataFrame(curve_rows).write_csv(OUT / "speaker_curves.csv")
    out = {"headline": headline, "paired": paired_diffs, "best_fusion_by_val": best_fusion, "early_alphas": early}
    (OUT / "summary2.json").write_text(json.dumps(out, indent=2))
    print("wrote summary2.json, speaker_curves.csv")


if __name__ == "__main__":
    main()
