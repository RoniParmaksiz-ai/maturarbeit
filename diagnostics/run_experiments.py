"""Diagnostics steps 2-7: models on the exact split, speaker-level, length,
filtered, random-split, and speaker-bootstrap CIs.

Usage:
  uv run python diagnostics/run_experiments.py --stage tfidf
  uv run python diagnostics/run_experiments.py --stage emb_lr
  uv run --extra embeddings python diagnostics/run_experiments.py --stage mlp
  uv run python diagnostics/run_experiments.py --stage assemble

Uses diagnostics/prepared_30k.parquet + diagnostics/split.json (built by
make_split.py from test_model.load_sample/split_data). Selection metric is
validation macro F1; test macro F1 is reported.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

import test_model

OUT = Path("diagnostics")
C_GRID = [0.1, 1.0, 10.0]
LABELS = [0, 1]


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0))


def load_data():
    df = pl.read_parquet(OUT / "prepared_30k.parquet")
    split = json.loads((OUT / "split.json").read_text())
    y = np.array([0 if v == "left" else 1 for v in df.get_column("label").to_list()])
    X = np.asarray(df.get_column("embedding").to_list(), dtype=np.float32)
    data = {
        "df": df, "y": y, "X": X,
        "texts": df.get_column("TextScrubbed").to_list(),
        "speakers": df.get_column("PersonNumber").to_numpy(),
        "charlen": df.get_column("CharLen").to_numpy(),
        "flag_any": df.get_column("flag_any").to_numpy().astype(bool),
        "ids": df.get_column("ID").to_numpy(),
    }
    tr, va, te = (np.array(split[k]) for k in ("train_idx", "val_idx", "test_idx"))
    r = test_model.split_data(np.arange(len(y)), y, None, 42)
    conditions = {
        "speaker": (tr, va, te),
        "filtered": tuple(idx[~data["flag_any"][idx]] for idx in (tr, va, te)),
        "len500": tuple(idx[data["charlen"][idx] >= 500] for idx in (tr, va, te)),
        "random": (r[0], r[2], r[4]),
    }
    data["conditions"] = conditions
    return data


def tune_lr(Xtr, ytr, Xva, yva):
    best = None
    for C in C_GRID:
        lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=C)
        lr.fit(Xtr, ytr)
        score = macro_f1(yva, lr.predict(Xva))
        if best is None or score > best[0]:
            best = (score, C, lr)
    return best  # (val_macro_f1, C, fitted lr)


def run_tfidf(data, probs, results):
    variants = {
        "tfidf_char": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200_000, sublinear_tf=True),
        "tfidf_word": TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3),
    }
    for cond, (tr, va, te) in data["conditions"].items():
        for name, vec in variants.items():
            print(f"[{cond}] {name} ...", flush=True)
            Xtr = vec.fit_transform([data["texts"][i] for i in tr])
            Xva = vec.transform([data["texts"][i] for i in va])
            Xte = vec.transform([data["texts"][i] for i in te])
            val_f1, C, lr = tune_lr(Xtr, data["y"][tr], Xva, data["y"][va])
            p_va, p_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
            test_f1 = macro_f1(data["y"][te], (p_te >= 0.5).astype(int))
            key = f"{cond}__{name}"
            probs[key + "__val"] = p_va; probs[key + "__test"] = p_te
            probs[cond + "__val_idx"] = va; probs[cond + "__test_idx"] = te; probs[cond + "__train_idx"] = tr
            results[key] = {"C": C, "val_macro_f1": val_f1, "test_macro_f1": test_f1, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
            print(f"  C={C} val={val_f1:.4f} test={test_f1:.4f}", flush=True)


def run_emb_lr(data, probs, results):
    for cond, (tr, va, te) in data["conditions"].items():
        print(f"[{cond}] emb_lr ...", flush=True)
        scaler = StandardScaler().fit(data["X"][tr])
        Xtr, Xva, Xte = (scaler.transform(data["X"][i]) for i in (tr, va, te))
        val_f1, C, lr = tune_lr(Xtr, data["y"][tr], Xva, data["y"][va])
        p_va, p_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
        test_f1 = macro_f1(data["y"][te], (p_te >= 0.5).astype(int))
        key = f"{cond}__emb_lr"
        probs[key + "__val"] = p_va; probs[key + "__test"] = p_te
        results[key] = {"C": C, "val_macro_f1": val_f1, "test_macro_f1": test_f1, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
        print(f"  C={C} val={val_f1:.4f} test={test_f1:.4f}", flush=True)


def mlp_probs_on(X, idx, model, device):
    import torch
    model.eval(); probs = []
    with torch.inference_mode():
        for s in range(0, len(idx), 512):
            xb = torch.from_numpy(X[idx[s:s+512]]).to(device)
            probs.append(torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def run_mlp(data, probs, results):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = data["conditions"]["speaker"]
    y = data["y"]
    # 2c: existing checkpoint, no scaling (as originally trained)
    ckpt_path = Path("model_checkpoints/left_right_20261212_185559_724896/best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = test_model.NeuralNetwork(data["X"].shape[1], 2).to(device)
    model.load_state_dict(ckpt.get("best_model_state_dict", ckpt["model_state_dict"]))
    p_va = mlp_probs_on(data["X"], va, model, device)
    p_te = mlp_probs_on(data["X"], te, model, device)
    key = "speaker__mlp_checkpoint"
    probs[key + "__val"], probs[key + "__test"] = p_va, p_te
    results[key] = {"val_macro_f1": macro_f1(y[va], (p_va >= 0.5).astype(int)), "test_macro_f1": macro_f1(y[te], (p_te >= 0.5).astype(int)), "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    print(f"mlp_checkpoint val={results[key]['val_macro_f1']:.4f} test={results[key]['test_macro_f1']:.4f}", flush=True)
    np.savez(OUT / "mlp_checkpoint_probs.npz", ID=data["ids"][te], y=y[te], p_right=p_te, val_ID=data["ids"][va], val_y=y[va], val_p_right=p_va)

    # 2d: same architecture, StandardScaler inputs, weight_decay=1e-4, select by val macro F1
    torch.manual_seed(42); np.random.seed(42)
    scaler = StandardScaler().fit(data["X"][tr])
    Xs = scaler.transform(data["X"]).astype(np.float32)
    model = test_model.NeuralNetwork(Xs.shape[1], 2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    train_ds = TensorDataset(torch.from_numpy(Xs[tr]), torch.from_numpy(y[tr]))
    loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    best_f1, best_state = -1.0, None
    for epoch in range(20):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        pv = mlp_probs_on(Xs, va, model, device)
        f1 = macro_f1(y[va], (pv >= 0.5).astype(int))
        print(f"  retrained epoch {epoch+1}: val macroF1={f1:.4f}", flush=True)
        if f1 > best_f1:
            import copy; best_f1, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    p_va = mlp_probs_on(Xs, va, model, device); p_te = mlp_probs_on(Xs, te, model, device)
    key = "speaker__mlp_retrained_scaled"
    probs[key + "__val"], probs[key + "__test"] = p_va, p_te
    results[key] = {"val_macro_f1": macro_f1(y[va], (p_va >= 0.5).astype(int)), "test_macro_f1": macro_f1(y[te], (p_te >= 0.5).astype(int)), "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    print(f"mlp_retrained_scaled val={results[key]['val_macro_f1']:.4f} test={results[key]['test_macro_f1']:.4f}", flush=True)


def speaker_level_table(data, cond, model, p_test):
    te = data["conditions"][cond][2]
    y, spk = data["y"][te], data["speakers"][te]
    party_all = data["df"].get_column("party").to_list()
    rows = []
    for s in np.unique(spk):
        m = spk == s
        parties = [party_all[i] for i in te[m]]
        mode_party = max(set(parties), key=parties.count)
        true_label = int(round(float(y[m].mean())))
        rows.append({
            "condition": cond, "model": model, "speaker": int(s), "party": mode_party,
            "true_label": true_label, "n_speeches": int(m.sum()),
            "speech_accuracy": float(np.mean((p_test[m] >= 0.5).astype(int) == y[m])),
            "mean_p_right": float(p_test[m].mean()),
        })
    acc = float(np.mean([int(r["mean_p_right"] >= 0.5) == r["true_label"] for r in rows]))
    return rows, acc


def bootstrap_ci(y_test, pred, speakers_test, rng, n_boot=1000):
    uniq = np.unique(speakers_test)
    pos = {s: np.flatnonzero(speakers_test == s) for s in uniq}
    scores = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([pos[s] for s in sampled])
        scores.append(macro_f1(y_test[idx], pred[idx]))
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def run_assemble(data):
    probs = {}
    for f in sorted(OUT.glob("probs_*.npz")):
        with np.load(f) as z:
            for k in z.files:
                probs[k] = z[k]
    results = {}
    for f in sorted(OUT.glob("results_*.json")):
        results.update(json.loads(f.read_text()))
    rng = np.random.default_rng(20261212)
    summary, speaker_rows = {}, []
    models_by_cond = {}
    for k in probs:
        if k.endswith("__test") and not k.endswith("__test_idx"):
            cond, model = k[:-len("__test")].split("__", 1)
            models_by_cond.setdefault(cond, []).append(model)
    for cond in ("speaker", "filtered", "len500", "random"):
        te = data["conditions"][cond][2]
        for model in sorted(models_by_cond.get(cond, [])):
            p = probs[f"{cond}__{model}__test"]
            assert len(p) == len(te), (cond, model, len(p), len(te))
            rows, spk_acc = speaker_level_table(data, cond, model, p)
            speaker_rows.extend(rows)
            ci = bootstrap_ci(data["y"][te], (p >= 0.5).astype(int), data["speakers"][te], rng)
            key = f"{cond}__{model}"
            rec = dict(results.get(key, {}))
            rec.update({"test_macro_f1": macro_f1(data["y"][te], (p >= 0.5).astype(int)), "test_ci95": ci, "speaker_level_accuracy": spk_acc, "n_test_speakers": int(len(np.unique(data['speakers'][te])))})
            summary[key] = rec
            print(f"{key}: test={rec['test_macro_f1']:.4f} CI{ci} speaker_acc={spk_acc:.3f}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    pl.DataFrame(speaker_rows).write_csv(OUT / "speaker_level.csv")
    # Length quartiles on speaker-split test set
    te = data["conditions"]["speaker"][2]
    bounds = np.percentile(data["charlen"][te], [25, 50, 75])
    q = np.digitize(data["charlen"][te], bounds) + 1
    len_rows = []
    for model in sorted(models_by_cond.get("speaker", [])):
        p = probs[f"speaker__{model}__test"]
        for qi in (1, 2, 3, 4):
            m = q == qi
            len_rows.append({"model": model, "quartile": qi, "n": int(m.sum()), "macro_f1": macro_f1(data["y"][te][m], (p[m] >= 0.5).astype(int))})
    pl.DataFrame(len_rows).write_csv(OUT / "length_quartiles.csv")
    (OUT / "length_quartile_bounds.json").write_text(json.dumps({"q25": float(bounds[0]), "q50": float(bounds[1]), "q75": float(bounds[2])}, indent=2))
    print("length bounds", bounds)
    print(pl.DataFrame(len_rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["tfidf", "emb_lr", "mlp", "assemble"])
    args = ap.parse_args()
    data = load_data()
    if args.stage == "assemble":
        run_assemble(data); return
    probs, results = {}, {}
    if args.stage == "tfidf":
        run_tfidf(data, probs, results)
    elif args.stage == "emb_lr":
        run_emb_lr(data, probs, results)
    elif args.stage == "mlp":
        run_mlp(data, probs, results)
    np.savez(OUT / f"probs_{args.stage}.npz", **probs)
    (OUT / f"results_{args.stage}.json").write_text(json.dumps(results, indent=2))
    print(f"saved probs_{args.stage}.npz and results_{args.stage}.json")


if __name__ == "__main__":
    main()
