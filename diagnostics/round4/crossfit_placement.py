"""Speaker-held-out pooled placement for one round-4 specification.

Uses all CLEAN binary sample rows and all CLEAN middle-party rows with known
speakers, including overlaps. Each speaker is assigned exactly one fold;
no speech is scored by a model trained on that speaker. TF-IDF vocabularies
are fit *within* each training fold. Hyperparameters are selected on the
original validation split, not retuned using placement outcomes.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "round2"))
sys.path.insert(0, str(OUT.parent / "round3"))
from benchmark4 import spec_texts
from common3 import clean_indices, load_all, period_of
from middle_placement import LR_GROUPS
from run_tuned import char_vec, word_vec


def fold_for_middle_only(speaker):
    return int.from_bytes(hashlib.sha256(str(speaker).encode()).digest()[:8], "big") % 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, choices=["v3a", "v3b", "n1", "n2", "n3"])
    parser.add_argument("--switchers", action="store_true", help="also score all prepared CLEAN switcher speeches")
    args = parser.parse_args()
    spec = args.spec
    results = {m: json.loads((OUT / f"results_b4_{spec}_{m}.json").read_text())[f"{spec}__{m}"]
               for m in ("word12", "wordchar")}
    model = max(results, key=lambda m: results[m]["val_macro_f1"])
    C = results[model]["C"]
    data = load_all()
    idx = clean_indices(data)
    ii = np.sort(np.concatenate(list(idx.values())))
    y, speakers = data["y"][ii], data["speakers"][ii]
    texts_all = spec_texts(data, spec)
    texts = [texts_all[i] for i in ii]
    mid = pl.read_parquet(OUT / "middle_texts_v4.parquet")
    mtext = mid[{"v3a": "text_v3a", "v3b": "text_v3b", "n1": "n1", "n2": "n2", "n3": "n3"}[spec]].to_list()
    mspeakers = mid["PersonNumber"].to_numpy()
    assert not set(data["ids"][ii]).intersection(set(mid["ID"].to_list()))
    folds = np.full(len(ii), -1, dtype=np.int8)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(cv.split(np.zeros(len(ii)), y, speakers))
    speaker_fold = {}
    for fold, (train, test) in enumerate(splits):
        assert not set(speakers[train]).intersection(speakers[test])
        folds[test] = fold
        for s in np.unique(speakers[test]):
            assert s not in speaker_fold
            speaker_fold[s] = fold
    assert (folds >= 0).all()
    mfold = np.array([speaker_fold.get(s, fold_for_middle_only(s)) for s in mspeakers], dtype=np.int8)
    p = np.full(len(ii), np.nan); mp = np.full(mid.height, np.nan)
    if args.switchers:
        main_spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
        if spec != main_spec:
            raise ValueError("switcher texts are prepared only for the selected main spec")
        switchers = pl.read_parquet(OUT / "switcher_texts_v4.parquet")
        sw_speakers = switchers["PersonNumber"].to_numpy()
        sw_text = switchers["text"].to_list()
        sw_fold = np.array([speaker_fold.get(s, fold_for_middle_only(s)) for s in sw_speakers], dtype=np.int8)
        sw_pred = np.full(len(sw_text), np.nan)
    for fold, (train, test) in enumerate(splits):
        mi = np.flatnonzero(mfold == fold)
        assert not set(speakers[train]).intersection(mspeakers[mi]), "speaker leakage"
        vectors = [word_vec((1, 2))] + ([char_vec()] if model == "wordchar" else [])
        Xtr = sparse.hstack([v.fit_transform([texts[j] for j in train]) for v in vectors]).tocsr()
        clf = LogisticRegression(class_weight="balanced", max_iter=3000, C=C).fit(Xtr, y[train])
        def predict(items):
            return clf.decision_function(sparse.hstack([v.transform(items) for v in vectors]).tocsr())
        p[test] = predict([texts[j] for j in test])
        for start in range(0, len(mi), 2000):
            batch = mi[start:start+2000]
            mp[batch] = predict([mtext[j] for j in batch])
        if args.switchers:
            si = np.flatnonzero(sw_fold == fold)
            assert not set(speakers[train]).intersection(sw_speakers[si]), "switcher speaker leakage"
            for start in range(0, len(si), 2000):
                batch = si[start:start+2000]
                sw_pred[batch] = predict([sw_text[j] for j in batch])
        print(f"{spec} fold {fold+1}/5 train={len(train)} binary_test={len(test)} middle_test={len(mi)}", flush=True)
    assert np.isfinite(p).all() and np.isfinite(mp).all()
    abbr = data["df"]["party"].to_list()
    lookup = {a: g for g, aa in LR_GROUPS.items() for a in aa}
    norm = pl.read_parquet(OUT / "normalized_texts.parquet")
    assert norm["ID"].to_list() == data["ids"].tolist()
    base = data["text_b"]
    left_right = pl.DataFrame({
        "ID": data["ids"][ii], "PersonNumber": speakers,
        "party_group": [lookup.get(abbr[i], "other") for i in ii],
        "party_abbr": [abbr[i] for i in ii], "label": ["left" if yj == 0 else "right" for yj in y],
        "MeetingDate": [data["meeting_date"][i] for i in ii], "period": data["period"][ii],
        "fold": folds, "logodds": p,
        "n1_repl": norm["n1_repl"].gather(ii), "n2_del": norm["n2_del"].gather(ii),
        "n_tokens": [len(base[i].split()) for i in ii],
    })
    centre = pl.DataFrame({
        "ID": mid["ID"], "PersonNumber": mid["PersonNumber"], "party_group": mid["party_group"],
        "party_abbr": mid["MemberPartyAbbreviation"], "label": pl.Series(["middle"] * mid.height),
        "MeetingDate": mid["MeetingDate"],
        "period": [period_of(int(d[:4])) for d in mid["MeetingDate"]],
        "fold": mfold, "logodds": mp, "n1_repl": mid["n1_repl"],
        "n2_del": mid["n2_del"], "n_tokens": mid["n_tokens"],
    })
    both = pl.concat([left_right, centre], how="vertical_relaxed")
    assert both["ID"].n_unique() == both.height
    if args.switchers:
        assert np.isfinite(sw_pred).all()
        sw = switchers.drop("text").with_columns(pl.Series("fold", sw_fold), pl.Series("logodds", sw_pred))
        # Speeches already scored in the placement table must receive identical scores.
        check = sw.join(both.select("ID", pl.col("logodds").alias("placement_logodds")), on="ID", how="inner")
        assert np.allclose(check["logodds"].to_numpy(), check["placement_logodds"].to_numpy(), atol=1e-10)
        sw.write_parquet(OUT / f"switcher_scores_{spec}.parquet")
    both.write_parquet(OUT / f"placement_scores_{spec}.parquet")
    (OUT / f"placement_config_{spec}.json").write_text(json.dumps({"spec": spec, "model": model, "C": C,
        "val_macro_f1": results[model]["val_macro_f1"], "folds": 5,
        "selection_caveat": "C and model selected using original validation labels, including some cross-fit speakers."}, indent=2))
    print(f"saved {both.height} scores for {spec}, {model}, C={C}", flush=True)


if __name__ == "__main__":
    main()
