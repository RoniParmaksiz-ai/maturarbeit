"""Round 2 step D: TF-IDF leakage check and ablation (on CLEAN).

Refits the best word model (word12 by val on CLEAN) and best char model,
prints top-50 features per class, tags each feature, then ablates: every
non-substantive tagged term plus all member surnames (from
member_party_history FirstName/LastName; the cleaned parquet has no speaker
name columns) is removed from the text (word-boundary replacement with
'xx'; char model additionally gets the tagged char grams as stop_words).
Re-tunes C on validation and reports the drop vs the non-ablated model.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import OUT, condition_indices, load_all, macro_f1, tune_lr_grid
from run_tuned import char_vec, word_vec

CANTONS = {"zürich", "bern", "luzern", "uri", "schwyz", "obwalden", "nidwalden", "glarus", "zug", "fribourg", "solothurn", "basel", "schaffhausen", "appenzell", "st. gallen", "graubünden", "aargau", "thurgau", "ticino", "tessin", "vaud", "wallis", "neuenburg", "genf", "jura", "ka­ton", "kanton"}
ADDRESS = {"frau", "herr", "kollege", "kollegin", "kollegen", "kolleginnen", "präsident", "präsidentin", "bundesrat", "bundesrätin", "geschätzte", "geschätzter", "damen", "herren"}
PARTY_WORDS = {"grüne", "grünen", "grüner", "sozialdemokratische", "volkspartei", "freisinnige", "christlichdemokratische", "bürgerliche"}
PARTY_ABBR = {"svp", "sp", "fdp", "cvp", "glp", "gps", "evp", "bdp", "edu", "lega", "sd", "al", "basta", "gb", "csp", "ldp", "lps"}
CAMP = {"linke", "linken", "linker", "rechte", "rechten", "link", "rechts"}

# Manual overrides after inspecting the top-50 lists (see top_features.csv).
OVERRIDES = {
    "frau": "form of address/role", "herr": "form of address/role", "herr bundesrat": "form of address/role",
    "kollege": "form of address/role", "geschätzte kollegin": "form of address/role", "schauen sie": "form of address/role",
    "grünen": "party/group name or abbreviation", "wir grünen": "party/group name or abbreviation",
    "grüne": "party/group name or abbreviation", "grüne fraktion": "party/group name or abbreviation",
    "die grüne": "party/group name or abbreviation", "der grünen": "party/group name or abbreviation",
    "die grünen": "party/group name or abbreviation", "grünen fraktion": "party/group name or abbreviation",
    "partei fraktion": "party/group name or abbreviation",
    "linken": "party/group name or abbreviation", "linke": "party/group name or abbreviation",
    "bag": "substantive policy vocabulary", "ubs": "substantive policy vocabulary",
    "rau ": "form of address/role", "frau ": "form of address/role", " frau": "form of address/role", "frau": "form of address/role",
    "herr ": "form of address/role", "err ": "form of address/role", "srat,": "form of address/role",
    "linke": "party/group name or abbreviation", "link": "party/group name or abbreviation",
    " link": "party/group name or abbreviation", "link": "party/group name or abbreviation",
    " lin": "party/group name or abbreviation", "inke": "party/group name or abbreviation",
    "inken": "party/group name or abbreviation", " link": "party/group name or abbreviation",
    "rüne": "party/group name or abbreviation", "grüne": "party/group name or abbreviation",
    "üne": "party/group name or abbreviation", "ünen": "party/group name or abbreviation",
    "ünen ": "party/group name or abbreviation", "rünen": "party/group name or abbreviation",
    " grün": "party/group name or abbreviation", " grü": "party/group name or abbreviation",
    "rüne ": "party/group name or abbreviation", "üne ": "party/group name or abbreviation",
    "grü": "party/group name or abbreviation", "rün": "party/group name or abbreviation",
    "ü": "party/group name or abbreviation", "neri": "substantive policy vocabulary",
    "fetz": "person name", "fet": "person name",
}


def load_names():
    h = pl.read_parquet(Path(__file__).resolve().parents[2] / "parlament_data/member_party_history_2000_2025_de.parquet")
    surnames = {s.strip().lower() for s in h.get_column("LastName").drop_nulls().to_list() if len(s.strip()) >= 3}
    firstnames = {s.strip().lower() for s in h.get_column("FirstName").drop_nulls().to_list() if len(s.strip()) >= 3}
    return surnames, firstnames


def tag_feature(feat, surnames, firstnames, is_char):
    if feat in OVERRIDES:
        return OVERRIDES[feat]
    tokens = [t for t in re.split(r"[^0-9a-zäöüß]+", feat.lower()) if t]
    core = feat.strip().lower()
    if is_char:
        if core.startswith("herr") or core in ADDRESS:
            return "form of address/role"
        if any(s.startswith(core) and len(core) >= 4 for s in surnames):
            return "person name"
        if len(core) >= 3 and any(pw.startswith(core) or core in pw for pw in PARTY_WORDS | PARTY_ABBR):
            return "party/group name or abbreviation"
        return "substantive policy vocabulary"
    if any(t in surnames or t in firstnames for t in tokens):
        return "person name"
    if any(t in PARTY_ABBR or t in PARTY_WORDS or t in CAMP for t in tokens):
        return "party/group name or abbreviation"
    if any(t in CANTONS for t in tokens):
        return "canton/place"
    if any(t in ADDRESS for t in tokens):
        return "form of address/role"
    return "substantive policy vocabulary"


def top_features(vec, lr, surnames, firstnames, is_char, model_name):
    feats = vec.get_feature_names_out(); coef = lr.coef_[0]
    rows = []
    for cls, idxs in (("right", coef.argsort()[::-1][:50]), ("left", coef.argsort()[:50])):
        for rank, i in enumerate(idxs, 1):
            rows.append({"model": model_name, "class": cls, "rank": rank, "feature": str(feats[i]), "coef": float(coef[i]), "tag": tag_feature(str(feats[i]), surnames, firstnames, is_char)})
    return rows


def ablate_texts(texts, terms):
    terms = sorted({t for t in terms if len(t.strip()) >= 2}, key=len, reverse=True)
    pat = re.compile(r"(?<![0-9a-zäöüß])(" + "|".join(re.escape(t) for t in terms) + r")(?![0-9a-zäöüß])", re.IGNORECASE)
    return [pat.sub("xx", t) for t in texts], terms


def main() -> None:
    data = load_all(); y = data["y"]
    tr, va, te = condition_indices(data, "CLEAN")
    surnames, firstnames = load_names()
    print(f"surnames={len(surnames)} firstnames={len(firstnames)}")
    res_word = json.loads((OUT / "results_word12.json").read_text())["CLEAN__word12"]
    res_char = json.loads((OUT / "results_char.json").read_text())["CLEAN__char"]
    rows = []
    fits = {}
    for name, vec, C, is_char in (("word12", word_vec((1, 2)), res_word["C"], False), ("char", char_vec(), res_char["C"], True)):
        Xtr = vec.fit_transform([data["texts"][i] for i in tr])
        lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=C).fit(Xtr, y[tr])
        rows.extend(top_features(vec, lr, surnames, firstnames, is_char, name))
        fits[name] = (vec, lr)
        print(f"{name}: extracted top features (C={C})")
    pl.DataFrame(rows).write_csv(OUT / "top_features.csv")
    for r in rows:
        print(f"{r['model']:7s} {r['class']:5s} {r['rank']:2d} {r['coef']:+.2f} {r['feature']!r} -> {r['tag']}")
    word_terms = [r["feature"] for r in rows if r["model"] == "word12" and r["tag"] != "substantive policy vocabulary"]
    char_terms = [r["feature"] for r in rows if r["model"] == "char" and r["tag"] != "substantive policy vocabulary"]
    stop_terms = sorted(set(word_terms) | surnames)
    (OUT / "stop_terms.json").write_text(json.dumps({"word_terms": sorted(set(word_terms)), "surnames": sorted(surnames), "char_stop_grams": sorted(set(char_terms)), "all_text_terms": stop_terms}, indent=2, ensure_ascii=False))
    print(f"stop terms: {len(stop_terms)} text terms, {len(set(char_terms))} char grams")
    ablated_texts, _ = ablate_texts(data["texts"], stop_terms)
    (OUT / "ablated_texts.json").write_text(json.dumps({"n_changed": int(sum(1 for a, b in zip(data['texts'], ablated_texts) if a != b))}))
    probs, results = {}, {}
    # Ablated word12
    vec = word_vec((1, 2))
    Xtr = vec.fit_transform([ablated_texts[i] for i in tr]); Xva = vec.transform([ablated_texts[i] for i in va]); Xte = vec.transform([ablated_texts[i] for i in te])
    tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
    key = "CLEAN__word12_ablated"
    probs[key + "__val"], probs[key + "__test"] = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    results[key] = {**tune, "test_macro_f1": macro_f1(y[te], (probs[key + "__test"] >= 0.5).astype(int)), "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    print(f"ablated word12: C={tune['C']} val={results[key]['val_macro_f1']:.4f} test={results[key]['test_macro_f1']:.4f} (was C={res_word['C']} test={res_word['test_macro_f1']:.4f})")
    # Ablated char (text ablation + tagged gram stop_words)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200_000, sublinear_tf=True, stop_words=sorted(set(char_terms)))
    Xtr = vec.fit_transform([ablated_texts[i] for i in tr]); Xva = vec.transform([ablated_texts[i] for i in va]); Xte = vec.transform([ablated_texts[i] for i in te])
    tune, lr = tune_lr_grid(Xtr, y[tr], Xva, y[va], [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
    key = "CLEAN__char_ablated"
    probs[key + "__val"], probs[key + "__test"] = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    results[key] = {**tune, "test_macro_f1": macro_f1(y[te], (probs[key + "__test"] >= 0.5).astype(int)), "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    print(f"ablated char: C={tune['C']} val={results[key]['val_macro_f1']:.4f} test={results[key]['test_macro_f1']:.4f} (was C={res_char['C']} test={res_char['test_macro_f1']:.4f})")
    probs["CLEAN__train_idx"], probs["CLEAN__val_idx"], probs["CLEAN__test_idx"] = tr, va, te
    np.savez(OUT / "probs_ablated.npz", **probs)
    (OUT / "results_ablated.json").write_text(json.dumps(results, indent=2))
    # Persist ablated texts (only CLEAN-relevant rows are used downstream; save all for simplicity)
    pl.DataFrame({"ID": data["ids"], "TextAblated": ablated_texts}).write_parquet(OUT / "ablated_texts.parquet")
    print("saved top_features.csv, stop_terms.json, probs_ablated.npz, results_ablated.json, ablated_texts.parquet")


if __name__ == "__main__":
    main()
