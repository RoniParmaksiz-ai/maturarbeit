"""Round 3 step D: middle-party placement with the best TF-IDF config from C.

Best config = wordchar v3A (val-best, C from results_benchmark.json), trained
on CLEAN left/right train+val. Scores FDP/CVP(+M-E,CVPO)/BDP/GLP/EVP member
speeches from the cleaned file (same Function filter, scrub v3 A); speakers
fetched by ID (cached) and checked disjoint from training speakers.
Left/right scores are 5-fold speaker-grouped cross-fitted (out-of-sample).
Score = log-odds of P(right); CIs by bootstrap over speakers.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from common3 import DROP_CODES, OUT, clean_indices, load_all, period_of
from run_tuned import char_vec, word_vec
from scrub_v3 import build_patterns, load_lexicon_data, scrub_text
from speaker_lookup import load_or_fetch_speakers

MIDDLE_GROUPS = {
    "FDP": {"FDP", "FDP-Liberale"},
    "CVP": {"CVP", "CVPO", "M-E"},
    "BDP": {"BDP"},
    "GLP": {"glp", "GLiZ"},
    "EVP": {"EVP"},
}
LR_GROUPS = {
    "SP": {"SP"},
    "GPS": {"GPS", "GRÜNE", "GB", "BastA", "Al", "AL"},
    "SVP": {"SVP"},
    "EDU": {"EDU"}, "Lega": {"Lega"}, "SD": {"SD"},
}


def fit_wordchar(texts_tr, ytr, C):
    vw, vc = word_vec((1, 2)), char_vec()
    Xtr = sparse.hstack([vw.fit_transform(texts_tr), vc.fit_transform(texts_tr)])
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=C).fit(Xtr, ytr)
    return (vw, vc, lr)


def predict_p(model, texts):
    vw, vc, lr = model
    X = sparse.hstack([vw.transform(texts), vc.transform(texts)])
    return lr.predict_proba(X)[:, 1]


def logodds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def boot_ci(values_by_speaker, rng, n_boot=1000):
    uniq = list(values_by_speaker.keys())
    means = np.array([np.mean(values_by_speaker[s]) for s in uniq])
    boots = []
    all_vals = values_by_speaker
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        boots.append(float(np.mean(np.concatenate([all_vals[s] for s in sampled]))))
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data = load_all(); y = data["y"]
    res = json.loads((OUT / "results_benchmark.json").read_text())
    C = res["wordchar"]["C"]
    print(f"best config wordchar C={C}", flush=True)
    idx = clean_indices(data)
    trainval = np.concatenate([idx["train_idx"], idx["val_idx"]])
    model = fit_wordchar([data["text_a"][i] for i in trainval], y[trainval], C)
    train_speakers = set(data["speakers"][trainval].tolist())
    # --- middle speeches from cleaned file ---
    cleaned = pl.read_parquet(root / "parlament_data/all_transcripts_de_cleaned.parquet", columns=["ID", "Text", "Function", "MemberPartyAbbreviation", "MeetingDate"])
    abbr_to_group = {a: g for g, aa in MIDDLE_GROUPS.items() for a in aa}
    mid = cleaned.filter(
        pl.col("MemberPartyAbbreviation").is_in(list(abbr_to_group))
        & ~pl.col("Function").fill_null("").is_in(list(DROP_CODES))
        & pl.col("Text").is_not_null() & (pl.col("Text").str.strip_chars() != "")
    )
    print(f"middle candidate rows (Function-filtered): {mid.height}", flush=True)
    print(mid.group_by("MemberPartyAbbreviation").len().sort("MemberPartyAbbreviation"))
    cache = OUT / "middle_speakers.parquet"
    spk_map = load_or_fetch_speakers(mid.get_column("ID").to_list(), cache)
    mid = mid.with_columns(
        pl.col("ID").replace_strict(spk_map, default=None, return_dtype=pl.Int64).alias("PersonNumber"),
        pl.col("MemberPartyAbbreviation").replace_strict(abbr_to_group, default=None, return_dtype=pl.String).alias("party_group"),
    ).drop_nulls(subset=["PersonNumber"])
    overlap = mid.filter(pl.col("PersonNumber").is_in(list(train_speakers)))
    print(f"middle rows whose speaker appears in LR train+val: {overlap.height} (dropped)")
    mid = mid.filter(~pl.col("PersonNumber").is_in(list(train_speakers)))
    full_names, _ = load_lexicon_data(); patterns = build_patterns(full_names)
    print(f"scrubbing {mid.height} middle texts ...", flush=True)
    mid_texts = [scrub_text(t, patterns)[0] for t in mid.get_column("Text").to_list()]
    p_mid = predict_p(model, mid_texts)
    year = mid.get_column("MeetingDate").str.slice(0, 4).cast(pl.Int64).to_numpy()
    mid_out = pl.DataFrame({"ID": mid.get_column("ID"), "party_group": mid.get_column("party_group"), "party_abbr": mid.get_column("MemberPartyAbbreviation"), "PersonNumber": mid.get_column("PersonNumber"), "MeetingDate": mid.get_column("MeetingDate"), "period": [period_of(int(v)) for v in year], "p_right": p_mid, "logodds": logodds(p_mid)})
    mid_out.write_parquet(OUT / "middle_scores.parquet")
    # --- cross-fitted left/right scores ---
    clean_all = np.concatenate([idx["train_idx"], idx["val_idx"], idx["test_idx"]])
    # use original CLEAN row order (split order concatenated is not required; use sorted unique)
    clean_all = np.sort(clean_all)
    y_c = y[clean_all]; spk_c = data["speakers"][clean_all]
    p_cf = np.zeros(len(clean_all))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (tri, tei) in enumerate(cv.split(np.zeros(len(clean_all)), y_c, spk_c)):
        m = fit_wordchar([data["text_a"][i] for i in clean_all[tri]], y_c[tri], C)
        p_cf[tei] = predict_p(m, [data["text_a"][i] for i in clean_all[tei]])
        print(f"crossfit fold {fold+1}/5 done", flush=True)
    dfc = data["df"].slice(0, 0)  # placeholder for schema parity
    party_abbr = data["df"].get_column("party").to_list()
    lr_groups = {**LR_GROUPS, **MIDDLE_GROUPS}
    abbr_to_lr = {a: g for g, aa in LR_GROUPS.items() for a in aa}
    lr_out = pl.DataFrame({
        "ID": data["ids"][clean_all],
        "party_group": [abbr_to_lr.get(party_abbr[i], "other") for i in clean_all],
        "party_abbr": [party_abbr[i] for i in clean_all],
        "PersonNumber": spk_c,
        "MeetingDate": [data["meeting_date"][i] for i in clean_all],
        "period": data["period"][clean_all],
        "p_right": p_cf, "logodds": logodds(p_cf),
    })
    lr_out.write_parquet(OUT / "crossfitted_lr_scores.parquet")
    # --- summaries ---
    rng = np.random.default_rng(20261212)
    def summarize(frame, group_col="party_group"):
        out = {}
        for g in sorted(frame.get_column(group_col).unique().to_list()):
            sub = frame.filter(pl.col(group_col) == g)
            by_spk = {}
            for s, v in zip(sub.get_column("PersonNumber").to_list(), sub.get_column("logodds").to_list()):
                by_spk.setdefault(s, []).append(v)
            out[g] = {"n": sub.height, "n_speakers": len(by_spk), "mean_logodds": float(np.mean(sub.get_column("logodds").to_numpy())), "ci95": boot_ci(by_spk, rng)}
        return out
    both = pl.concat([lr_out.select(["ID", "party_group", "party_abbr", "PersonNumber", "MeetingDate", "period", "p_right", "logodds"]), mid_out.select(["ID", "party_group", "party_abbr", "PersonNumber", "MeetingDate", "period", "p_right", "logodds"])])
    per_party = summarize(both)
    # per-period for SP, GPS, GLP, Mitte(CVP+BDP), FDP, SVP
    fig2_groups = {"SP": ["SP"], "GPS": ["GPS"], "GLP": ["GLP"], "Mitte": ["CVP", "BDP"], "FDP": ["FDP"], "SVP": ["SVP"]}
    per_period = {}
    for gname, members in fig2_groups.items():
        sub = both.filter(pl.col("party_group").is_in(members))
        per_period[gname] = {}
        for per in sorted(sub.get_column("period").unique().to_list()):
            ss = sub.filter(pl.col("period") == per)
            by_spk = {}
            for s, v in zip(ss.get_column("PersonNumber").to_list(), ss.get_column("logodds").to_list()):
                by_spk.setdefault(s, []).append(v)
            per_period[gname][per] = {"n": ss.height, "mean_logodds": float(np.mean(ss.get_column("logodds").to_numpy())), "ci95": boot_ci(by_spk, rng) if len(by_spk) > 1 else None}
    summary = {"per_party": per_party, "per_period_fig2": per_period, "n_middle_scored": int(mid_out.height), "n_middle_speaker_overlap_dropped": int(overlap.height), "C": C}
    (OUT / "middle_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(per_party, indent=2))
    for g, pp in per_period.items():
        print(g, {k: round(v['mean_logodds'], 2) for k, v in pp.items()})


if __name__ == "__main__":
    main()
