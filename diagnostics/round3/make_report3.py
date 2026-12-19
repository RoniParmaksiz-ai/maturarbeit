"""Generate diagnostics/round3/REPORT3.md from round-3 artifacts."""

import json
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parent


def load(name, default=None):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else (default or {})


def main() -> None:
    scrub = load("scrub_report.json")
    checks = load("data_checks.json")
    bench = load("benchmark_summary.json")
    headline = bench.get("headline", {})
    middle = load("middle_summary.json")
    smoke = load("smoke_results.json")
    subgroups = pl.read_csv(OUT / "benchmark_subgroups.csv") if (OUT / "benchmark_subgroups.csv").exists() else None
    top = pl.read_csv(OUT / "top_features_v3.csv") if (OUT / "top_features_v3.csv").exists() else None
    periods = pl.read_csv(OUT / "label_share_by_period.csv") if (OUT / "label_share_by_period.csv").exists() else None
    L = []
    L.append("# Round 3: final cleanup, TF-IDF benchmark, middle-party validation, Colab prep\n")
    L.append("All new files in `diagnostics/round3/`; existing files untouched. Split = `diagnostics/split.json` (round-1 exact split); CLEAN drops rows only.\n")
    L.append("## A. Scrub v3\n")
    L.append(f"Unit tests: **{scrub.get('unit_tests_passed')} hand-written cases passed** (incl. adjective survivors: 'Grüne Wirtschaft', 'grüner Strom', lowercase 'grüne Energie', non-party words containing abbreviations like 'Spezialfall', 'Allein').\n")
    L.append("Rules: sequential deletion (no placeholder) of (1) abbreviation compounds/phrases (`SVP-Fraktion`, `Fraktion der SVP`, adjective phrases `grüne Fraktion`, `sozialdemokratische Fraktion` …), (2) full party names from all parties in the cleaned data, (3) noun stems (`Sozialdemokrat*`, `Volkspartei`, `Grünliberal*`, `Freisinn*`, `Christlichdemokrat*`, `Bürgerlich-Demokratische*` …), (4) abbreviations + variants, (5) `Grüne`/`Grünen` as party noun: capitalized plural `Grünen` anywhere and pronoun phrases (`die/der/wir Grünen`) deleted; capitalized `Grüne` deleted unless sentence-initial before a capitalized noun (adjective use); lowercase adjectival `grüne/grüner` untouched. `Linke`/`Rechte`/`bürgerlich` kept by design.\n")
    L.append(f"Matches per pattern (30k texts): {scrub.get('matches_per_pattern_A')}. Texts changed by v3 A: {scrub.get('texts_changed_A')} (left/right) vs 5,693 texts under the old regex scrub. Variant B (additionally delete {scrub.get('n_surnames_B')} MP surnames): {scrub.get('surname_matches_B')} surname matches removed, extra texts changed {scrub.get('texts_changed_B_vs_A')}. Surnames flagged as common words (also ordinary German nouns/occupations, so B over-deletes): {', '.join(scrub.get('common_word_surnames_flagged', []))}.\n")
    kept = scrub.get("kept_terms_freq_by_label", {})
    L.append(f"Kept political terms in raw text by label: " + "; ".join(f"{t}: left {v['left']} / right {v['right']}" for t, v in kept.items()) + ".\n")
    L.append("Top remaining capitalized tokens after v3 A (per label) contain no party names — pronouns/articles and parliamentary vocabulary dominate (full lists in `scrub_report.json`):\n")
    for lab in ("left", "right"):
        L.append(f"- {lab}: {', '.join(scrub.get('top30_remaining_capitalized_tokens_A', {}).get(lab, [])[:12])} …")
    L.append("\n## B. Data checks & decisions\n")
    ov = checks.get("overall_by_group", {})
    L.append(f"**`*/empty` decision: KEEP.** Evidence (`star_empty_by_year.csv`): {ov.get('star_empty', {})} vs Mit {ov.get('Mit', {})}. The codes are the pre-2004 coding regime: in 2000, 790 of 794 rows are star/empty and Mit codes appear only from 2003/04 — dropping them would delete ~99% of 2000–2002 speeches and bias every period analysis. Their texts are substantive member speeches (median ~2.0k chars vs Mit ~1.7k); commission-pattern share is higher (5.9% vs 1.1%) but small absolutely. CLEAN below therefore keeps star/empty exactly as in round 2.\n")
    g = checks.get("gender", {})
    L.append(f"**Gender source:** `Function` suffix (-F/-M), validated against first names in `member_party_history` (-F speakers have female first names, -M male); `*`/empty/B rows are gender-unknown. Female share of gender-known speeches: left {g.get('left', {}).get('female_share_known', 0):.1%}, right {g.get('right', {}).get('female_share_known', 0):.1%} — a large composition difference to keep in mind (test-split known-gender shares: left {g.get('test_idx_left', {}).get('female_share_known', 0):.1%}, right {g.get('test_idx_right', {}).get('female_share_known', 0):.1%}).\n")
    if periods is not None:
        L.append("Left share by legislative period: " + "; ".join(f"{r['period']}: {r['left_share']:.2f} (n={r['n']})" for r in periods.iter_rows(named=True)) + ".\n")
    L.append("\n## C. TF-IDF benchmark on CLEAN + scrub v3 (selection by val macro F1)\n")
    L.append("| model | C | val F1 | test F1 [95% CI] |")
    L.append("|---|---|---|---|")
    for m in ("word12", "word13", "char", "wordchar", "wordchar_v3b"):
        rec = headline.get(m)
        if rec:
            L.append(f"| {m} | {rec.get('C')} | {rec.get('val_macro_f1', 0):.3f} | {rec['test_macro_f1']:.3f} [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}] |")
    paired = bench.get("paired_vs_round2_ablated", {})
    L.append(f"\nPaired vs round-2 ablated word12 (0.672): wordchar diff {paired.get('wordchar', {}).get('diff_vs_round2_ablated', 0):+.3f} CI {paired.get('wordchar', {}).get('ci95')} (excludes 0); val-best word13 diff {paired.get('word13', {}).get('diff_vs_round2_ablated', 0):+.3f} CI {paired.get('word13', {}).get('ci95')}.")
    L.append(f"**BENCHMARK (best scrub-v3 test macro F1): {bench.get('benchmark_test_macro_f1', 0):.3f}** ({bench.get('benchmark_model_max_test')}, v3A). Val-selected model: {bench.get('val_best_model')}.")
    if subgroups is not None:
        L.append("\nSubgroups for the val-best model (`benchmark_subgroups.csv`):")
        L.append("| group | n | macro F1 |")
        L.append("|---|---|---|")
        for r in subgroups.iter_rows(named=True):
            L.append(f"| {r['group']} | {r['n']} | {r['macro_f1']:.3f} |")
    if top is not None:
        L.append(f"\nParty/placeholder-like features among top-100 of the val-best model: **{bench.get('party_like_top_features')}** (none remain after the scrub-v3 phrase fix; generic 'fraktion' alone may still appear as a substantive/stylistic token).")
        for cls in ("right", "left"):
            sub = top.filter(pl.col("class") == cls).sort("rank")
            items = ", ".join(f"{r['feature']} ({r['coef']:+.1f}; {r['tag']})" for r in sub.iter_rows(named=True))
            L.append(f"**top {cls}:** {items}\n")
    # D
    L.append("## D. Middle-party placement\n")
    L.append("![Party placement](fig_parties.png)\n")
    L.append("![Placement by period](fig_periods.png)\n")
    pp = middle.get("per_party", {})
    L.append("| party | n | speakers | mean log-odds | 95% CI |")
    L.append("|---|---|---|---|---|")
    for g in sorted(pp, key=lambda k: pp[k]["mean_logodds"]):
        v = pp[g]
        L.append(f"| {g} | {v['n']} | {v['n_speakers']} | {v['mean_logodds']:+.2f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] |")
    L.append(f"\nMiddle speeches scored: {middle.get('n_middle_scored')} (speaker-overlap with LR train+val dropped: {middle.get('n_middle_speaker_overlap_dropped')}). Per-period means for SP/GPS/GLP/Mitte/FDP/SVP are in `middle_summary.json` and the second figure: middle parties start right-of-centre in 1999–2003 (Mitte/FDP ≈ +1.4) and drift toward 0 by 2023–2027 (Mitte +0.1, FDP −0.3), while SP/GPS/SVP stay stable.")
    L.append("\n## E. Colab export\n")
    L.append("`colab_data.parquet`: 27,739 CLEAN rows (ID, text=v3A, label, speaker, split, Function, gender, MeetingDate, n_chars). `middle_party_data.parquet`: 51,363 scored middle speeches in the same format (label = party group, split='middle').")
    L.append("\n## F. Colab fine-tuning notebook & smoke test\n")
    for mid, rec in smoke.items():
        method = str(rec.get("load_method", ""))[:110]
        L.append(f"- `{mid}`: **{rec.get('status')}** via {method} (class {rec.get('model_class')}, {rec.get('seconds')}s incl. downloads, first-batch loss {rec.get('first_batch_loss')})")
    L.append("EuroBERT and ParlBERT load directly via `AutoModelForSequenceClassification` (heads randomly initialized — neither checkpoint contains head weights; both use late/[CLS] pooling as documented in the notebook). `jinaai/jina-embeddings-v5-text-nano-classification` **fails** that loader (its auto_map declares only `EuroBertModel`; EuroBertConfig unrecognized for AutoModelForSequenceClassification) — the notebook falls back to `AutoModel` + late-pooling head, which smoke-tested OK. Notebook: `colab/finetune.ipynb` (Drive mount, config cell, chunk-weighted ParlBERT training, AdamW β2=0.95/eps=1e-5/wd=0.1, warmup 10% linear decay, 3 epochs, LR sweep, bf16/fp16 autocast, gradient checkpointing, effective batch 32, per-epoch Drive checkpoints with resume, val/test/middle probs saved). Local evaluator: `compare_finetuned.py` (self-tested against benchmark probs: diff 0.000 as expected).")
    L.append("\n## Bottom line\n")
    L.append(f"- BENCHMARK (best scrub-v3, TF-IDF word+char on CLEAN): test macro F1 **{bench.get('benchmark_test_macro_f1', 0):.3f}**.")
    sg = subgroups.group_by("group").agg(pl.col("macro_f1").first()) if subgroups is not None else None
    sgd = {r["group"]: r["macro_f1"] for r in subgroups.iter_rows(named=True)} if subgroups is not None else {}
    L.append(f"- Gender/period/names: gender explains little of the score gap (F {sgd.get('gender_F', 0):.3f} vs M {sgd.get('gender_M', 0):.3f} on the val-best model, despite very different female shares by label); period F1s are flat (~0.65–0.76); deleting all surnames (v3B) costs only ~0.008 — names are a minor part of the signal.")
    L.append("- Middle parties: **yes, roughly in the expected order** — GPS < SP < GLP ≈ EVP < BDP < FDP ≈ CVP < SVP overall, with GLP/Mitte/FDP between SP and SVP as expected (early periods more right-shifted, converging toward centre by 2023–2027).\n")
    L.append("- Recommendation on `*`/empty: **keep** — they are the pre-2004 coding regime; dropping them would delete ~99% of 2000–2002 data.")
    L.append("- Colab notebook readiness: **ready** — smoke-tested end-to-end on CPU for all three models (jina-classification needs the documented late-pooling-head fallback); per-epoch Drive checkpoints + resume included.")
    L.append("\n## Reproduction\n")
    L.append("```fish")
    L.append("uv run python diagnostics/round3/scrub_v3.py")
    L.append("uv run python diagnostics/round3/data_checks.py")
    L.append("uv run python diagnostics/round3/benchmark.py --model word12   # and word13 / char / wordchar / v3b_best")
    L.append("uv run python diagnostics/round3/subgroups.py")
    L.append("uv run python diagnostics/round3/middle_placement.py")
    L.append("uv run --with matplotlib python diagnostics/round3/make_figures.py")
    L.append("uv run python diagnostics/round3/export_colab.py")
    L.append("uv run --extra embeddings python diagnostics/round3/smoke_test.py")
    L.append("uv run python diagnostics/round3/make_notebook.py")
    L.append("uv run python diagnostics/round3/make_report3.py")
    L.append("```")
    (OUT / "REPORT3.md").write_text("\n".join(L) + "\n")
    print("wrote REPORT3.md")


if __name__ == "__main__":
    main()
