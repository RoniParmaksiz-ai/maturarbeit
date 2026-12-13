"""Generate diagnostics/round2/REPORT2.md from round-2 artifacts."""

import json
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parent


def load_json(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else {}


def fmt_ci(rec):
    return f"{rec['test_macro_f1']:.3f} [{rec['ci95'][0]:.3f}, {rec['ci95'][1]:.3f}]"


def main() -> None:
    summary = load_json("summary2.json")
    headline = summary.get("headline", {})
    paired = summary.get("paired", {})
    clean = load_json("clean_summary.json")
    funcs = pl.read_csv(OUT / "function_table.csv")
    openings = load_json("function_openings.json")
    results = {}
    for f in OUT.glob("results_*.json"):
        try:
            results.update(json.loads(f.read_text()))
        except Exception:
            pass
    late = load_json("results_late.json").get("late_fusion", {})
    early = summary.get("early_alphas", {})
    curves = pl.read_csv(OUT / "speaker_curves.csv") if (OUT / "speaker_curves.csv").exists() else None
    top = pl.read_csv(OUT / "top_features.csv") if (OUT / "top_features.csv").exists() else None
    L = []
    L.append("# Round 2: clean the data and confirm the best classifier\n")
    L.append("Selection metric throughout: validation macro F1. Test macro F1 with 95% CI from 1,000 bootstrap resamples over test speakers; improvements judged by paired-bootstrap CIs (same resampled speakers). Split/filters exactly as round 1 (`diagnostics/split.json`, `prepared_30k.parquet`); CLEAN only drops rows.\n")
    # A
    L.append("## A. Function codes decoded\n")
    L.append("| code | left | right | speakers | median chars | classification | justification |")
    L.append("|---|---|---|---|---|---|---|")
    for r in funcs.iter_rows(named=True):
        L.append(f"| `{r['Function']}` | {r['n_left']} | {r['n_right']} | {r['n_speakers']} | {r['median_chars']:.0f} | {r['classification']} | {r['justification']} |")
    L.append("\nNo code corresponds to commission rapporteur (that role appears in speech text, not in `Function`). Two openings per code are in the appendix; all five per code are in `function_openings.json`.\n")
    # B
    L.append("## B. CLEAN dataset (drop government + presidency codes)\n")
    L.append(f"Dropped codes: {', '.join(clean.get('drop_codes', []))}. Kept: Mit-M/Mit-F/MIT-M/MIT-F, `*`, empty, B (step A shows ordinary member speeches).\n")
    L.append("| split | full | kept | dropped (L/R) | kept L/R | speakers full→clean |")
    L.append("|---|---|---|---|---|---|")
    for name, e in clean.get("splits", {}).items():
        L.append(f"| {name} | {e['n_full']} | {e['n_clean']} | {e['n_dropped']} ({e['dropped_left']}/{e['dropped_right']}) | {e['kept_left']}/{e['kept_right']} | {e['speakers_full']}→{e['speakers_clean']} |")
    L.append("\nNo split loses a whole class. Total dropped 2,261/30,000 (7.5%).\n")
    # C main table
    L.append("## C. Tuned baselines (FULL vs CLEAN)\n")
    L.append("C grids extended ×3.16 while the optimum was at an edge; all chosen C below are interior (see `results_*.json` traces).\n")
    L.append("| model | cond | chosen C | val F1 | test F1 [CI] | speaker acc |")
    L.append("|---|---|---|---|---|---|")
    labelmap = {"word12": "TF-IDF word(1,2)", "word13": "TF-IDF word(1,3)", "char": "TF-IDF char_wb(3,5)", "wordchar": "TF-IDF word+char", "emb": "Embeddings LR"}
    for cond in ("FULL", "CLEAN"):
        for model in ("word12", "word13", "char", "wordchar", "emb"):
            key = f"{cond}__{model}"
            rec = headline.get(key)
            res = results.get(key, {})
            if rec:
                L.append(f"| {labelmap[model]} | {cond} | {res.get('C', '?')} | {res.get('val_macro_f1', float('nan')):.3f} | {fmt_ci(rec)} | {rec['speaker_level_accuracy']:.3f} |")
    L.append("")
    # D
    L.append("## D. Leakage check (best word = word12, best char = char, on CLEAN)\n")
    abl_w = results.get("CLEAN__word12_ablated", {}); abl_c = results.get("CLEAN__char_ablated", {})
    L.append(f"Ablated word12: val {abl_w.get('val_macro_f1', float('nan')):.3f}, test {abl_w.get('test_macro_f1', float('nan')):.3f} (non-ablated C): test {results.get('CLEAN__word12', {}).get('test_macro_f1', float('nan')):.3f}; paired diff {paired.get('ablated_word12_minus_word12', {}).get('diff', float('nan')):+.3f} CI {paired.get('ablated_word12_minus_word12', {}).get('ci95')}.")
    L.append(f"Ablated char: val {abl_c.get('val_macro_f1', float('nan')):.3f}, test {abl_c.get('test_macro_f1', float('nan')):.3f} (non-ablated: {results.get('CLEAN__char', {}).get('test_macro_f1', float('nan')):.3f}); paired diff {paired.get('ablated_char_minus_char', {}).get('diff', float('nan')):+.3f} CI {paired.get('ablated_char_minus_char', {}).get('ci95')}.")
    L.append("Ablation = all non-substantive tagged top features + all 629 member surnames (from `member_party_history_2000_2025_de.parquet`; the cleaned parquet has no speaker-name columns) removed from the text. Caveat: sklearn ignores `stop_words` for char_wb, so the char ablation is applied at text level only (parent words removed).\n")
    if top is not None:
        for model in ("word12", "char"):
            for cls in ("right", "left"):
                sub = top.filter((pl.col("model") == model) & (pl.col("class") == cls)).sort("rank")
                items = ", ".join(f"{r['feature']} ({r['coef']:+.1f}; {r['tag']})" for r in sub.iter_rows(named=True))
                L.append(f"**{model} top {cls}:** {items}\n")
    # E
    L.append("## E. Fusion on CLEAN (vs ablated TF-IDF)\n")
    ref = headline.get("CLEAN__word12_ablated", {})
    L.append(f"Ablated TF-IDF (word12) test F1 {ref.get('test_macro_f1', float('nan')):.3f}.")
    if late:
        pdiff = paired.get("latefusion_minus_ablated_word12", {})
        L.append(f"Late fusion w={late.get('w')} (tfidf weight): val {late.get('val_macro_f1', 0):.3f}, test {late.get('test_macro_f1', 0):.3f}; paired diff vs ablated TF-IDF {pdiff.get('diff', float('nan')):+.3f} CI {pdiff.get('ci95')} → {'improvement' if pdiff.get('excludes_zero') else 'no improvement (CI includes 0)'}.")
    for tag, rec in sorted(early.items()):
        pdiff = paired.get("earlyfusion_minus_ablated_word12", {}) if tag == max(early, key=lambda t: early[t]['val_macro_f1']) else {}
        extra = f"; paired diff vs ablated {pdiff.get('diff', float('nan')):+.3f} CI {pdiff.get('ci95')} → {'improvement' if pdiff.get('excludes_zero') else 'no improvement'}" if pdiff else ""
        L.append(f"Early fusion alpha={rec.get('alpha')} C={rec.get('C')}: val {rec.get('val_macro_f1', 0):.3f}, test {rec.get('test_macro_f1', 0):.3f}{extra}.")
    # F
    L.append("\n## F. Speaker-level curves (CLEAN)\n")
    if curves is not None:
        piv = curves.pivot(on="k", index="model", values="speaker_accuracy")
        cols = [c for c in ("1", "5", "10", "25", "all") if c in piv.columns]
        L.append("| model | " + " | ".join(f"k={c}" for c in cols) + " |")
        L.append("|---|" + "|".join("---" for _ in cols) + "|")
        for r in piv.iter_rows(named=True):
            L.append(f"| {r['model']} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    for name in ("CLEAN__word12_ablated", "CLEAN__emb"):
        rec = headline.get(name, {})
        L.append(f"{name}: speaker-level accuracy {rec.get('speaker_level_accuracy', float('nan')):.3f} CI {rec.get('speaker_acc_ci95')}.")
    bf = summary.get("best_fusion_by_val")
    if bf:
        key = "CLEAN__latefusion" if bf == "late" else "CLEAN__earlyfusion"
        rec = headline.get(key, {})
        L.append(f"Best fusion ({bf}): speaker-level accuracy {rec.get('speaker_level_accuracy', float('nan')):.3f} CI {rec.get('speaker_acc_ci95')}.")
    emb = headline.get("CLEAN__emb", {})
    abl = headline.get("CLEAN__word12_ablated", {})
    late_pd = paired.get("latefusion_minus_ablated_word12", {})
    early_pd = paired.get("earlyfusion_minus_ablated_word12", {})
    fusion_help = bool(late_pd.get("excludes_zero") and late_pd.get("diff", 0) > 0) or bool(early_pd.get("excludes_zero") and early_pd.get("diff", 0) > 0)
    L.append("\n## Bottom line\n")
    L.append(f"- Honest speech-level macro F1 with the frozen embedder (embeddings LR, CLEAN): **{emb.get('test_macro_f1', float('nan')):.3f}**.")
    L.append(f"- Honest speech-level macro F1 with the best text model (ablated TF-IDF word, CLEAN): **{abl.get('test_macro_f1', float('nan')):.3f}** (non-ablated best TF-IDF on CLEAN: {headline.get('CLEAN__wordchar', {}).get('test_macro_f1', float('nan')):.3f}).")
    L.append(f"- Fusion helps: **{'yes' if fusion_help else 'no'}** (late diff {late_pd.get('diff', float('nan')):+.3f} CI {late_pd.get('ci95')}; early diff {early_pd.get('diff', float('nan')):+.3f} CI {early_pd.get('ci95')}).")
    L.append(f"- Speaker-level accuracy (ablated TF-IDF, mean P(right) per speaker): **{abl.get('speaker_level_accuracy', float('nan')):.3f}**.")
    L.append("- Recommended production setup: TF-IDF (word 1–2 grams, or word+char) logistic regression on scrubbed speeches with government/presidency (`Function`) speeches removed, evaluated speaker-grouped; drop the frozen-embedder features (or use them only as a minor late-fusion component).")
    L.append("\n## Appendix — Function openings (2 per code, 200 chars; all 5 in `function_openings.json`)\n")
    for code, texts in openings.items():
        shown = " / ".join(repr(t[:140]) for t in texts[:2])
        L.append(f"- `{code}`: {shown}")
    L.append("\n## Reproduction\n")
    L.append("```fish")
    L.append("uv run python diagnostics/round2/decode_function.py")
    L.append("uv run python diagnostics/round2/build_clean.py")
    L.append("uv run python diagnostics/round2/run_tuned.py --model emb")
    L.append("uv run python diagnostics/round2/run_tuned.py --model word12")
    L.append("uv run python diagnostics/round2/run_tuned.py --model word13")
    L.append("uv run python diagnostics/round2/run_tuned.py --model char")
    L.append("uv run python diagnostics/round2/run_tuned.py --model wordchar")
    L.append("uv run python diagnostics/round2/leakage.py")
    L.append("uv run python diagnostics/round2/fusion.py")
    L.append("uv run python diagnostics/round2/fusion.py --alpha 0.1")
    L.append("uv run python diagnostics/round2/fusion.py --alpha 0.3")
    L.append("uv run python diagnostics/round2/fusion.py --alpha 1")
    L.append("uv run python diagnostics/round2/fusion.py --alpha 3")
    L.append("uv run python diagnostics/round2/speaker_final.py")
    L.append("uv run python diagnostics/round2/make_report.py")
    L.append("```")
    (OUT / "REPORT2.md").write_text("\n".join(L) + "\n")
    print("wrote REPORT2.md")


if __name__ == "__main__":
    main()
