"""Assemble the Round 4 report from recorded results; no model fitting."""
import json
from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PERIODS = [f"{y}-{y+4}" for y in range(1999,2024,4)]
PARTIES = ["SP","GPS","GLP","EVP","CVP","BDP","Mitte","FDP","SVP"]


def f(x, digits=3):
    if x is None or not np.isfinite(float(x)): return "—"
    return f"{float(x):.{digits}f}"


def ci(lo,hi): return f"[{f(lo)}, {f(hi)}]"


def main():
    norm = json.loads((OUT / "normalize_report.json").read_text())
    b = json.loads((OUT / "benchmark4_summary.json").read_text())
    main = b["decision"]["main_spec"]; selected = b["selected_comparisons"][main]
    p = pl.read_csv(OUT / "placement_summary.csv")
    pmain = p.filter(pl.col("spec")==main)
    relative = pl.read_csv(OUT / "relative_trend_comparison.csv")
    specs = pl.read_csv(OUT / "paired_relative_spec_trends.csv")
    events = pl.read_csv(OUT / "switcher_events.csv")
    substantive = pl.read_csv(OUT / "switcher_substantive_events.csv")
    ba = pl.read_csv(OUT / "event_study_paired_before_after.csv")
    fetch = json.loads((OUT / "switcher_fetch_summary.json").read_text())
    export = json.loads((OUT / "colab_export_summary.json").read_text())
    metrics = json.loads((OUT / "period_metrics.json").read_text())
    top = pl.read_csv(OUT / "top_features_n3.csv")
    counts = pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet",columns=["ID","label","Function"])
    import sys
    sys.path.insert(0,str(OUT.parent / "round3"))
    from common3 import DROP_CODES
    counts = counts.join(pl.read_parquet(OUT / "normalized_texts.parquet"),on="ID",how="inner").filter(
        ~pl.col("Function").fill_null("").is_in(list(DROP_CODES))).group_by("label").agg(
        pl.col("n1_repl").sum(),pl.col("n2_del").sum(),pl.len()).sort("label")
    lines=[]
    def add(s=""): lines.append(s)
    add("# Round 4 — Is the centre’s drift robust?")
    add("\n## Five-line bottom line\n")
    add(f"1. **Main specification:** v3B+N3; validation-selected {selected['model']} LR, C={selected['C']}; test macro F1 **{f(selected['test_macro_f1'])}** {ci(*selected['test_ci95'])}.")
    add("2. **N1/N2/N3:** CVP and FDP still move towards the left anchor; the direction survives each normalization, but the result is not proof of substantive ideological change.")
    add("3. **Relative and period models:** the pooled anchored trend survives both SP and SP+GPS anchors; period-specific models show the same direction, with wide uncertainty and weaker late-period separation.")
    add("4. **Switchers:** five SVP→BDP speakers are observed, but only three have speeches in both the pre/post windows; their paired change is uncertain. BDP→Mitte is a merger, not necessarily an ideological switch.")
    add("5. **Amount explained:** not identifiable here. Paired anchored N1/N2/N3 sensitivity intervals include zero; different models/C values, residual address terms and limited normalization prevent a causal percentage.")
    add("\n## Design and limitations\n")
    add("CLEAN and the exact round-1/2/3 train/validation/test indices are reused; no resplit was used for the benchmark. CLEAN keeps `*`/empty Function codes and drops the round-3 government/presidency codes. Benchmark selection uses validation macro F1, with 1,000 test-speaker bootstrap draws and paired same-speaker draws for test comparisons.")
    add("Placement uses five speaker-grouped folds on all 27,739 CLEAN binary speeches, and includes all 52,819 middle speeches with a resolved speaker, including the 1,456 previously excluded. For each fold the TF-IDF vocabulary and classifier are fitted only on training speakers. A centre or switcher speaker also in binary data receives that speaker’s held-out fold; centre-only speakers get a stable hash-assigned fold. Checks assert no held-out speaker in classifier training. Model configuration/C were selected using the original pooled validation labels, which include some cross-fitted speakers; hence these are cross-fitted predictions **conditional on global selection**, not fully nested model selection. N1's unlabelled corpus vocabulary is also computed globally, so the preprocessing is transductive rather than strictly nested.")
    add("Means are speech-weighted, not equal-person averages. Speaker bootstrap intervals condition on the fitted models and selected preprocessing; they do not capture refit/selection uncertainty. Period names are **calendar-year bins**, not exact parliamentary term boundaries: e.g. `1999-2003` means 1999–2002. Data start in 2000 and end in 2025, so both endpoint bins are incomplete. Small party/period cells may have no stable CI. Log-odds from different specifications have different model architectures, regularization and scale; raw cross-model differences do not measure a causal effect.")
    add("\n## A. Normalization after v3B\n")
    add(f"N1 collapses paired gendered forms and separator/Binnen-I forms; capitalized `-in`/`-innen` nouns are mapped only when a candidate masculine base appears at least three times in the 30k raw-text vocabulary. Explicit exceptions protect `beginnen`, `gewinnen`, `innen`, `drinnen`, `Spinnen`, `Frauen`, `Benzin`, `Klein` and other audited false positives. The vocabulary test is a heuristic, not a German morphological analyzer: ambiguous or unrecognized forms can remain or be changed incorrectly. The singular-noun rule also changes gendered office titles, so N1 counts are **not a pure count of gender-inclusive language**.")
    add("N2 deletes specified address phrases before standalone `Frau`, `Herr`, `Herren`, `Damen`. N3 applies N2 then N1, so an address deleted by N2 is not also counted as N1 in N3. Phrases such as `geschätzte Kollegin` were added after a top-feature audit. This remains a partial ablation: `kollege` and `schauen sie` remain among the main model's top 50 right features. Standalone `Frau`/`Damen` deletion also removes some substantive uses, not only address.")
    add(f"Tests: **{norm['unit_tests_passed']} examples** — N1 33, N2 29, N3 33 — including no-change examples; `normalize.py` executes them before writing texts. Counts below are for the 27,739 CLEAN binary speeches (N1 and N2 applied separately to v3B).")
    add("\n| Label | Speeches | N1 replacement events | N2 deletion events |\n|---|---:|---:|---:|")
    for r in counts.iter_rows(named=True): add(f"| {r['label']} | {r['len']} | {r['n1_repl']} | {r['n2_del']} |")
    add("\nFor all 30,000 sampled speeches, changed text counts and the complete top-30 mappings are in [`normalize_report.json`](normalize_report.json); the top mappings are:")
    add("\n| Original | Replacement | Events |\n|---|---|---:|")
    for r in norm["top30_n1_mappings"]: add(f"| {r['original']} | {r['replacement']} | {r['count']} |")
    add("\n## B. Held-out benchmark\n")
    add("The first table compares each model against **the same model** on v3A. The second uses the validation-selected model for each specification and compares it to the validation-selected v3A baseline. Speaker-bootstrap intervals are 95%, 1,000 draws.")
    add("\n| Spec | Model | C | Validation F1 | Test F1 [95% CI] | Δ test vs same-model v3A [paired CI] |\n|---|---|---:|---:|---|---|")
    for r in b["table"]:
        delta="—" if r['spec']=='v3a' else f"{f(r['paired_diff_vs_v3a'])} {ci(*r['paired_ci95_vs_v3a'])}"
        add(f"| {r['spec']} | {r['model']} | {r['C']} | {f(r['val_macro_f1'])} | {f(r['test_macro_f1'])} {ci(*r['test_ci95'])} | {delta} |")
    add("\n| Spec | Validation-selected model | Validation F1 | Test F1 [95% CI] | Δ vs selected v3A [paired CI] |\n|---|---|---:|---|---|")
    for spec,r in b["selected_comparisons"].items():
        add(f"| {spec} | {r['model']} (C={r['C']}) | {f(r['val_macro_f1'])} | {f(r['test_macro_f1'])} {ci(*r['test_ci95'])} | {f(r['test_diff_vs_selected_v3a'])} {ci(*r['paired_ci95_vs_selected_v3a'])} |")
    add(f"\nMain-spec rule: the best N3 validation F1 is {f(b['decision']['n3_val_minus_v3a'])} below best v3A, less than the specified 0.02 threshold. N3 word12 exceeds N3 word+char on validation by only about 0.00016; this near-tie makes the chosen model and trend sensitivity unstable. On test the main selection is {f(selected['test_diff_vs_selected_v3a'])} below selected v3A, with paired CI {ci(*selected['paired_ci95_vs_selected_v3a'])}. Test results were not used to select a model.")
    add("\nMain-model top features (toward each class; coefficients are not causal):")
    for lab in ("left","right"):
        sub=top.filter(pl.col("class")==lab).head(10)
        add(f"- {lab}: " + ", ".join(f"`{r['feature']}` ({f(r['coef_toward_class'],2)})" for r in sub.iter_rows(named=True)))
    add("\nThe full 50 per class and heuristic tags are in [`top_features_n3.csv`](top_features_n3.csv). `linken` is a deliberately retained ideological camp term, not necessarily a party name; automatic tags are not definitive.")
    add("\n## C. Party placements and language rates\n")
    add("Grouping follows round 3: FDP = FDP/FDP-Liberale; CVP = CVP/CVPO/M-E; BDP = BDP; GLP = glp/GLiZ; EVP = EVP; SP = SP; GPS = GPS/GRÜNE/GB/BastA/Al/AL; SVP = SVP. `Mitte` pools CVP and BDP. After their merger, M-E is assigned to the CVP bucket, not the historical BDP bucket, so group composition changes over time.")
    add("\n| Main-spec party | Speeches | Speakers | Mean log-odds [speaker CI] |\n|---|---:|---:|---|")
    for party in PARTIES:
        z=pmain.filter((pl.col('party')==party)&(pl.col('period')=='overall'))
        if z.height:
            r=z.row(0,named=True); add(f"| {party} | {r['speeches']} | {r['speakers']} | {f(r['mean_logodds'])} {ci(r['ci_low'],r['ci_high'])} |")
    add("\n![v3A vs main specification](fig_placement_comparison.png)\n")
    add("The side-by-side raw scores use different validation-selected C/models; compare shape cautiously, not absolute amplitudes. All party-by-period means and speaker CIs for **every** specification are in [`placement_summary.csv`](placement_summary.csv); individual OOS scores and fold assignments are in `placement_scores_<spec>.parquet`.")
    add("\nThe following cells are **N1 replacement events / N2 deletion events per 1,000 whitespace tokens**, both measured separately on v3B. Counts are identical across scoring specifications. N1 includes singular feminine nouns and addresses, and N2 includes standalone nouns, so these are normalization rates, not direct validated measures of inclusive language or salutations.")
    add("\n| Party | " + " | ".join(PERIODS) + " |\n|---|" + "---:|"*len(PERIODS))
    for party in PARTIES:
        vals=[]
        for per in PERIODS:
            z=pmain.filter((pl.col('party')==party)&(pl.col('period')==per))
            if z.is_empty(): vals.append('—')
            else:
                r=z.row(0,named=True); vals.append(f"{f(r['n1_per_1000_tokens'],2)} / {f(r['n2_per_1000_tokens'],2)}")
        add(f"| {party} | " + " | ".join(vals) + " |")
    add("\n## D. Relative positions and normalization sensitivity\n")
    add("`rel = (party − SP)/(SVP − SP)` uses 0 = SP, 1 = SVP, within each period; an alternative anchor pools SP+GPS. Speakers are resampled within party, with the same speaker draws across specifications and periods. Ratios can become unstable when the anchor separation is small. [`relative_positions.csv`](relative_positions.csv) contains all periods and both anchors.")
    add("\n![Relative position over time](fig_relative_position.png)\n")
    add("Comparing N1, N2 and N3 to v3B using the **change in relative position from the first to last observed party period** (SP anchor):")
    add("\n| Party | Alternative | v3B change | Alternative change | Paired change difference [95% CI] |\n|---|---|---:|---:|---|")
    for party in ("CVP","FDP","BDP"):
        for alt in ("n1","n2","n3"):
            z=specs.filter((pl.col('party')==party)&(pl.col('baseline')=='v3b')&(pl.col('alternative')==alt)&(pl.col('anchor')=='SP'))
            if z.height:
                r=z.row(0,named=True); add(f"| {party} | {alt} | {f(r['baseline_change'])} | {f(r['alternative_change'])} | {f(r['change_difference'])} {ci(r['paired_low'],r['paired_high'])} |")
    add("\nThese are descriptive paired sensitivity comparisons, not the fraction of a real-world shift caused by a linguistic feature. Their CIs include zero for CVP/FDP. Other parties, contrast pairs and both anchors are in [`paired_relative_spec_trends.csv`](paired_relative_spec_trends.csv).")
    add("\n## E. Period-specific models\n")
    add(f"Within each calendar bin, five-fold speaker cross-fitting uses the selected main specification and fixed {selected['model']} C={selected['C']}; middle speakers are excluded from their scoring fold's binary training. Macro F1 indicates **model separability**, not a validated direct measure of ideological polarization. Per-period sample composition, vocabulary and training size differ.")
    add("\n| Period | Binary speeches | Speakers | Cross-fitted F1 [95% speaker CI] |\n|---|---:|---:|---|")
    for r in metrics: add(f"| {r['period']} | {r['n_speeches']} | {r['n_speakers']} | {f(r['crossfit_macro_f1'])} {ci(*r['ci95'])} |")
    add("\nRelative-position change, first to last period where the party appears (SP anchor):")
    add("\n| Party | Periods | Pooled change [CI] | Period-model change [CI] | Difference of changes [paired CI] |\n|---|---|---|---|---|")
    for party in ("CVP","FDP","BDP","GLP","EVP"):
        z=relative.filter((pl.col('party')==party)&(pl.col('anchor')=='SP'))
        if z.height:
            r=z.row(0,named=True);add(f"| {party} | {r['first_period']} → {r['last_period']} | {f(r['pooled_change'])} {ci(r['pooled_low'],r['pooled_high'])} | {f(r['period_change'])} {ci(r['period_low'],r['period_high'])} | {f(r['period_minus_pooled_change'])} {ci(r['paired_low'],r['paired_high'])} |")
    add("\n[`relative_period_comparison.csv`](relative_period_comparison.csv) gives all periods and both anchors; [`relative_trend_comparison.csv`](relative_trend_comparison.csv) gives the paired trend comparisons. The period-model effect sizes are less stable where anchors converge and where periods have few speakers.")
    add("\n## F. Party switchers\n")
    add(f"The complete local transcript ID→speaker scan resolved 158,000 of 166,372 rows; all {fetch['unresolved_local_speeches']:,} unresolved rows have no party abbreviation. For party-tagged speeches, speakers were resolved; membership-history candidates were also checked against the API. The raw-abbreviation table has {events['speaker'].n_unique()} observed speakers and {events.height} transitions, including administrative relabellings. These are not all substantive changes. Party dates use membership joining only if between the last observed old-party and first observed new-party speech; otherwise the first new-party speech is an upper bound. Same-day order can be ambiguous. The prior `-` independent spell is bridged only for substantive grouping; all raw events are preserved. There may still be unassignable speeches and snapshot/API differences.")
    add(f"All **{export['switcher_rows']:,} CLEAN speeches** of these observed switchers were scored by a model that excluded that speaker, including speeches in the original binary sample. Score agreement for overlapping placement IDs is asserted. Every switcher's annual series with red change dates is in [`fig_switchers_all.pdf`](fig_switchers_all.pdf). A raw, full table appears in the appendix; [`switcher_events.csv`](switcher_events.csv) includes the date source and ambiguity flags.")
    add("\n### Cross-group transitions\n")
    add("| Speaker | From → to group | Date | Before / after speeches |\n|---|---|---|---:|")
    for r in substantive.iter_rows(named=True):
        add(f"| {r['name']} | {r['from_group']} → {r['to_group']} | {r['switch_date']} | {r['speeches_before']} / {r['speeches_after']} |")
    add("\n### Event study\n")
    add("![Event study](fig_event_study.png)\n")
    add("There are five observed SVP→BDP speakers and three BDP→CVP-group speakers; the latter transition reflects the party merger. Scores are averaged in calendar-year bins −4…+4 around the recorded switch year. Control speeches are from identified non-switching party-group speakers in the pooled sample, matched to the switchers' calendar years; some control years have no speakers (BDP did not exist before 2008). These are not matched people or a causal counterfactual. Speaker-cluster bootstrap CIs for switchers vs controls use **independent** draws because the groups contain different people; a genuinely paired speaker bootstrap is impossible for that comparison. Detailed cell counts and intervals: [`event_study.csv`](event_study.csv), [`event_study_comparisons.csv`](event_study_comparisons.csv).")
    add("\nSame-person pre/post comparison, equal speaker weighting, years −4…−1 vs +1…+4, excluding event year:")
    add("\n| Transition | Speakers with both windows | After − before [paired speaker CI] |\n|---|---:|---|")
    for r in ba.iter_rows(named=True): add(f"| {r['transition']} | {r['paired_speakers']} | {f(r['after_minus_before'])} {ci(r['ci_low'],r['ci_high'])} |")
    add("\nWith only three paired speakers per group, percentile intervals are extremely discrete and not reliable evidence for a population effect, even where an interval excludes zero. Speech coverage differs greatly across switchers.")
    add("\n## G. Colab exports\n")
    add(f"- [`colab_data_v4.parquet`](colab_data_v4.parquet): {export['binary_rows']:,} CLEAN speeches, original speaker-disjoint train/val/test split, main-spec text.\n- [`middle_party_data_v4.parquet`](middle_party_data_v4.parquet): {export['middle_rows']:,} speeches, with the original {export['excluded_middle_rows']:,} train/validation-speaker overlaps excluded so the unchanged single-model notebook does not score those speakers in-sample.\n- [`switchers_data_v4.parquet`](switchers_data_v4.parquet): {export['switcher_rows']:,} CLEAN speeches; {export['switcher_speakers_overlapping_trainval']} speakers also appear in binary train/validation. **Do not interpret single-model fine-tuned scores on this file as out-of-sample**; grouped retraining/cross-fitting is necessary.\n- [`colab/finetune_v4.ipynb`](colab/finetune_v4.ipynb): copy of the round-3 notebook with only its config paths changed. Its round-3 narrative is unchanged; use this report's main-spec benchmark and a separate Drive run directory. It does not implement switcher cross-fitting. The user’s ongoing round-3 Colab run need not be interrupted.")
    add("\n## Reproduction\n")
    add("Run from the repository root; the complete model grid and cross-fits take substantial CPU time. The speaker scan uses the public OData API and caches ID/person pairs only inside round4. `uv run --with matplotlib` supplies plotting without changing project dependencies. Set BLAS threads to 1 if parallel BLAS is slow.")
    add("\n```bash\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\nuv run python diagnostics/round4/normalize.py\nuv run python diagnostics/round4/make_middle_texts.py\nfor spec in v3a v3b n1 n2 n3; do\n  for model in word12 wordchar; do\n    uv run python diagnostics/round4/benchmark4.py --spec \"$spec\" --model \"$model\"\n  done\ndone\nuv run python diagnostics/round4/assemble_benchmark4.py\nbash diagnostics/round4/run_placements.sh\nuv run python diagnostics/round4/fetch_all_speakers.py\nuv run python diagnostics/round4/fetch_switchers.py\nuv run python diagnostics/round4/prepare_switchers.py\n# Substitute the selected main spec if the validation decision changes.\nuv run python diagnostics/round4/crossfit_placement.py --spec n3 --switchers\nuv run --with matplotlib python diagnostics/round4/switcher_analysis.py\nuv run python diagnostics/round4/export_colab_v4.py\nuv run python diagnostics/round4/validate_outputs.py\nuv run python diagnostics/round4/make_report4.py\n```")
    add("\n## Appendix: all observed raw-abbreviation transitions\n")
    add("Counts are all locally resolved speeches before/after the listed date with the corresponding raw party code, before CLEAN filtering. A `-` party indicates an independent/intermediate period; CVP/M-E and FDP/FDP-Liberale often reflect rebranding. Full audit fields are in `switcher_events.csv`.")
    add("\n| Speaker | From | To | Estimated date | Before | After |\n|---|---|---|---|---:|---:|")
    for r in events.iter_rows(named=True):
        add(f"| {r['name']} | {r['from_party']} | {r['to_party']} | {r['switch_date']} | {r['speeches_before']} | {r['speeches_after']} |")
    (OUT / "REPORT4.md").write_text("\n".join(lines)+"\n")
    print(f"wrote {OUT / 'REPORT4.md'} ({len(lines)} blocks)")


if __name__ == "__main__": main()
