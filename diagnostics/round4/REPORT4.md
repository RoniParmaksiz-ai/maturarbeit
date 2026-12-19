# Round 4 — Is the centre’s drift robust?

## Five-line bottom line

1. **Main specification:** v3B+N3; validation-selected word12 LR, C=100; test macro F1 **0.658** [0.593, 0.697].
2. **N1/N2/N3:** CVP and FDP still move towards the left anchor; the direction survives each normalization, but the result is not proof of substantive ideological change.
3. **Relative and period models:** the pooled anchored trend survives both SP and SP+GPS anchors; period-specific models show the same direction, with wide uncertainty and weaker late-period separation.
4. **Switchers:** five SVP→BDP speakers are observed, but only three have speeches in both the pre/post windows; their paired change is uncertain. BDP→Mitte is a merger, not necessarily an ideological switch.
5. **Amount explained:** not identifiable here. Paired anchored N1/N2/N3 sensitivity intervals include zero; different models/C values, residual address terms and limited normalization prevent a causal percentage.

## Design and limitations

CLEAN and the exact round-1/2/3 train/validation/test indices are reused; no resplit was used for the benchmark. CLEAN keeps `*`/empty Function codes and drops the round-3 government/presidency codes. Benchmark selection uses validation macro F1, with 1,000 test-speaker bootstrap draws and paired same-speaker draws for test comparisons.
Placement uses five speaker-grouped folds on all 27,739 CLEAN binary speeches, and includes all 52,819 middle speeches with a resolved speaker, including the 1,456 previously excluded. For each fold the TF-IDF vocabulary and classifier are fitted only on training speakers. A centre or switcher speaker also in binary data receives that speaker’s held-out fold; centre-only speakers get a stable hash-assigned fold. Checks assert no held-out speaker in classifier training. Model configuration/C were selected using the original pooled validation labels, which include some cross-fitted speakers; hence these are cross-fitted predictions **conditional on global selection**, not fully nested model selection. N1's unlabelled corpus vocabulary is also computed globally, so the preprocessing is transductive rather than strictly nested.
Means are speech-weighted, not equal-person averages. Speaker bootstrap intervals condition on the fitted models and selected preprocessing; they do not capture refit/selection uncertainty. Period names are **calendar-year bins**, not exact parliamentary term boundaries: e.g. `1999-2003` means 1999–2002. Data start in 2000 and end in 2025, so both endpoint bins are incomplete. Small party/period cells may have no stable CI. Log-odds from different specifications have different model architectures, regularization and scale; raw cross-model differences do not measure a causal effect.

## A. Normalization after v3B

N1 collapses paired gendered forms and separator/Binnen-I forms; capitalized `-in`/`-innen` nouns are mapped only when a candidate masculine base appears at least three times in the 30k raw-text vocabulary. Explicit exceptions protect `beginnen`, `gewinnen`, `innen`, `drinnen`, `Spinnen`, `Frauen`, `Benzin`, `Klein` and other audited false positives. The vocabulary test is a heuristic, not a German morphological analyzer: ambiguous or unrecognized forms can remain or be changed incorrectly. The singular-noun rule also changes gendered office titles, so N1 counts are **not a pure count of gender-inclusive language**.
N2 deletes specified address phrases before standalone `Frau`, `Herr`, `Herren`, `Damen`. N3 applies N2 then N1, so an address deleted by N2 is not also counted as N1 in N3. Phrases such as `geschätzte Kollegin` were added after a top-feature audit. This remains a partial ablation: `kollege` and `schauen sie` remain among the main model's top 50 right features. Standalone `Frau`/`Damen` deletion also removes some substantive uses, not only address.
Tests: **95 examples** — N1 33, N2 29, N3 33 — including no-change examples; `normalize.py` executes them before writing texts. Counts below are for the 27,739 CLEAN binary speeches (N1 and N2 applied separately to v3B).

| Label | Speeches | N1 replacement events | N2 deletion events |
|---|---:|---:|---:|
| left | 14327 | 10573 | 9572 |
| right | 13412 | 5777 | 9002 |

For all 30,000 sampled speeches, changed text counts and the complete top-30 mappings are in [`normalize_report.json`](normalize_report.json); the top mappings are:

| Original | Replacement | Events |
|---|---|---:|
| Bundesrätin | Bundesrat | 2107 |
| Kollegin | Kollege | 1400 |
| Bürgerinnen und Bürger | Bürger | 555 |
| Konsumentinnen und Konsumenten | Konsumenten | 496 |
| Präsidentin | Präsident | 473 |
| Kolleginnen und Kollegen | Kollegen | 445 |
| Schweizerinnen | Schweizer | 396 |
| Bundespräsidentin | Bundespräsident | 369 |
| Patientinnen und Patienten | Patienten | 336 |
| Arbeitnehmerinnen und Arbeitnehmer | Arbeitnehmer | 253 |
| Bürgerinnen | Bürger | 236 |
| Kommissionssprecherin | Kommissionssprecher | 178 |
| Rentnerinnen und Rentner | Rentner | 175 |
| Ausländerinnen und Ausländer | Ausländer | 146 |
| Richterinnen und Richter | Richter | 141 |
| Nationalrätin | Nationalrat | 139 |
| Vorrednerin | Vorredner | 139 |
| Mitarbeiterinnen und Mitarbeiter | Mitarbeiter | 130 |
| Mieterinnen und Mieter | Mieter | 113 |
| Vertreterin | Vertreter | 112 |
| Initiantinnen und Initianten | Initianten | 111 |
| Parlamentarierinnen und Parlamentarier | Parlamentarier | 104 |
| Arbeitnehmerinnen | Arbeitnehmer | 102 |
| Ausländerinnen | Ausländer | 99 |
| Ärztinnen und Ärzte | Ärzte | 97 |
| Stimmbürgerinnen und Stimmbürger | Stimmbürger | 96 |
| Kundinnen und Kunden | Kunden | 96 |
| Bundeskanzlerin | Bundeskanzler | 88 |
| Patientinnen | Patienten | 87 |
| Steuerzahlerinnen und Steuerzahler | Steuerzahler | 86 |

## B. Held-out benchmark

The first table compares each model against **the same model** on v3A. The second uses the validation-selected model for each specification and compares it to the validation-selected v3A baseline. Speaker-bootstrap intervals are 95%, 1,000 draws.

| Spec | Model | C | Validation F1 | Test F1 [95% CI] | Δ test vs same-model v3A [paired CI] |
|---|---|---:|---:|---|---|
| v3a | word12 | 10 | 0.716 | 0.681 [0.622, 0.722] | — |
| v3b | word12 | 30 | 0.710 | 0.672 [0.611, 0.710] | -0.009 [-0.019, -0.001] |
| n1 | word12 | 30 | 0.704 | 0.674 [0.617, 0.709] | -0.007 [-0.021, 0.001] |
| n2 | word12 | 100 | 0.708 | 0.668 [0.607, 0.702] | -0.013 [-0.030, 0.002] |
| n3 | word12 | 100 | 0.701 | 0.658 [0.602, 0.695] | -0.023 [-0.039, -0.011] |
| v3a | wordchar | 100 | 0.718 | 0.689 [0.622, 0.723] | — |
| v3b | wordchar | 30 | 0.710 | 0.686 [0.625, 0.728] | -0.003 [-0.010, 0.005] |
| n1 | wordchar | 3 | 0.707 | 0.683 [0.619, 0.727] | -0.006 [-0.017, 0.006] |
| n2 | wordchar | 3 | 0.703 | 0.676 [0.612, 0.718] | -0.012 [-0.023, -0.004] |
| n3 | wordchar | 3 | 0.700 | 0.666 [0.600, 0.705] | -0.023 [-0.031, -0.016] |

| Spec | Validation-selected model | Validation F1 | Test F1 [95% CI] | Δ vs selected v3A [paired CI] |
|---|---|---:|---|---|
| v3a | wordchar (C=100) | 0.718 | 0.689 [0.623, 0.726] | 0.000 [0.000, 0.000] |
| v3b | wordchar (C=30) | 0.710 | 0.686 [0.623, 0.726] | -0.003 [-0.011, 0.005] |
| n1 | wordchar (C=3) | 0.707 | 0.683 [0.618, 0.726] | -0.006 [-0.017, 0.005] |
| n2 | word12 (C=100) | 0.708 | 0.668 [0.612, 0.703] | -0.021 [-0.035, -0.007] |
| n3 | word12 (C=100) | 0.701 | 0.658 [0.593, 0.697] | -0.030 [-0.046, -0.016] |

Main-spec rule: the best N3 validation F1 is -0.017 below best v3A, less than the specified 0.02 threshold. N3 word12 exceeds N3 word+char on validation by only about 0.00016; this near-tie makes the chosen model and trend sensitivity unstable. On test the main selection is -0.030 below selected v3A, with paired CI [-0.046, -0.016]. Test results were not used to select a model.

Main-model top features (toward each class; coefficients are not causal):
- left: `dementsprechend` (17.95), `deshalb` (15.59), `gewissermassen` (14.43), `menschen` (13.20), `deswegen` (12.40), `sagen` (11.53), `minderheitsantrag` (10.53), `geschichte` (10.15), `machen` (10.02), `bloss` (9.98)
- right: `auffassung` (13.91), `abzulehnen` (13.17), `letztendlich` (12.42), `usw` (12.26), `volk` (11.48), `entsprechend` (11.22), `man` (11.07), `somit` (11.06), `hier` (10.63), `linken` (10.44)

The full 50 per class and heuristic tags are in [`top_features_n3.csv`](top_features_n3.csv). `linken` is a deliberately retained ideological camp term, not necessarily a party name; automatic tags are not definitive.

## C. Party placements and language rates

Grouping follows round 3: FDP = FDP/FDP-Liberale; CVP = CVP/CVPO/M-E; BDP = BDP; GLP = glp/GLiZ; EVP = EVP; SP = SP; GPS = GPS/GRÜNE/GB/BastA/Al/AL; SVP = SVP. `Mitte` pools CVP and BDP. After their merger, M-E is assigned to the CVP bucket, not the historical BDP bucket, so group composition changes over time.

| Main-spec party | Speeches | Speakers | Mean log-odds [speaker CI] |
|---|---:|---:|---|
| SP | 10436 | 103 | -1.320 [-1.556, -1.086] |
| GPS | 3891 | 47 | -2.135 [-2.331, -1.916] |
| GLP | 4202 | 23 | -0.912 [-1.195, -0.616] |
| EVP | 1191 | 9 | -0.667 [-1.245, -0.342] |
| CVP | 23063 | 107 | 0.392 [0.183, 0.635] |
| BDP | 2126 | 14 | -0.043 [-0.532, 0.310] |
| Mitte | 25189 | 118 | 0.355 [0.144, 0.569] |
| FDP | 22237 | 116 | 0.297 [0.024, 0.532] |
| SVP | 13272 | 133 | 1.186 [1.020, 1.358] |

![v3A vs main specification](fig_placement_comparison.png)

The side-by-side raw scores use different validation-selected C/models; compare shape cautiously, not absolute amplitudes. All party-by-period means and speaker CIs for **every** specification are in [`placement_summary.csv`](placement_summary.csv); individual OOS scores and fold assignments are in `placement_scores_<spec>.parquet`.

The following cells are **N1 replacement events / N2 deletion events per 1,000 whitespace tokens**, both measured separately on v3B. Counts are identical across scoring specifications. N1 includes singular feminine nouns and addresses, and N2 includes standalone nouns, so these are normalization rates, not direct validated measures of inclusive language or salutations.

| Party | 1999-2003 | 2003-2007 | 2007-2011 | 2011-2015 | 2015-2019 | 2019-2023 | 2023-2027 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SP | 2.12 / 2.50 | 1.87 / 2.63 | 2.31 / 2.30 | 2.58 / 2.02 | 2.44 / 2.11 | 2.43 / 1.32 | 1.95 / 2.25 |
| GPS | 2.36 / 2.22 | 1.82 / 2.72 | 1.63 / 1.82 | 1.92 / 1.74 | 2.00 / 1.57 | 2.39 / 1.04 | 2.56 / 1.34 |
| GLP | — | 1.10 / 0.76 | 1.10 / 0.90 | 1.33 / 0.81 | 1.05 / 1.12 | 1.23 / 0.89 | 1.56 / 1.13 |
| EVP | 1.36 / 1.53 | 0.95 / 1.24 | 1.43 / 1.36 | 2.69 / 0.89 | 3.15 / 0.64 | 2.28 / 0.94 | 1.25 / 1.48 |
| CVP | 1.16 / 1.91 | 0.83 / 1.61 | 1.18 / 1.54 | 1.37 / 1.19 | 1.26 / 0.99 | 1.61 / 0.84 | 1.59 / 0.91 |
| BDP | — | — | 1.37 / 0.59 | 1.10 / 1.09 | 1.43 / 1.09 | 1.74 / 1.04 | — |
| Mitte | 1.16 / 1.91 | 0.83 / 1.61 | 1.20 / 1.46 | 1.32 / 1.17 | 1.29 / 1.00 | 1.61 / 0.85 | 1.59 / 0.91 |
| FDP | 1.14 / 2.04 | 0.94 / 1.78 | 1.39 / 1.84 | 1.61 / 1.65 | 1.57 / 1.36 | 1.70 / 1.30 | 1.85 / 1.36 |
| SVP | 0.95 / 2.20 | 0.92 / 2.30 | 1.32 / 2.46 | 1.76 / 2.28 | 1.80 / 2.56 | 2.01 / 2.32 | 2.22 / 2.40 |

## D. Relative positions and normalization sensitivity

`rel = (party − SP)/(SVP − SP)` uses 0 = SP, 1 = SVP, within each period; an alternative anchor pools SP+GPS. Speakers are resampled within party, with the same speaker draws across specifications and periods. Ratios can become unstable when the anchor separation is small. [`relative_positions.csv`](relative_positions.csv) contains all periods and both anchors.

![Relative position over time](fig_relative_position.png)

Comparing N1, N2 and N3 to v3B using the **change in relative position from the first to last observed party period** (SP anchor):

| Party | Alternative | v3B change | Alternative change | Paired change difference [95% CI] |
|---|---|---:|---:|---|
| CVP | n1 | -0.436 | -0.444 | -0.008 [-0.067, 0.054] |
| CVP | n2 | -0.436 | -0.502 | -0.066 [-0.221, 0.053] |
| CVP | n3 | -0.436 | -0.501 | -0.065 [-0.246, 0.064] |
| FDP | n1 | -0.368 | -0.408 | -0.039 [-0.089, 0.011] |
| FDP | n2 | -0.368 | -0.450 | -0.081 [-0.217, 0.028] |
| FDP | n3 | -0.368 | -0.442 | -0.074 [-0.222, 0.040] |
| BDP | n1 | 0.031 | 0.051 | 0.020 [-0.023, 0.065] |
| BDP | n2 | 0.031 | 0.008 | -0.023 [-0.099, 0.060] |
| BDP | n3 | 0.031 | 0.048 | 0.017 [-0.040, 0.079] |

These are descriptive paired sensitivity comparisons, not the fraction of a real-world shift caused by a linguistic feature. Their CIs include zero for CVP/FDP. Other parties, contrast pairs and both anchors are in [`paired_relative_spec_trends.csv`](paired_relative_spec_trends.csv).

## E. Period-specific models

Within each calendar bin, five-fold speaker cross-fitting uses the selected main specification and fixed word12 C=100; middle speakers are excluded from their scoring fold's binary training. Macro F1 indicates **model separability**, not a validated direct measure of ideological polarization. Per-period sample composition, vocabulary and training size differ.

| Period | Binary speeches | Speakers | Cross-fitted F1 [95% speaker CI] |
|---|---:|---:|---|
| 1999-2003 | 2609 | 100 | 0.635 [0.593, 0.667] |
| 2003-2007 | 4319 | 126 | 0.642 [0.608, 0.673] |
| 2007-2011 | 4898 | 139 | 0.620 [0.581, 0.650] |
| 2011-2015 | 4722 | 142 | 0.658 [0.629, 0.682] |
| 2015-2019 | 4910 | 138 | 0.643 [0.615, 0.667] |
| 2019-2023 | 4915 | 151 | 0.655 [0.619, 0.685] |
| 2023-2027 | 1366 | 111 | 0.602 [0.562, 0.636] |

Relative-position change, first to last period where the party appears (SP anchor):

| Party | Periods | Pooled change [CI] | Period-model change [CI] | Difference of changes [paired CI] |
|---|---|---|---|---|
| CVP | 1999-2003 → 2023-2027 | -0.501 [-1.012, -0.112] | -1.087 [-2.117, -0.452] | -0.585 [-1.536, -0.007] |
| FDP | 1999-2003 → 2023-2027 | -0.442 [-0.820, -0.122] | -1.196 [-2.246, -0.694] | -0.754 [-1.830, -0.245] |
| BDP | 2007-2011 → 2019-2023 | 0.048 [-0.138, 0.251] | -0.405 [-0.943, 0.179] | -0.453 [-0.874, -0.034] |
| GLP | 2003-2007 → 2023-2027 | -0.630 [—, —] | -1.131 [—, —] | -0.502 [—, —] |
| EVP | 1999-2003 → 2023-2027 | -0.168 [-0.916, 0.459] | -0.358 [-1.736, 0.817] | -0.190 [-1.258, 0.510] |

[`relative_period_comparison.csv`](relative_period_comparison.csv) gives all periods and both anchors; [`relative_trend_comparison.csv`](relative_trend_comparison.csv) gives the paired trend comparisons. The period-model effect sizes are less stable where anchors converge and where periods have few speakers.

## F. Party switchers

The complete local transcript ID→speaker scan resolved 158,000 of 166,372 rows; all 8,372 unresolved rows have no party abbreviation. For party-tagged speeches, speakers were resolved; membership-history candidates were also checked against the API. The raw-abbreviation table has 73 observed speakers and 79 transitions, including administrative relabellings. These are not all substantive changes. Party dates use membership joining only if between the last observed old-party and first observed new-party speech; otherwise the first new-party speech is an upper bound. Same-day order can be ambiguous. The prior `-` independent spell is bridged only for substantive grouping; all raw events are preserved. There may still be unassignable speeches and snapshot/API differences.
All **24,530 CLEAN speeches** of these observed switchers were scored by a model that excluded that speaker, including speeches in the original binary sample. Score agreement for overlapping placement IDs is asserted. Every switcher's annual series with red change dates is in [`fig_switchers_all.pdf`](fig_switchers_all.pdf). A raw, full table appears in the appendix; [`switcher_events.csv`](switcher_events.csv) includes the date source and ambiguity flags.

### Cross-group transitions

| Speaker | From → to group | Date | Before / after speeches |
|---|---|---|---:|
| Christoph Eymann | LPS → LDP | 2019-12-02 | 22 / 28 |
| Luzi Stamm | FDP → SVP | 2001-03-13 | 10 / 347 |
| Brigitta M. Gadient | SVP → BDP | 2008-11-01 | 87 / 115 |
| Ursula Haller | SVP → BDP | 2008-11-01 | 41 / 126 |
| Hansjörg Hassler | SVP → BDP | 2008-11-01 | 64 / 176 |
| Martin Bäumle | GPS → GLP | 2004-08-20 | 2 / 460 |
| Thomas Müller | CVP → SVP | 2011-02-10 | 70 / 105 |
| Hans Grunder | SVP → BDP | 2008-11-01 | 2 / 212 |
| Werner Luginbühl | SVP → BDP | 2008-11-01 | 7 / 411 |
| Martin Landolt | BDP → CVP | 2021-02-02 | 195 / 36 |
| Lorenz Hess | BDP → CVP | 2021-02-02 | 202 / 60 |
| Heinz Siegenthaler | BDP → CVP | 2021-02-02 | 77 / 44 |
| Daniel Frei | SP → GLP | 2019-05-29 | 1 / 1 |

### Event study

![Event study](fig_event_study.png)

There are five observed SVP→BDP speakers and three BDP→CVP-group speakers; the latter transition reflects the party merger. Scores are averaged in calendar-year bins −4…+4 around the recorded switch year. Control speeches are from identified non-switching party-group speakers in the pooled sample, matched to the switchers' calendar years; some control years have no speakers (BDP did not exist before 2008). These are not matched people or a causal counterfactual. Speaker-cluster bootstrap CIs for switchers vs controls use **independent** draws because the groups contain different people; a genuinely paired speaker bootstrap is impossible for that comparison. Detailed cell counts and intervals: [`event_study.csv`](event_study.csv), [`event_study_comparisons.csv`](event_study_comparisons.csv).

Same-person pre/post comparison, equal speaker weighting, years −4…−1 vs +1…+4, excluding event year:

| Transition | Speakers with both windows | After − before [paired speaker CI] |
|---|---:|---|
| BDP->CVP | 3 | -0.543 [-1.479, -0.040] |
| SVP->BDP | 3 | -0.413 [-0.798, 0.108] |

With only three paired speakers per group, percentile intervals are extremely discrete and not reliable evidence for a population effect, even where an interval excludes zero. Speech coverage differs greatly across switchers.

## G. Colab exports

- [`colab_data_v4.parquet`](colab_data_v4.parquet): 27,739 CLEAN speeches, original speaker-disjoint train/val/test split, main-spec text.
- [`middle_party_data_v4.parquet`](middle_party_data_v4.parquet): 51,363 speeches, with the original 1,456 train/validation-speaker overlaps excluded so the unchanged single-model notebook does not score those speakers in-sample.
- [`switchers_data_v4.parquet`](switchers_data_v4.parquet): 24,530 CLEAN speeches; 12 speakers also appear in binary train/validation. **Do not interpret single-model fine-tuned scores on this file as out-of-sample**; grouped retraining/cross-fitting is necessary.
- [`colab/finetune_v4.ipynb`](colab/finetune_v4.ipynb): copy of the round-3 notebook with only its config paths changed. Its round-3 narrative is unchanged; use this report's main-spec benchmark and a separate Drive run directory. It does not implement switcher cross-fitting. The user’s ongoing round-3 Colab run need not be interrupted.

## Reproduction

Run from the repository root; the complete model grid and cross-fits take substantial CPU time. The speaker scan uses the public OData API and caches ID/person pairs only inside round4. `uv run --with matplotlib` supplies plotting without changing project dependencies. Set BLAS threads to 1 if parallel BLAS is slow.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python diagnostics/round4/normalize.py
uv run python diagnostics/round4/make_middle_texts.py
for spec in v3a v3b n1 n2 n3; do
  for model in word12 wordchar; do
    uv run python diagnostics/round4/benchmark4.py --spec "$spec" --model "$model"
  done
done
uv run python diagnostics/round4/assemble_benchmark4.py
bash diagnostics/round4/run_placements.sh
uv run python diagnostics/round4/fetch_all_speakers.py
uv run python diagnostics/round4/fetch_switchers.py
uv run python diagnostics/round4/prepare_switchers.py
# Substitute the selected main spec if the validation decision changes.
uv run python diagnostics/round4/crossfit_placement.py --spec n3 --switchers
uv run --with matplotlib python diagnostics/round4/switcher_analysis.py
uv run python diagnostics/round4/export_colab_v4.py
uv run python diagnostics/round4/validate_outputs.py
uv run python diagnostics/round4/make_report4.py
```

## Appendix: all observed raw-abbreviation transitions

Counts are all locally resolved speeches before/after the listed date with the corresponding raw party code, before CLEAN filtering. A `-` party indicates an independent/intermediate period; CVP/M-E and FDP/FDP-Liberale often reflect rebranding. Full audit fields are in `switcher_events.csv`.

| Speaker | From | To | Estimated date | Before | After |
|---|---|---|---|---:|---:|
| Christoph Eymann | LPS | LDP | 2019-12-02 | 22 | 28 |
| Luzi Stamm | FDP | SVP | 2001-03-13 | 10 | 347 |
| Brigitta M. Gadient | SVP | - | 2008-09-08 | 87 | 2 |
| Brigitta M. Gadient | - | BDP | 2008-11-01 | 2 | 115 |
| Christine Egerszegi-Obrist | FDP | FDP-Liberale | 2011-12-05 | 1153 | 377 |
| Fulvio Pelli | FDP | FDP-Liberale | 2011-12-05 | 116 | 32 |
| Franziska Teuscher | GB | GPS | 2011-12-05 | 475 | 47 |
| Georges Theiler | FDP | FDP-Liberale | 2011-12-05 | 243 | 137 |
| Hans Hess | FDP | FDP-Liberale | 2011-12-05 | 555 | 163 |
| Felix Gutzwiller | FDP | FDP-Liberale | 2011-12-05 | 535 | 298 |
| Ursula Haller | SVP | - | 2008-09-08 | 41 | 6 |
| Ursula Haller | - | BDP | 2008-11-01 | 6 | 126 |
| Hansjörg Hassler | SVP | - | 2008-09-08 | 64 | 1 |
| Hansjörg Hassler | - | BDP | 2008-11-01 | 1 | 176 |
| Fabio Abate | FDP | FDP-Liberale | 2011-12-05 | 27 | 247 |
| Ruth Humbel | CVP | M-E | 2021-02-03 | 640 | 40 |
| Gabi Huber | FDP | FDP-Liberale | 2011-12-05 | 212 | 124 |
| Brigitte Häberli-Koller | CVP | M-E | 2021-02-03 | 387 | 79 |
| Gerhard Pfister | CVP | M-E | 2021-02-03 | 212 | 45 |
| Filippo Leutenegger | FDP | FDP-Liberale | 2011-12-05 | 115 | 25 |
| Jean-René Germanier | FDP | FDP-Liberale | 2011-12-05 | 4 | 1 |
| Otto Ineichen | FDP | FDP-Liberale | 2011-12-05 | 70 | 3 |
| Kurt Fluri | FDP | FDP-Liberale | 2011-12-05 | 399 | 616 |
| Markus Hutter | FDP | FDP-Liberale | 2011-12-05 | 253 | 52 |
| Walter Müller | FDP | FDP-Liberale | 2011-12-05 | 200 | 200 |
| Martin Bäumle | GPS | GLiZ | 2004-08-20 | 2 | 42 |
| Martin Bäumle | GLiZ | glp | 2007-07-01 | 42 | 418 |
| Christa Markwalder Bär | FDP | FDP-Liberale | 2011-12-05 | 209 | 337 |
| Philipp Müller | FDP | FDP-Liberale | 2011-12-05 | 261 | 186 |
| Ruedi Noser | FDP | FDP-Liberale | 2011-12-05 | 115 | 492 |
| Hans Altherr | FDP | FDP-Liberale | 2011-12-05 | 234 | 151 |
| Ida Glanzmann-Hunkeler | CVP | M-E | 2021-02-03 | 175 | 27 |
| Thomas Müller | CVP | SVP | 2011-02-10 | 70 | 105 |
| Ignazio Cassis | FDP | FDP-Liberale | 2011-12-05 | 10 | 20 |
| Pirmin Bischof | CVP | M-E | 2021-02-03 | 639 | 138 |
| Corina Eichenberger-Walther | FDP | FDP-Liberale | 2011-12-05 | 54 | 54 |
| Doris Fiala | FDP | FDP-Liberale | 2011-12-05 | 37 | 135 |
| Bastien Girod | GPS | GRÜNE | 2023-12-04 | 440 | 32 |
| Hans Grunder | SVP | - | 2008-09-08 | 2 | 2 |
| Hans Grunder | - | BDP | 2008-11-01 | 2 | 212 |
| Ricardo Lumengo | SP | - | 2010-11-25 | 4 | 4 |
| Peter Malama | FDP | FDP-Liberale | 2011-12-05 | 83 | 5 |
| Christian Wasserfallen | FDP | FDP-Liberale | 2011-12-05 | 170 | 531 |
| Werner Luginbühl | SVP | - | 2008-09-08 | 7 | 6 |
| Werner Luginbühl | - | BDP | 2008-11-01 | 6 | 411 |
| Pankraz Freitag | FDP | FDP-Liberale | 2011-12-05 | 183 | 120 |
| Martin Landolt | BDP | M-E | 2021-02-02 | 195 | 36 |
| Elisabeth Schneider-Schneiter | CVP | M-E | 2021-02-03 | 164 | 50 |
| Markus Ritter | CVP | M-E | 2021-02-03 | 252 | 109 |
| Stefan Engler | CVP | M-E | 2021-02-03 | 588 | 174 |
| Daniel Fässler | CVP | M-E | 2021-02-03 | 238 | 196 |
| Stefan Müller-Altermatt | CVP | M-E | 2021-02-03 | 190 | 50 |
| Martin Candinas | CVP | M-E | 2021-02-03 | 166 | 69 |
| Fabio Regazzi | CVP | M-E | 2021-02-03 | 50 | 49 |
| Balthasar Glättli | GPS | GRÜNE | 2023-12-04 | 607 | 150 |
| Lorenz Hess | BDP | M-E | 2021-02-02 | 202 | 60 |
| Alois Gmür | CVP | M-E | 2021-02-17 | 192 | 47 |
| Leo Müller | CVP | M-E | 2021-02-03 | 324 | 73 |
| Christine Bulliard-Marbach | CVP | M-E | 2021-02-03 | 62 | 33 |
| Christian Lohr | CVP | M-E | 2021-02-03 | 103 | 42 |
| Marco Romano | CVP | M-E | 2021-02-03 | 77 | 22 |
| Aline Trede | GPS | GRÜNE | 2023-12-04 | 158 | 64 |
| Heinz Siegenthaler | BDP | M-E | 2021-02-02 | 77 | 44 |
| Peter Hegglin | CVP | M-E | 2021-02-03 | 202 | 222 |
| Andrea Gmür-Schönenberger | CVP | M-E | 2021-02-03 | 123 | 127 |
| Beat Rieder | CVP | M-E | 2021-02-03 | 338 | 364 |
| Erich Ettlin | CVP | M-E | 2021-02-03 | 186 | 306 |
| Benjamin Roduit | CVP | M-E | 2021-02-03 | 6 | 2 |
| Nicolò Paganini | CVP | M-E | 2021-02-03 | 47 | 72 |
| Philipp Kutter | CVP | M-E | 2021-02-03 | 48 | 36 |
| Daniel Frei | SP | glp | 2019-05-29 | 1 | 1 |
| Philipp Matthias Bregy | CVPO | M-E | 2021-02-03 | 78 | 164 |
| Benedikt Würth | CVP | M-E | 2021-02-03 | 56 | 139 |
| Heidi Z'graggen | CVP | M-E | 2021-02-03 | 11 | 64 |
| Marianne Binder-Keller | CVP | M-E | 2021-02-03 | 19 | 88 |
| Thomas Rechsteiner | CVP | M-E | 2021-02-03 | 16 | 42 |
| Simon Stadler | CVP | M-E | 2021-02-03 | 2 | 30 |
| Felix Wettstein | GPS | GRÜNE | 2023-12-04 | 120 | 94 |
| Priska Wismer-Felder | CVP | M-E | 2021-02-03 | 6 | 46 |
