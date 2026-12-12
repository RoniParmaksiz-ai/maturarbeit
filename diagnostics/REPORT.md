# Diagnosis: why left/right party classification is stuck at ~0.54 macro F1

**Dataset:** `parlament_data/transcript_embeddings_binary30k_scrubbed.parquet` (30,000 rows, 15k left / 15k right, 294 speakers)

**Headline finding:** Text itself carries clearly more signal than the embeddings. On the exact same speaker-grouped split, TF-IDF on the scrubbed text reaches test macro F1 **0.640 (char) / 0.644 (word)** vs **0.548** for logistic regression on the embeddings and **0.538** for the existing MLP checkpoint — a ~9–10 point gap. Embeddings are correctly aligned (step 1c passes), so per the interpretation rules the embedder/pipeline is the bottleneck, not the labels.

All new code and outputs live in `diagnostics/`; nothing existing was modified.
Scripts: `make_split.py` (steps 1a/b/d + exact split), `check_alignment.py` (step 1c), `run_experiments.py` (steps 2–7, `--stage tfidf|emb_lr|mlp|assemble`). Step 0 command reproduced in the session log.

## Step 0 — reproduce the reported run: PASS

`test_model.py --evaluate-checkpoint model_checkpoints/left_right_20261212_185559_724896/best.pt --input parlament_data/transcript_embeddings_binary30k_scrubbed.parquet --party-mentions-scrubbed` reproduced **test accuracy 53.93%, loss 0.6937, macro F1 0.54** exactly, on the speaker-grouped split (train 21,000 / val 4,500 / test 4,500; 209/46/39 speakers). The run used this file.

## Schema and text source

- Embeddings parquet columns: `ID, MeetingDate, MemberPartyName, MemberPartyAbbreviation, PersonNumber, label, embedding` — **no text column**.
- Text was joined by `ID` from `parlament_data/binary_sample_30k.parquet` (`Text`, raw), then scrubbed with `embed_v2.scrub_party_mentions` using `build_scrub_regex` (5,693/30,000 texts changed; per-chunk scrubbing during embedding production changed 5,703 — a 10-text difference from chunk-local term sets, immaterial below).
- `Function`/`Type` role columns exist only in `all_transcripts_de_cleaned.parquet`; joined by `ID` for step 1d (see below).
- Exact split replication: `test_model.load_sample` (seed 42, `sample_size=None`) row order reproduced; `test_model.split_data(np.arange(n), targets, speakers, 42)` indices saved to `diagnostics/split.json` and used for every experiment. Embeddings/targets/speakers at those indices asserted identical to `load_sample`+`split_data`.

## Step 1a — integrity

30,000 rows; 30,000 unique IDs; **0 nulls** in text, label, speaker, or embedding. Clean.

## Step 1b — party × label crosstab

| party | label | n |
|---|---|---|
| SP | left | 11,061 |
| GPS | left | 3,168 |
| GB | left | 251 |
| Al | left | 210 |
| BastA | left | 160 |
| GRÜNE | left | 150 |
| SVP | right | 14,860 |
| EDU | right | 97 |
| SD | right | 26 |
| Lega | right | 17 |

As expected: SVP→right; SP/GPS/GB/Al/BastA/GRÜNE→left. No unexpected parties. Note the effective task is mostly **SVP vs SP(+Greens)**.

## Step 1c — alignment check: PASS

Recovered production settings from `embed_v2.py` as run: classification adapter, `Document: ` prefix, last-token pooling, `max_tokens=2048`, per-chunk party-mention scrubbing (bf16/SDPA, length-sorted batches). Re-embedded 30 rows (5 per chunk at positions 0/1234/2499/3765/4999, each with its own chunk's scrub regex) and compared to stored vectors:

- **All 30 cosines > 0.999** (min 0.999603, chunks 4–5 included; full table in `alignment.csv`).
- Chunk ID order in sample = embedding = merged file verified for all 6 chunks.

Embeddings are aligned with the texts; misalignment is ruled out.

## Step 1d — speaker function / speech type, flags, lengths

Role/type columns in the 30k join (`Function` counts): Mit-M 13,913; Mit-F 6,870; `*` 4,033; empty 2,829; P-M 899; BR-M 744; P-F 284; BR-F 122; 1VP-M 92; B 88; BPR-M 45; 1VP-F 36; VPBR-M 24; 2VP-M 14; MIT-M 5; MIT-F 1; 2VP-F 1. `Type` is uniformly 1 in this sample (no variation to exploit).

Flags (definitions in `make_split.py`): procedural = text patterns "Das Wort hat" / "Wir kommen zur Abstimmung" / "Wir stimmen ab" (case-insensitive); commission = "für/im Namen der Kommission", "Berichterstatter(in)", "Sprecher(in) der Kommission"; short200 = <200 chars (raw); federal_council = `Function` code containing `BR` (BR-M/BR-F/BPR-M/VPBR-M). Counts and share per label (`flag_counts.csv`):

| flag | left n (share) | right n (share) | ALL n (share) |
|---|---|---|---|
| procedural patterns | 4 (0.03%) | 6 (0.04%) | 10 (0.03%) |
| commission patterns | 372 (2.48%) | 314 (2.09%) | 686 (2.29%) |
| short200 (<200 chars) | 871 (5.81%) | 1,312 (8.75%) | 2,183 (7.28%) |
| federal council (Function ∋ BR) | **0 (0%)** | 890 (5.93%) | 890 (2.97%) |
| any flag | 1,237 (8.25%) | 2,443 (16.29%) | 3,680 (12.27%) |

Striking: BR-coded speeches in this sample come from only **3 speakers, all SVP** (speaker 21: 567, 267: 201, 3934: 122) — role is perfectly label-correlated here. Character length (raw): min 3, p10 246, p25 500, median 1,676, p75 3,311, p90 4,509, p99 8,607, max 26,174.

Top 20 speakers (`top_speakers.csv`):

| PersonNumber | party | label | n | median chars | p10 chars |
|---|---|---|---|---|---|
| 487 | SP | left | 682 | 1,542 | 275 |
| 477 | SP | left | 672 | 794 | 77 |
| 21 | SVP | right | 669 | 1,380 | 281 |
| 825 | SVP | right | 612 | 2,461 | 491 |
| 15 | SVP | right | 601 | 393 | 60 |
| 466 | SP | left | 538 | 2,001 | 503 |
| 823 | SP | left | 448 | 268 | 62 |
| 1159 | SVP | right | 434 | 1,720 | 204 |
| 276 | SVP | right | 421 | 938 | 76 |
| 1162 | SVP | right | 373 | 2,380 | 518 |
| 172 | SP | left | 363 | 2,574 | 671 |
| 267 | SVP | right | 357 | 1,435 | 383 |
| 395 | SP | left | 357 | 2,261 | 285 |
| 4093 | GPS | left | 355 | 1,962 | 398 |
| 1110 | GPS | left | 352 | 2,173 | 482 |
| 538 | SVP | right | 336 | 1,930 | 308 |
| 1318 | GPS | left | 317 | 2,706 | 429 |
| 4053 | SVP | right | 311 | 867 | 218 |
| 1267 | SP | left | 309 | 1,894 | 449 |
| 173 | SVP | right | 301 | 2,200 | 443 |

A few very prolific speakers dominate (median 65 speeches/speaker overall, max 682), and several top speakers' 10th-percentile length is <100 chars — many micro-interventions.

## Steps 2, 5, 6 — summary table (test macro F1 [95% CI], speaker-level accuracy)

Selection by validation macro F1 (C tuned in {0.1, 1, 10} where applicable; `results_*.json`). CIs: 1,000 bootstrap resamples over test speakers (step 7). Speaker-level accuracy = share of test speakers whose mean P(right) crosses 0.5 correctly (39 speakers on the speaker split). MLP rows exist only for the speaker split (steps 5–6 rerun 2a/2b only).

| model | speaker split | filtered (flags removed, n=3,831) | length ≥500 (n=3,084) | random split |
|---|---|---|---|---|
| TF-IDF char_wb (3,5) | 0.640 [0.573, 0.700] · spk 0.872 | 0.656 [0.596, 0.695] · 0.897 | 0.657 [0.587, 0.710] · 0.872 | 0.776 [0.753, 0.795] · 0.927 |
| TF-IDF word (1,2) | 0.644 [0.566, 0.714] · spk 0.897 | 0.668 [0.604, 0.713] · 0.897 | 0.660 [0.589, 0.724] · 0.872 | 0.786 [0.764, 0.803] · 0.924 |
| Embeddings LR (scaled) | 0.548 [0.496, 0.582] · spk 0.769 | 0.555 [0.504, 0.577] · 0.769 | 0.540 [0.486, 0.585] · 0.667 | 0.617 [0.595, 0.638] · 0.778 |
| MLP checkpoint (orig.) | 0.538 [0.469, 0.573] · spk 0.692 | — | — | — |
| MLP retrained (scaled, wd=1e-4) | 0.537 [0.465, 0.576] · spk 0.667 | — | — | — |

Validation macro F1 / chosen C: tfidf_char 0.676 (C=10), tfidf_word 0.690 (C=10), emb_lr 0.575 (C=0.1), mlp_checkpoint 0.556, mlp_retrained 0.569 (best epoch 1 of 20). Scaling + weight decay does not rescue the MLP (test 0.537 vs 0.538); its val-selected epoch is epoch 1, i.e. essentially a linear readout of the embeddings.

## Step 4 — performance by speech length (speaker-split test, quartiles of raw chars)

Quartile boundaries on test: Q1 ≤385, Q2 ≤1,237, Q3 ≤3,219, Q4 >3,219 chars (n=1,125 each). Full table in `length_quartiles.csv`.

| model | Q1 (shortest) | Q2 | Q3 | Q4 (longest) |
|---|---|---|---|---|
| TF-IDF char | 0.539 | 0.604 | 0.674 | 0.718 |
| TF-IDF word | 0.541 | 0.625 | 0.672 | 0.707 |
| Embeddings LR | 0.528 | 0.535 | 0.551 | 0.535 |
| MLP checkpoint | 0.490 | 0.484 | 0.525 | 0.508 |
| MLP retrained | 0.538 | 0.510 | 0.534 | 0.514 |

TF-IDF improves monotonically with length (+18 points Q1→Q4); embedding models are flat across quartiles — length is not their bottleneck, and short speeches are not what dilutes the embedding models.

## Step 3 — per-speaker table (existing MLP checkpoint, 39 test speakers)

Full per-model table in `speaker_level.csv`. Speaker-level accuracy: TF-IDF word 0.897, TF-IDF char 0.872, embeddings LR 0.769, MLP checkpoint 0.692 — averaging probabilities per speaker helps every model, i.e. there is weak-but-real per-speech signal, strongest in text features.

| speaker | party | label | n speeches | speech accuracy | mean P(right) |
|---|---|---|---|---|---|
| 15 | SVP | right | 601 | 0.62 | 0.526 |
| 91 | SVP | right | 180 | 0.63 | 0.540 |
| 140 | SP | left | 64 | 0.50 | 0.507 |
| 214 | SVP | right | 184 | 0.52 | 0.512 |
| 224 | SP | left | 12 | 0.75 | 0.443 |
| 273 | SVP | right | 37 | 0.35 | 0.460 |
| 298 | SP | left | 42 | 0.55 | 0.491 |
| 326 | SP | left | 80 | 0.46 | 0.512 |
| 328 | SP | left | 141 | 0.70 | 0.437 |
| 354 | SP | left | 46 | 0.39 | 0.532 |
| 466 | SP | left | 538 | 0.50 | 0.496 |
| 477 | SP | left | 672 | 0.39 | 0.520 |
| 484 | SVP | right | 39 | 0.59 | 0.520 |
| 519 | SVP | right | 186 | 0.63 | 0.518 |
| 542 | SVP | right | 144 | 0.62 | 0.527 |
| 551 | SP | left | 53 | 0.45 | 0.495 |
| 1112 | GPS | left | 204 | 0.56 | 0.477 |
| 1150 | SP | left | 24 | 0.62 | 0.470 |
| 1151 | SP | left | 3 | 1.00 | 0.394 |
| 1233 | SVP | right | 76 | 0.49 | 0.499 |
| 3878 | SVP | right | 108 | 0.53 | 0.496 |
| 3880 | SVP | right | 65 | 0.52 | 0.499 |
| 3898 | SVP | right | 1 | 1.00 | 0.525 |
| 3902 | SVP | right | 101 | 0.55 | 0.505 |
| 4032 | SP | left | 190 | 0.58 | 0.480 |
| 4100 | SVP | right | 186 | 0.55 | 0.517 |
| 4128 | GPS | left | 90 | 0.56 | 0.458 |
| 4155 | SVP | right | 6 | 0.67 | 0.528 |
| 4158 | SVP | right | 50 | 0.42 | 0.481 |
| 4172 | SVP | right | 143 | 0.72 | 0.556 |
| 4174 | SVP | right | 70 | 0.44 | 0.486 |
| 4177 | SVP | right | 23 | 0.57 | 0.521 |
| 4186 | GPS | left | 2 | 0.50 | 0.462 |
| 4245 | GPS | left | 26 | 0.50 | 0.477 |
| 4258 | GPS | left | 21 | 0.71 | 0.422 |
| 4261 | SVP | right | 29 | 0.48 | 0.486 |
| 4283 | SP | left | 36 | 0.39 | 0.511 |
| 4312 | SP | left | 7 | 0.43 | 0.488 |
| 4317 | SVP | right | 20 | 0.80 | 0.567 |

## Interpretation

Applying the stated rules to the numbers above:

1. **TF-IDF clearly beats embeddings (+9–10 points test, +10–12 val; CIs overlap only marginally at the extremes: TF-IDF word [0.566, 0.714] vs embeddings LR [0.496, 0.582]) → the embedder/pipeline is the bottleneck.** This is not an alignment bug (step 1c passes at cosine ≈ 0.9998) and not a classifier bug (scaled LR, scaled+regularized MLP all land at 0.54–0.55). The 768-d single-vector, 2,048-token-truncated embedding of a whole speech apparently discards much of the lexical/ideological signal that n-gram features retain. Word and char TF-IDF are nearly tied (0.644 vs 0.640), so the signal is broad lexical choice, not a specific tokenization.
2. **Filtering helps TF-IDF slightly, embeddings not at all.** Removing all flagged speeches (procedural/commission/short/Federal-Council; 12.3% of rows) moves TF-IDF word 0.644→0.668 and emb-LR 0.548→0.555. The ≥500-char cut (test n 4,500→3,084 — note the test *set* changes, so compare cautiously) gives TF-IDF 0.660, emb-LR 0.540 (worse). By quartile, TF-IDF gains steadily with length while embedding models are flat — procedural/role speeches dilute TF-IDF a little, but they are not why embeddings sit at 0.54.
3. **Random split >> speaker split for every model** (TF-IDF word 0.786 vs 0.644; emb-LR 0.617 vs 0.548): all models partly learn speaker identity/style. The speaker-grouped numbers are the honest generalization estimates; the earlier random-split MLP results were inflated by speaker leakage.
4. **Speaker-level accuracy is high while speech-level is low** (TF-IDF word 0.897 vs 0.644 speech-level; emb-LR 0.769 vs 0.548): there is weak-but-real per-speech signal that aggregates. The gap between TF-IDF and embeddings persists at speaker level too (0.897 vs 0.769), reinforcing conclusion 1.
5. **Composition quirks worth knowing:** the task is effectively SVP vs SP/Greens; BR-coded speeches are exclusively SVP (3 speakers, 890 speeches, all in the right class) — role correlates with label; a handful of speakers contribute hundreds of speeches each.

**Bottom line:** the texts/labels are not the ceiling — the same texts give 0.64–0.67 with TF-IDF under the identical grouped split. The embedding representation (single pooled vector, truncated at 2,048 tokens) is. Practical options, in order of expected value: (a) use TF-IDF (char+word) as the classifier input, possibly concatenated with embeddings; (b) if embeddings must be used, embed shorter units (e.g. first 512 tokens / paragraph-level pooling) rather than whole speeches truncated; (c) keep speaker-grouped evaluation — random splits overstate performance by ~10–14 points.

## Reproduction

```fish
uv run python diagnostics/make_split.py            # schema, integrity, exact split.json, prepared_30k.parquet
uv run --extra embeddings python diagnostics/check_alignment.py   # step 1c, PASS
uv run python diagnostics/run_experiments.py --stage emb_lr
uv run python diagnostics/run_experiments.py --stage tfidf       # ~6 min
uv run --extra embeddings python diagnostics/run_experiments.py --stage mlp
uv run python diagnostics/run_experiments.py --stage assemble    # speaker-level, quartiles, bootstrap CIs
```

Outputs: `split.json`, `prepared_30k.parquet`, `schema.json`, `integrity.json`, `party_label_crosstab.csv`, `top_speakers.csv`, `flag_counts.csv`, `data_diagnostics.json`, `alignment.csv`, `results_*.json`, `probs_*.npz`, `mlp_checkpoint_probs.npz`, `summary.json`, `speaker_level.csv`, `length_quartiles.csv`, `length_quartile_bounds.json`.
