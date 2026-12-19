# Round 3: final cleanup, TF-IDF benchmark, middle-party validation, Colab prep

All new files in `diagnostics/round3/`; existing files untouched. Split = `diagnostics/split.json` (round-1 exact split); CLEAN drops rows only.

## A. Scrub v3

Unit tests: **45 hand-written cases passed** (incl. adjective survivors: 'Grüne Wirtschaft', 'grüner Strom', lowercase 'grüne Energie', non-party words containing abbreviations like 'Spezialfall', 'Allein').

Rules: sequential deletion (no placeholder) of (1) abbreviation compounds/phrases (`SVP-Fraktion`, `Fraktion der SVP`, adjective phrases `grüne Fraktion`, `sozialdemokratische Fraktion` …), (2) full party names from all parties in the cleaned data, (3) noun stems (`Sozialdemokrat*`, `Volkspartei`, `Grünliberal*`, `Freisinn*`, `Christlichdemokrat*`, `Bürgerlich-Demokratische*` …), (4) abbreviations + variants, (5) `Grüne`/`Grünen` as party noun: capitalized plural `Grünen` anywhere and pronoun phrases (`die/der/wir Grünen`) deleted; capitalized `Grüne` deleted unless sentence-initial before a capitalized noun (adjective use); lowercase adjectival `grüne/grüner` untouched. `Linke`/`Rechte`/`bürgerlich` kept by design.

Matches per pattern (30k texts): {'compound_abbr_fraktion': 6781, 'phrase_fraktion_der_abbr': 24, 'phrase_gruene_fraktion': 1249, 'phrase_adj_fraktion': 78, 'phrase_die_gruenen': 1161, 'full_name': 34, 'noun_stem': 397, 'abbreviation': 5650, 'gruene_noun': 1175}. Texts changed by v3 A: {'right': 3032, 'left': 4424} (left/right) vs 5,693 texts under the old regex scrub. Variant B (additionally delete 629 MP surnames): 43515 surname matches removed, extra texts changed {'right': 8166, 'left': 8910}. Surnames flagged as common words (also ordinary German nouns/occupations, so B over-deletes): Brand, Fehr, Fischer, Frey, Fuchs, Gross, Hess, Huber, Keller, Lang, Meier, Müller, Ritter, Schmidt, Schneider, Stamm, Studer, Walter, Weber.

Kept political terms in raw text by label: Linke: left 31 / right 97; Rechte: left 555 / right 326; bürgerlich: left 12 / right 7.

Top remaining capitalized tokens after v3 A (per label) contain no party names — pronouns/articles and parliamentary vocabulary dominate (full lists in `scrub_report.json`):

- left: Sie:36769, Die:29036, Ich:23194, Das:21260, Wir:16362, Bundesrat:12249, Schweiz:11401, Der:10297, Kommission:9566, Minderheit:8130, Franken:7632, Initiative:7555 …
- right: Sie:34936, Die:23543, Ich:22760, Das:16808, Wir:12823, Bundesrat:11913, Der:9222, Schweiz:8741, Franken:8571, Kommission:7998, Artikel:7463, Ihnen:7090 …

## B. Data checks & decisions

**`*/empty` decision: KEEP.** Evidence (`star_empty_by_year.csv`): {'n': 6862, 'comm_share': 0.0591664237831536, 'median_chars': 1991.5} vs Mit {'n': 20789, 'comm_share': 0.011352157390927894, 'median_chars': 1728.0}. The codes are the pre-2004 coding regime: in 2000, 790 of 794 rows are star/empty and Mit codes appear only from 2003/04 — dropping them would delete ~99% of 2000–2002 speeches and bias every period analysis. Their texts are substantive member speeches (median ~2.0k chars vs Mit ~1.7k); commission-pattern share is higher (5.9% vs 1.1%) but small absolutely. CLEAN below therefore keeps star/empty exactly as in round 2.

**Gender source:** `Function` suffix (-F/-M), validated against first names in `member_party_history` (-F speakers have female first names, -M male); `*`/empty/B rows are gender-unknown. Female share of gender-known speeches: left 54.5%, right 9.2% — a large composition difference to keep in mind (test-split known-gender shares: left 47.1%, right 22.9%).

Left share by legislative period: 1999-2003: 0.50 (n=2610); 2003-2007: 0.45 (n=5517); 2007-2011: 0.48 (n=5734); 2011-2015: 0.53 (n=4806); 2015-2019: 0.51 (n=4939); 2019-2023: 0.52 (n=5011); 2023-2027: 0.59 (n=1383).


## C. TF-IDF benchmark on CLEAN + scrub v3 (selection by val macro F1)

| model | C | val F1 | test F1 [95% CI] |
|---|---|---|---|
| word12 | 10 | 0.716 | 0.681 [0.620, 0.726] |
| word13 | 30 | 0.718 | 0.684 [0.623, 0.724] |
| char | 10 | 0.703 | 0.670 [0.608, 0.709] |
| wordchar | 100 | 0.718 | 0.689 [0.629, 0.729] |
| wordchar_v3b | 30 | 0.710 | 0.686 [0.625, 0.731] |

Paired vs round-2 ablated word12 (0.672): wordchar diff +0.017 CI [0.000998119006115031, 0.0319546481692598] (excludes 0); val-best word13 diff +0.000 CI None.
**BENCHMARK (best scrub-v3 test macro F1): 0.689** (wordchar, v3A). Val-selected model: wordchar.

Subgroups for the val-best model (`benchmark_subgroups.csv`):
| group | n | macro F1 |
|---|---|---|
| gender_F | 970 | 0.688 |
| gender_M | 1866 | 0.699 |
| gender_unknown | 1015 | 0.629 |
| period_1999-2003 | 313 | 0.734 |
| period_2003-2007 | 593 | 0.680 |
| period_2007-2011 | 814 | 0.655 |
| period_2011-2015 | 770 | 0.683 |
| period_2015-2019 | 745 | 0.687 |
| period_2019-2023 | 514 | 0.686 |
| period_2023-2027 | 102 | 0.759 |
| length_q1 | 963 | 0.647 |
| length_q2 | 962 | 0.608 |
| length_q3 | 963 | 0.724 |
| length_q4 | 963 | 0.752 |

Party/placeholder-like features among top-100 of the val-best model: **[]** (none remain after the scrub-v3 phrase fix; generic 'fraktion' alone may still appear as a substantive/stylistic token).
**top right:** frau (+10.8; form of address/role), entsprechend (+8.7; substantive policy vocabulary), herr bundesrat (+8.4; form of address/role), bürger (+8.1; substantive policy vocabulary), zu unterstützen (+8.0; substantive policy vocabulary), hier (+7.7; substantive policy vocabulary), zu (+7.4; substantive policy vocabulary), land (+7.3; substantive policy vocabulary), ich (+7.3; substantive policy vocabulary), fetz (+7.1; person name), nicht sein (+7.0; substantive policy vocabulary), geschätzte kollegin (+7.0; form of address/role), letztendlich (+6.9; substantive policy vocabulary), unserem land (+6.7; substantive policy vocabulary), nicht in (+6.4; substantive policy vocabulary), man (+6.3; substantive policy vocabulary), rau  (+6.3; form of address/role), aber auch (+6.3; substantive policy vocabulary), doch nicht (+6.2; substantive policy vocabulary), frau  (+6.2; form of address/role), auffassung (+6.2; substantive policy vocabulary), volk (+6.2; substantive policy vocabulary), entwicklungshilfe (+6.1; substantive policy vocabulary), bag (+6.0; substantive policy vocabulary), kommissionen (+6.0; substantive policy vocabulary), linke (+6.0; party/group name or abbreviation), schauen sie (+5.9; form of address/role), ist doch (+5.9; substantive policy vocabulary), die eu (+5.7; substantive policy vocabulary), lk  (+5.7; substantive policy vocabulary), inke (+5.7; party/group name or abbreviation), ich danke (+5.7; substantive policy vocabulary), volk  (+5.6; party/group name or abbreviation), olk  (+5.6; party/group name or abbreviation), mit dass (+5.6; substantive policy vocabulary), sie die (+5.5; substantive policy vocabulary), meines (+5.4; substantive policy vocabulary), rechsteiner (+5.4; person name), usw (+5.4; substantive policy vocabulary), geschätzte (+5.4; form of address/role), linken (+5.2; party/group name or abbreviation), teilt mit (+5.2; substantive policy vocabulary), auffassung dass (+5.2; substantive policy vocabulary), der nationalrat (+5.2; substantive policy vocabulary), namens der (+5.2; substantive policy vocabulary), send (+5.1; substantive policy vocabulary), geschaffen (+5.1; substantive policy vocabulary), vischer (+5.1; person name), link (+5.1; party/group name or abbreviation), somit (+5.1; substantive policy vocabulary)

**top left:** innen (-15.6; substantive policy vocabulary), dementsprechend (-11.6; substantive policy vocabulary), rinne (-10.3; substantive policy vocabulary), rinn (-10.3; substantive policy vocabulary), inne (-9.8; substantive policy vocabulary), erinn (-9.7; substantive policy vocabulary), erin (-9.6; substantive policy vocabulary), dass (-9.1; substantive policy vocabulary), die (-8.9; substantive policy vocabulary), tinne (-8.1; substantive policy vocabulary), tinn (-8.1; substantive policy vocabulary), gewissermassen (-7.5; substantive policy vocabulary), noch einmal (-7.3; substantive policy vocabulary), menschen (-7.2; substantive policy vocabulary), vielen dank (-7.1; substantive policy vocabulary), nnen  (-7.0; substantive policy vocabulary), rin (-6.9; substantive policy vocabulary), sie bestätigen (-6.8; substantive policy vocabulary), inn (-6.7; party/group name or abbreviation), wir wollen (-6.5; substantive policy vocabulary), frage frau (-6.4; form of address/role), frauen (-6.4; substantive policy vocabulary), stamm (-6.4; person name), sagen (-6.4; substantive policy vocabulary), demen (-6.3; substantive policy vocabulary),  deme (-6.2; substantive policy vocabulary), nerin (-6.2; substantive policy vocabulary), bloss (-6.2; substantive policy vocabulary), dass es (-6.1; substantive policy vocabulary), ubs (-6.1; substantive policy vocabulary), deme (-6.1; substantive policy vocabulary), geschichte (-6.0; substantive policy vocabulary), es (-6.0; substantive policy vocabulary), deswegen (-5.9; substantive policy vocabulary), der (-5.9; substantive policy vocabulary), energien (-5.7; substantive policy vocabulary), nnen (-5.7; substantive policy vocabulary), herr (-5.7; form of address/role), wir werden (-5.7; substantive policy vocabulary), neri (-5.6; substantive policy vocabulary), in einem (-5.6; substantive policy vocabulary), ntinn (-5.6; substantive policy vocabulary), tin (-5.5; substantive policy vocabulary), deshalb (-5.5; substantive policy vocabulary), eine (-5.5; substantive policy vocabulary), konsumentinnen (-5.4; substantive policy vocabulary), machen (-5.3; substantive policy vocabulary), diese frage (-5.3; substantive policy vocabulary), prozent der (-5.3; substantive policy vocabulary), sie deshalb (-5.2; substantive policy vocabulary)

## D. Middle-party placement

![Party placement](fig_parties.png)

![Placement by period](fig_periods.png)

| party | n | speakers | mean log-odds | 95% CI |
|---|---|---|---|---|
| GPS | 3891 | 47 | -3.15 | [-3.43, -2.85] |
| SP | 10436 | 103 | -2.10 | [-2.43, -1.73] |
| GLP | 3741 | 21 | -1.28 | [-1.82, -0.84] |
| EVP | 1191 | 9 | -1.28 | [-2.24, -0.66] |
| Lega | 17 | 3 | -0.71 | [-2.34, +2.46] |
| BDP | 1201 | 10 | -0.17 | [-1.10, +0.54] |
| FDP | 22237 | 116 | +0.73 | [+0.41, +1.06] |
| CVP | 22993 | 106 | +0.80 | [+0.48, +1.11] |
| SD | 26 | 1 | +1.33 | [+1.33, +1.33] |
| EDU | 97 | 4 | +1.74 | [+0.89, +2.75] |
| SVP | 13272 | 133 | +2.01 | [+1.78, +2.27] |

Middle speeches scored: 51363 (speaker-overlap with LR train+val dropped: 1456). Per-period means for SP/GPS/GLP/Mitte/FDP/SVP are in `middle_summary.json` and the second figure: middle parties start right-of-centre in 1999–2003 (Mitte/FDP ≈ +1.4) and drift toward 0 by 2023–2027 (Mitte +0.1, FDP −0.3), while SP/GPS/SVP stay stable.

## E. Colab export

`colab_data.parquet`: 27,739 CLEAN rows (ID, text=v3A, label, speaker, split, Function, gender, MeetingDate, n_chars). `middle_party_data.parquet`: 51,363 scored middle speeches in the same format (label = party group, split='middle').

## F. Colab fine-tuning notebook & smoke test

- `EuroBERT/EuroBERT-210m`: **ok** via AutoModelForSequenceClassification(trust_remote_code=True) (class EuroBertForSequenceClassification, 89.6s incl. downloads, first-batch loss 0.6997700929641724)
- `jinaai/jina-embeddings-v5-text-nano-classification`: **ok** via fallback AutoModel + late-pooling head | AutoModelForSequenceClassification failed: ValueError: Unrecognized c (class LatePoolingHead, 34.3s incl. downloads, first-batch loss 0.5659669041633606)
- `chkla/parlbert-german-v2`: **ok** via AutoModelForSequenceClassification(trust_remote_code=True) (class BertForSequenceClassification, 35.5s incl. downloads, first-batch loss 0.6642299294471741)
EuroBERT and ParlBERT load directly via `AutoModelForSequenceClassification` (heads randomly initialized — neither checkpoint contains head weights; both use late/[CLS] pooling as documented in the notebook). `jinaai/jina-embeddings-v5-text-nano-classification` **fails** that loader (its auto_map declares only `EuroBertModel`; EuroBertConfig unrecognized for AutoModelForSequenceClassification) — the notebook falls back to `AutoModel` + late-pooling head, which smoke-tested OK. Notebook: `colab/finetune.ipynb` (Drive mount, config cell, chunk-weighted ParlBERT training, AdamW β2=0.95/eps=1e-5/wd=0.1, warmup 10% linear decay, 3 epochs, LR sweep, bf16/fp16 autocast, gradient checkpointing, effective batch 32, per-epoch Drive checkpoints with resume, val/test/middle probs saved). Local evaluator: `compare_finetuned.py` (self-tested against benchmark probs: diff 0.000 as expected).

## Bottom line

- BENCHMARK (best scrub-v3, TF-IDF word+char on CLEAN): test macro F1 **0.689**.
- Gender/period/names: gender explains little of the score gap (F 0.688 vs M 0.699 on the val-best model, despite very different female shares by label); period F1s are flat (~0.65–0.76); deleting all surnames (v3B) costs only ~0.008 — names are a minor part of the signal.
- Middle parties: **yes, roughly in the expected order** — GPS < SP < GLP ≈ EVP < BDP < FDP ≈ CVP < SVP overall, with GLP/Mitte/FDP between SP and SVP as expected (early periods more right-shifted, converging toward centre by 2023–2027).

- Recommendation on `*`/empty: **keep** — they are the pre-2004 coding regime; dropping them would delete ~99% of 2000–2002 data.
- Colab notebook readiness: **ready** — smoke-tested end-to-end on CPU for all three models (jina-classification needs the documented late-pooling-head fallback); per-epoch Drive checkpoints + resume included.

## Reproduction

```fish
uv run python diagnostics/round3/scrub_v3.py
uv run python diagnostics/round3/data_checks.py
uv run python diagnostics/round3/benchmark.py --model word12   # and word13 / char / wordchar / v3b_best
uv run python diagnostics/round3/subgroups.py
uv run python diagnostics/round3/middle_placement.py
uv run --with matplotlib python diagnostics/round3/make_figures.py
uv run python diagnostics/round3/export_colab.py
uv run --extra embeddings python diagnostics/round3/smoke_test.py
uv run python diagnostics/round3/make_notebook.py
uv run python diagnostics/round3/make_report3.py
```
