# Maturarbeit

Tools for downloading and inspecting Swiss parliamentary transcripts and parliamentary business records using `swissparlpy`, Polars, and Typer.

## Setup

Install [uv](https://docs.astral.sh/uv/) if it is not already available, then sync the project environment:

```fish
uv sync
```

This installs the transcript/business CLI without pulling in the large model stack or compiling FlashAttention. To install the optional embedding dependencies used by `embedder.py`, run:

```fish
uv sync --extra embeddings
```

Embed every non-empty transcript in the cleaned dataset, one transcript at a time. A progress bar shows completed work, and each vector is saved immediately to a SQLite checkpoint so you can stop the command and run it again later; it resumes at the first transcript not yet embedded. When complete, the vectors and available transcript IDs, dates, and party metadata are written to `parlament_data/transcript_embeddings.parquet`:

```fish
uv run --extra embeddings python embedder.py
```

The tokenizer truncates each transcript at 8,192 tokens. Use `--output` to choose another Parquet file, or `--limit 3` for a small test run. The checkpoint is stored next to the output as `<output>.progress.sqlite`; keep it to resume, or delete it to start over. The input file and settings must remain unchanged while resuming.

Check the embedding file in resumable batches. Each batch is committed to an audit checkpoint, so you can stop with Ctrl-C and rerun the same command to continue. Use `--max-batches` to limit one run:

```fish
uv run python check_embeddings.py --batch-size 1000 --max-batches 10
uv run python check_embeddings.py --batch-size 1000
```

The audit checks row counts, transcript metadata/order, and that every vector is finite, 768-dimensional (or matches the file's first vector), and unit-normalized. It does not recompute embeddings, so it cannot prove a vector semantically corresponds to its transcript. The audit checkpoint is `<output>.audit.sqlite`.

## Train a classifier

Train a feed-forward classifier to predict a broad **binary left/right** category from transcript embeddings (middle parties are excluded; grouping defined in `test_model.py`). By default it uses a reproducible random sample of 10,000 rows and a **speaker-grouped** 70%/15%/15% train/validation/test split — no speaker appears in more than one split (speakers are taken from a `PersonNumber` column when present, otherwise fetched by transcript ID via the OData API and cached next to the input as `<input>.speakers.parquet`). Use `--allow-ungrouped-split` to fall back to a random split when speakers cannot be resolved. It uses a ReLU hidden layer, Adam, and cross-entropy loss.

Embeddings should be produced from party-mention-scrubbed text so in-text mentions (e.g. "Die SVP-Fraktion …") cannot leak the label; `embed_v2.py --scrub-party-mentions` replaces party abbreviations/names with `[PARTEI]` before embedding, and the classifier records this via `--party-mentions-scrubbed` in checkpoints:

```fish
uv run --extra embeddings python embed_v2.py --input parlament_data/probe_sample.parquet --output parlament_data/probe_embeddings_v2_scrubbed.parquet --scrub-party-mentions
uv run --extra embeddings python test_model.py --party-mentions-scrubbed
```

Use `--all-data` to train on all rows with a left/right party label, or adjust `--sample-size`, `--epochs`, and `--seed`. Checkpoints are saved under the Git-ignored `model_checkpoints/` directory after every epoch, along with the best-validation checkpoint. Resume from any epoch checkpoint (same sample size, seed, split mode, and scrub flag required); replace `RUN_DIRECTORY` below with the run folder printed by the training command:

```fish
uv run --extra embeddings python test_model.py --resume-from model_checkpoints/RUN_DIRECTORY/epoch_010.pt --epochs 10
```

To evaluate a saved checkpoint without training again, use `--evaluate-checkpoint`; it recreates the sample and test split recorded in the checkpoint:

```fish
uv run --extra embeddings python test_model.py --evaluate-checkpoint model_checkpoints/RUN_DIRECTORY/best.pt
```

## Transcript data

Download German transcript records year by year. The end year is exclusive. With no year options, the command downloads 2000–2025 and builds the cleaned training dataset. Yearly transcript data and party history are processed in memory; only the combined cleaned dataset is saved:

```fish
uv run python training_data.py download
```

For a smaller range:

```fish
uv run python training_data.py download --start-year 2001 --end-year 2002
```

The output is `parlament_data/all_transcripts_de_cleaned.parquet`. It contains records whose transcript text is marked German (`LanguageOfText == DE`), strips HTML-like tags and editorial markers, excludes empty records and identified test-system placeholders, removes speaker names/person numbers/parliamentary-group fields, excludes transcripts longer than 29,000 characters, and adds the party name, abbreviation, and membership dates active at the transcript time. Because raw yearly files are not retained, run `download` again if you need to rebuild this dataset.

Show five transcript samples from the cleaned dataset:

```fish
uv run python training_data.py samples --n 5
```

Read samples from a specific Parquet file instead:

```fish
uv run python training_data.py samples --file parlament_data/all_transcripts_de_cleaned.parquet --n 5
```

Use `--no-show-text` to display the compact Polars table without printing full transcript text.

## Parliamentary business records

Download German business records, including descriptions and motion text:

```fish
uv run python training_data.py businesses --language DE
```

Download one business record by its short number:

```fish
uv run python training_data.py businesses --business-number 99.3378 --language DE
```

The individual record is saved as a Parquet file under `parlament_data/`. Read it with Polars, for example:

```fish
uv run python -c 'import polars as pl; df = pl.read_parquet("parlament_data/business_99-3378_de.parquet"); print(df.select("Title", "Description", "SubmittedText", "ReasonText"))'
```

## Linear-probe check (new vs old embeddings)

Before re-embedding everything, test whether corrected embeddings (`embed_v2.py`: `Document: ` prefix + last-token pooling, per the model card, instead of v1's no-prefix mean pooling) actually carry more party signal. `make_probe_sample.py` draws a balanced sample (300/class left/middle/right, max 3 speeches per speaker; speaker IDs are re-fetched from the OData API since the cleaned file drops them), `embed_v2.py` embeds just that sample, and `linear_probe.py` runs speaker-grouped 5-fold logistic regression (`StratifiedGroupKFold`) on the same rows for: new embeddings, old embeddings, char TF-IDF, and shuffled labels (leakage control, expect ~0.33):

```fish
uv run python make_probe_sample.py
uv run --extra embeddings python embed_v2.py --input parlament_data/probe_sample.parquet --output parlament_data/probe_embeddings_v2.parquet --max-tokens 2048
uv run python linear_probe.py
```

First run (900 rows, embeddings capped at 2,048 tokens, TF-IDF on full text): new 0.423 ± 0.032, old 0.419 ± 0.025, TF-IDF 0.467 ± 0.050, shuffled 0.311 ± 0.029 macro-F1. The fix changed the vectors a lot (mean cosine new-vs-old 0.53) but not the probe score, so a full re-embed is not obviously worthwhile; the bottleneck looks like the labels/task (binary left/right only: new 0.568 vs old 0.522, TF-IDF 0.568). Scrubbing party mentions before embedding (161/900 texts changed, cosine vs unscrubbed 0.996) gave binary scrubbed-new 0.558 ± 0.031 vs unscrubbed 0.568 ± 0.037 — mentions were not driving the score. The binary MLP in `test_model.py` trained on just the 600 scrubbed binary probe rows reached only 0.46 macro-F1 on its 90-row grouped test split (best epoch 14), well below the CV linear probe — 420 training rows is too few for that MLP. On a balanced 30,000-row scrubbed left/right re-embed (15k/class, 294 speakers) the same classifier reached test macro-F1 0.54 (accuracy 53.9%, speaker-grouped 21k/4.5k/4.5k split, best epoch 3; validation accuracy plateaued at 55–58% from epoch 1) — more data did not raise the ~0.55 ceiling seen in the probes. Treat the 2,048-token cap as a slight underestimate of embedding signal. Re-running with the downloaded `embed_v2.py` (model's own `encode()`, 8,192 tokens, fp32, batch-1; mean cosine vs the batched reimplementation above = 0.9996, so the two are the same method) gave new = 0.417 ± 0.023 — full length does not change the conclusion. The `retrieval` adapter at 2,048 tokens scored the same (0.423 ± 0.038) despite its vectors being nearly orthogonal to the classification ones (mean cosine 0.22): adapter and pooling choices change the geometry, not the party signal.

## Notes

- `--start-year` is inclusive and `--end-year` is exclusive.
- Existing yearly transcript files are skipped during downloads.
- Parquet datasets and Python cache files are ignored by Git.
