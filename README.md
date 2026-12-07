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

Train a feed-forward classifier to predict a broad left/middle/right category from transcript embeddings. By default, it uses a reproducible random sample of 10,000 rows and a 70%/15%/15% train/validation/test split. The approximate Swiss-party grouping is defined in `test_model.py`; independent, missing, and unmapped party labels are excluded. It uses a ReLU hidden layer, Adam, and cross-entropy loss.

```fish
uv run --extra embeddings python test_model.py
```

Use `--all-data` to train on all rows with a mapped party label, or adjust `--sample-size`, `--epochs`, and `--seed`. Rare output classes with fewer than 10 selected rows are kept in training only. Checkpoints are saved under the Git-ignored `model_checkpoints/` directory after every epoch, along with the best-validation checkpoint. Resume from any epoch checkpoint; replace `RUN_DIRECTORY` below with the run folder printed by the training command:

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

## Notes

- `--start-year` is inclusive and `--end-year` is exclusive.
- Existing yearly transcript files are skipped during downloads.
- Parquet datasets and Python cache files are ignored by Git.
