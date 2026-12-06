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

## Transcript data

Download German transcript records for a year range. The end year is exclusive. With no year options, the command downloads 2000–2025 (skipping yearly files already present) and builds the cleaned training dataset:

```fish
uv run python training_data.py download
```

For a smaller range:

```fish
uv run python training_data.py download --start-year 2001 --end-year 2002
```

Yearly source files are saved as `parlament_data/transcripts_<year>.parquet`. The cleaned training dataset is `parlament_data/all_transcripts_de_cleaned.parquet`. It contains records whose transcript text is marked German (`LanguageOfText == DE`), strips HTML-like tags and editorial markers, excludes empty records and identified test-system placeholders, removes speaker names/person numbers/parliamentary-group fields, excludes transcripts longer than 29,000 characters, and adds the party name, abbreviation, and membership dates active at the transcript time. The original yearly files are kept unchanged so the dataset can be reprocessed; use the `process` command to rebuild the cleaned file from them without re-downloading:

```fish
uv run python training_data.py process
```

Show five transcript samples from the cleaned dataset:

```fish
uv run python training_data.py samples --n 5
```

Read samples from a specific Parquet file instead:

```fish
uv run python training_data.py samples --file parlament_data/transcripts_2001.parquet --n 5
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
