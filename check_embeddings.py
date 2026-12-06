"""Check transcript embedding coverage and structural validity in resumable batches."""

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/transcript_embeddings.parquet")
METADATA_COLUMNS = (
    "ID",
    "MeetingDate",
    "MemberPartyName",
    "MemberPartyAbbreviation",
)
NORM_TOLERANCE = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate transcript embedding coverage in resumable batches."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--batch-size", type=int, default=1000,
        help="Rows to check per committed batch (default: 1000).",
    )
    parser.add_argument(
        "--max-batches", type=int, default=None,
        help="Stop after this many batches; rerun to continue.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Progress database (default: <output>.audit.sqlite).",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be at least 1")
    return args


def file_signature(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def get_lazy_frames(input_path: Path, output_path: Path):
    if not input_path.is_file():
        raise FileNotFoundError(f"Transcript file not found: {input_path}")
    if not output_path.is_file():
        raise FileNotFoundError(f"Embedding file not found: {output_path}")

    transcripts = pl.scan_parquet(input_path)
    transcript_columns = transcripts.collect_schema().names()
    if "Text" not in transcript_columns:
        raise ValueError(f"Input file has no Text column: {input_path}")
    metadata_columns = [c for c in METADATA_COLUMNS if c in transcript_columns]
    transcripts = transcripts.filter(
        pl.col("Text").is_not_null() & (pl.col("Text").str.strip_chars() != "")
    ).select(metadata_columns)

    embeddings = pl.scan_parquet(output_path)
    embedding_columns = embeddings.collect_schema().names()
    missing = [c for c in metadata_columns + ["embedding"] if c not in embedding_columns]
    if missing:
        raise ValueError(f"Embedding file is missing required columns: {missing}")
    embeddings = embeddings.select(metadata_columns + ["embedding"])
    return transcripts, embeddings, metadata_columns


def initialize_checkpoint(
    connection: sqlite3.Connection, configuration: str
) -> int:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS audit_metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS audit_issues "
        "(row_index INTEGER NOT NULL, category TEXT NOT NULL, detail TEXT NOT NULL, "
        "PRIMARY KEY (row_index, category))"
    )
    saved = connection.execute(
        "SELECT value FROM audit_metadata WHERE key = 'configuration'"
    ).fetchone()
    if saved is None:
        connection.execute(
            "INSERT INTO audit_metadata (key, value) VALUES ('configuration', ?)",
            (configuration,),
        )
        connection.execute(
            "INSERT INTO audit_metadata (key, value) VALUES ('next_row', '0')"
        )
        connection.commit()
    elif saved[0] != configuration:
        raise ValueError(
            "The audit checkpoint belongs to different input/output files. "
            "Move or delete the checkpoint to start a fresh audit."
        )
    row = connection.execute(
        "SELECT value FROM audit_metadata WHERE key = 'next_row'"
    ).fetchone()
    return int(row[0])


def record_issue(
    connection: sqlite3.Connection, row_index: int, category: str, detail: str
) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO audit_issues (row_index, category, detail) "
        "VALUES (?, ?, ?)",
        (row_index, category, detail),
    )


def validate_batch(
    transcripts: pl.LazyFrame,
    embeddings: pl.LazyFrame,
    metadata_columns: list[str],
    start: int,
    size: int,
    connection: sqlite3.Connection,
) -> None:
    input_batch = transcripts.slice(start, size).collect()
    output_batch = embeddings.slice(start, size).collect()
    if input_batch.height != output_batch.height:
        raise RuntimeError(
            f"Batch at row {start} has mismatched row counts: "
            f"input={input_batch.height}, embeddings={output_batch.height}."
        )

    for column in metadata_columns:
        expected = input_batch.get_column(column).to_list()
        actual = output_batch.get_column(column).to_list()
        for offset, (left, right) in enumerate(zip(expected, actual)):
            if left != right:
                record_issue(
                    connection,
                    start + offset,
                    "metadata_mismatch",
                    f"{column}: input={left!r}, embedding={right!r}",
                )

    vectors = output_batch.get_column("embedding").to_list()
    dimension_row = connection.execute(
        "SELECT value FROM audit_metadata WHERE key = 'vector_dimension'"
    ).fetchone()
    dimension = int(dimension_row[0]) if dimension_row else None
    for offset, vector in enumerate(vectors):
        row_index = start + offset
        if vector is None:
            record_issue(connection, row_index, "invalid_vector", "embedding is null")
            continue
        try:
            values = np.asarray(vector, dtype=np.float32)
        except (TypeError, ValueError):
            record_issue(connection, row_index, "invalid_vector", "not a numeric vector")
            continue
        if values.ndim != 1 or values.size == 0:
            record_issue(
                connection, row_index, "invalid_vector", f"invalid shape {values.shape}"
            )
            continue
        if dimension is None:
            dimension = int(values.size)
            connection.execute(
                "INSERT OR REPLACE INTO audit_metadata (key, value) "
                "VALUES ('vector_dimension', ?)",
                (str(dimension),),
            )
        if values.size != dimension:
            record_issue(
                connection,
                row_index,
                "invalid_vector",
                f"dimension {values.size}; expected {dimension}",
            )
            continue
        if not np.isfinite(values).all():
            record_issue(connection, row_index, "invalid_vector", "contains NaN or infinity")
            continue
        norm = float(np.linalg.norm(values))
        if not math.isfinite(norm) or abs(norm - 1.0) > NORM_TOLERANCE:
            record_issue(
                connection,
                row_index,
                "invalid_vector",
                f"L2 norm {norm:.6g}; expected 1 ± {NORM_TOLERANCE}",
            )


def main() -> None:
    args = parse_args()
    transcripts, embeddings, metadata_columns = get_lazy_frames(args.input, args.output)
    input_count = transcripts.select(pl.len()).collect().item()
    output_count = embeddings.select(pl.len()).collect().item()
    if input_count != output_count:
        raise ValueError(
            f"Row-count mismatch: {input_count:,} non-empty transcripts, "
            f"{output_count:,} embedding rows."
        )

    checkpoint_path = args.checkpoint or args.output.with_suffix(
        args.output.suffix + ".audit.sqlite"
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    configuration = json.dumps(
        {
            "input": file_signature(args.input),
            "output": file_signature(args.output),
            "input_rows": input_count,
            "metadata_columns": metadata_columns,
            "norm_tolerance": NORM_TOLERANCE,
        },
        sort_keys=True,
    )

    with sqlite3.connect(checkpoint_path) as connection:
        next_row = initialize_checkpoint(connection, configuration)
        if next_row > input_count:
            raise RuntimeError("Audit checkpoint is beyond the end of the input.")
        batches_this_run = 0
        with tqdm(
            total=input_count,
            initial=next_row,
            desc="Checking embedding rows",
            unit="row",
        ) as progress:
            while next_row < input_count:
                if args.max_batches is not None and batches_this_run >= args.max_batches:
                    break
                size = min(args.batch_size, input_count - next_row)
                validate_batch(
                    transcripts,
                    embeddings,
                    metadata_columns,
                    next_row,
                    size,
                    connection,
                )
                next_row += size
                connection.execute(
                    "UPDATE audit_metadata SET value = ? WHERE key = 'next_row'",
                    (str(next_row),),
                )
                connection.commit()
                batches_this_run += 1
                progress.update(size)

        issue_counts = connection.execute(
            "SELECT category, COUNT(*) FROM audit_issues GROUP BY category ORDER BY category"
        ).fetchall()
        issue_total = sum(count for _, count in issue_counts)
        dimension_row = connection.execute(
            "SELECT value FROM audit_metadata WHERE key = 'vector_dimension'"
        ).fetchone()

    print(f"Checked {next_row:,} of {input_count:,} transcript rows.")
    print(f"Embedding dimension: {dimension_row[0] if dimension_row else 'unknown'}")
    if issue_counts:
        print("Issues found:")
        for category, count in issue_counts:
            print(f"  {category}: {count:,}")
    elif next_row == input_count:
        print("All rows passed the metadata and vector integrity checks.")
    else:
        print("No issues found in checked rows so far.")
    if next_row == input_count:
        print(f"Audit complete. Checkpoint: {checkpoint_path}")
    else:
        print(f"Stopped after this run. Rerun to continue. Checkpoint: {checkpoint_path}")
    if issue_total:
        print(
            "Issue details are recorded by row in the SQLite checkpoint "
            "(table: audit_issues)."
        )


if __name__ == "__main__":
    main()
