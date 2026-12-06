"""Generate embeddings for every cleaned German parliamentary transcript."""

import argparse
import json
import os
import sqlite3
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "jinaai/jina-embeddings-v5-text-nano"
MAX_TOKENS = 8192
DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/transcript_embeddings.parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed transcripts one at a time with a resumable progress bar."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input transcript Parquet file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output embeddings Parquet file.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of transcripts; by default, embed all rows.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must not overwrite the input file")
    return args


def load_transcripts(input_path: Path, limit: int | None) -> pl.DataFrame:
    """Load all non-empty transcript texts, preserving their metadata columns."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned transcript file not found: {input_path}")

    transcripts = pl.read_parquet(input_path)
    if "Text" not in transcripts.columns:
        raise ValueError(f"Input file must contain a Text column: {input_path}")
    transcripts = transcripts.filter(
        pl.col("Text").is_not_null() & (pl.col("Text").str.strip_chars() != "")
    )
    if limit is not None:
        transcripts = transcripts.head(limit)
    if transcripts.is_empty():
        raise ValueError(f"No non-empty transcript texts found in {input_path}")
    return transcripts


def load_model() -> tuple[AutoModel, AutoTokenizer, torch.device]:
    """Load the classification adapter, using FlashAttention when available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs: dict[str, object] = {"trust_remote_code": True}
    use_flash_attention = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and find_spec("flash_attn") is not None
    )
    if use_flash_attention:
        model_kwargs["_attn_implementation"] = "flash_attention_2"
        model_kwargs["torch_dtype"] = torch.bfloat16
        print("Using FlashAttention-2 with bfloat16.")
    else:
        print(f"Using default attention on {device}.")

    model = AutoModel.from_pretrained(MODEL_NAME, **model_kwargs)
    task = "classification"
    model.load_adapter(
        MODEL_NAME,
        adapter_name=task,
        subfolder=f"adapters/{task}",
        max_length=MAX_TOKENS,
    )
    model.set_adapter(task)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return model, tokenizer, device


def embed_texts(
    texts: list[str],
    model: AutoModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Encode texts in small inference batches and return normalized CPU vectors."""
    batches: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            ).to(device)
            outputs = model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).to(
                outputs.last_hidden_state.dtype
            )
            pooled = (outputs.last_hidden_state * mask).sum(dim=1)
            pooled = pooled / mask.sum(dim=1).clamp_min(1)
            batches.append(F.normalize(pooled, p=2, dim=1).float().cpu())
    return torch.cat(batches, dim=0).numpy().astype(np.float32, copy=False)


def checkpoint_configuration(input_path: Path, limit: int | None, row_count: int) -> str:
    stat = input_path.stat()
    return json.dumps(
        {
            "input": str(input_path.resolve()),
            "input_size": stat.st_size,
            "input_mtime_ns": stat.st_mtime_ns,
            "limit": limit,
            "row_count": row_count,
            "model": MODEL_NAME,
            "max_tokens": MAX_TOKENS,
        },
        sort_keys=True,
    )


def initialize_checkpoint(connection: sqlite3.Connection, configuration: str) -> None:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS checkpoint_metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS embeddings "
        "(row_index INTEGER PRIMARY KEY, vector BLOB NOT NULL)"
    )
    saved_configuration = connection.execute(
        "SELECT value FROM checkpoint_metadata WHERE key = 'configuration'"
    ).fetchone()
    if saved_configuration is None:
        connection.execute(
            "INSERT INTO checkpoint_metadata (key, value) VALUES ('configuration', ?)",
            (configuration,),
        )
        connection.commit()
    elif saved_configuration[0] != configuration:
        raise ValueError(
            "The existing embedding checkpoint was created for different input/settings. "
            "Move or delete the checkpoint file to start a fresh run."
        )


def write_output(
    transcripts: pl.DataFrame,
    metadata_columns: list[str],
    connection: sqlite3.Connection,
    output_path: Path,
) -> int:
    """Build the final Parquet file from committed vectors in bounded chunks."""
    row_count = transcripts.height
    shard_size = 1000
    with tempfile.TemporaryDirectory(
        prefix="transcript-embeddings-", dir=output_path.parent
    ) as temp_dir:
        shard_paths: list[Path] = []
        for shard_index, start in enumerate(range(0, row_count, shard_size)):
            end = min(start + shard_size, row_count)
            rows = connection.execute(
                "SELECT vector FROM embeddings WHERE row_index >= ? AND row_index < ? "
                "ORDER BY row_index",
                (start, end),
            ).fetchall()
            if len(rows) != end - start:
                raise RuntimeError(f"Checkpoint is missing embeddings for rows {start}-{end - 1}.")
            vectors = np.stack(
                [np.frombuffer(vector, dtype=np.float32) for (vector,) in rows]
            )
            chunk = transcripts.slice(start, end - start)
            output_chunk = (
                chunk.select(metadata_columns).with_columns(
                    pl.Series("embedding", vectors, dtype=pl.List(pl.Float32))
                )
                if metadata_columns
                else pl.DataFrame(
                    {"embedding": vectors.tolist()},
                    schema={"embedding": pl.List(pl.Float32)},
                )
            )
            shard_path = Path(temp_dir) / f"part-{shard_index:06d}.parquet"
            output_chunk.write_parquet(shard_path)
            shard_paths.append(shard_path)

        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary_output:
            temporary_output_path = Path(temporary_output.name)
        try:
            pl.scan_parquet(shard_paths).sink_parquet(temporary_output_path)
            os.replace(temporary_output_path, output_path)
        finally:
            temporary_output_path.unlink(missing_ok=True)
    return vectors.shape[1]


def main() -> None:
    args = parse_args()
    transcripts = load_transcripts(args.input, limit=args.limit)
    row_count = transcripts.height
    metadata_columns = [
        column
        for column in (
            "ID",
            "MeetingDate",
            "MemberPartyName",
            "MemberPartyAbbreviation",
        )
        if column in transcripts.columns
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output.with_suffix(args.output.suffix + ".progress.sqlite")
    configuration = checkpoint_configuration(args.input, args.limit, row_count)

    with sqlite3.connect(checkpoint_path) as connection:
        initialize_checkpoint(connection, configuration)
        completed = connection.execute(
            "SELECT COUNT(*), COALESCE(MIN(row_index), -1), COALESCE(MAX(row_index), -1) "
            "FROM embeddings"
        ).fetchone()
        completed_count, first_completed_index, last_completed_index = completed
        if (
            completed_count != last_completed_index + 1
            or (completed_count > 0 and first_completed_index != 0)
        ):
            raise RuntimeError("Checkpoint rows are not sequential; refusing to resume it.")
        if completed_count > row_count:
            raise RuntimeError("Checkpoint contains more rows than the current input.")

        if completed_count < row_count:
            model, tokenizer, device = load_model()
            texts = transcripts.get_column("Text")
            with tqdm(
                total=row_count,
                initial=completed_count,
                desc="Embedding transcripts",
                unit="transcript",
            ) as progress:
                for row_index in range(completed_count, row_count):
                    # Each transcript is encoded and committed separately. If the
                    # process stops, the next run resumes at the first unfinished row.
                    vector = embed_texts(
                        [texts[row_index]], model, tokenizer, device, batch_size=1
                    )[0]
                    connection.execute(
                        "INSERT INTO embeddings (row_index, vector) VALUES (?, ?)",
                        (row_index, vector.tobytes()),
                    )
                    connection.commit()
                    progress.update(1)

        vector_size = write_output(
            transcripts, metadata_columns, connection, args.output
        )

    print(f"Embedding shape: ({row_count}, {vector_size})")
    print(f"Saved {row_count:,} embedding rows to {args.output}")
    print(f"Resume checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
