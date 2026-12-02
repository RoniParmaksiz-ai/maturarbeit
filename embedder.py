"""Generate embeddings for every cleaned German parliamentary transcript."""

import argparse
import os
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "jinaai/jina-embeddings-v5-text-nano"
MAX_TOKENS = 8192
DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/transcript_embeddings.parquet")
DEFAULT_BATCHES = 3
DEFAULT_BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed all cleaned parliamentary transcripts in three dataset batches."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input transcript Parquet file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output embeddings Parquet file.")
    parser.add_argument("--batches", type=int, default=DEFAULT_BATCHES, help="Number of dataset chunks to process (default: 3).")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Transcripts per model inference batch, within each dataset chunk.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of transcripts; by default, embed all rows.")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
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


def main() -> None:
    args = parse_args()
    transcripts = load_transcripts(args.input, limit=args.limit)
    row_count = transcripts.height
    batch_count = min(args.batches, row_count)
    print(f"Embedding {row_count:,} transcripts in {batch_count} dataset batches...")

    model, tokenizer, device = load_model()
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

    # Write each dataset chunk as a temporary Parquet shard, then combine shards
    # into the requested output without keeping all vectors in memory at once.
    with tempfile.TemporaryDirectory(prefix="transcript-embeddings-", dir=args.output.parent) as temp_dir:
        shard_paths: list[Path] = []
        for batch_index in range(batch_count):
            start = batch_index * row_count // batch_count
            end = (batch_index + 1) * row_count // batch_count
            chunk = transcripts.slice(start, end - start)
            print(f"Dataset batch {batch_index + 1}/{batch_count}: rows {start + 1:,}-{end:,}")
            vectors = embed_texts(
                chunk.get_column("Text").to_list(),
                model,
                tokenizer,
                device,
                args.batch_size,
            )
            output_chunk = chunk.select(metadata_columns).with_columns(
                pl.Series("embedding", vectors, dtype=pl.List(pl.Float32))
            )
            shard_path = Path(temp_dir) / f"part-{batch_index:03d}.parquet"
            output_chunk.write_parquet(shard_path)
            shard_paths.append(shard_path)
            print(f"Saved temporary batch with {output_chunk.height:,} rows.")

        with tempfile.NamedTemporaryFile(
            prefix=f".{args.output.name}.",
            suffix=".tmp",
            dir=args.output.parent,
            delete=False,
        ) as temporary_output:
            temporary_output_path = Path(temporary_output.name)
        try:
            pl.scan_parquet(shard_paths).sink_parquet(temporary_output_path)
            os.replace(temporary_output_path, args.output)
        finally:
            temporary_output_path.unlink(missing_ok=True)

    print(f"Embedding shape: ({row_count}, {vectors.shape[1]})")
    print(f"Saved {row_count:,} embedding rows to {args.output}")


if __name__ == "__main__":
    main()
