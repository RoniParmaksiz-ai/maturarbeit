"""Generate normalized embeddings for cleaned German parliamentary transcripts."""

import argparse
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
DEFAULT_OUTPUT = Path("parlament_data/transcript_embeddings_test.parquet")
DEFAULT_LIMIT = 3
DEFAULT_MIN_CHARS = 200
DEFAULT_MAX_CHARS = 1500
DEFAULT_BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed cleaned German parliamentary transcripts."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input transcript Parquet file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output embedding Parquet file.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Maximum transcripts to embed; omit for all matching rows.")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS, help="Minimum transcript length in characters.")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="Maximum transcript length in characters.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Number of transcripts embedded per batch.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.min_chars < 0 or args.max_chars < args.min_chars:
        parser.error("require 0 <= --min-chars <= --max-chars")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    return args


def load_transcripts(
    input_path: Path,
    limit: int | None,
    min_chars: int,
    max_chars: int,
) -> pl.DataFrame:
    """Load German non-empty transcripts in the requested character range."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned transcript file not found: {input_path}")

    transcripts = pl.read_parquet(input_path)
    if "Text" not in transcripts.columns:
        raise ValueError(f"Input file must contain a Text column: {input_path}")

    selected = transcripts.filter(
        pl.col("Text").is_not_null()
        & pl.col("Text").str.len_chars().is_between(min_chars, max_chars)
    )
    if "LanguageOfText" in selected.columns:
        selected = selected.filter(pl.col("LanguageOfText") == "DE")
    if limit is not None:
        selected = selected.head(limit)
    if selected.is_empty():
        raise ValueError(
            f"No German transcripts between {min_chars} and {max_chars} characters in {input_path}"
        )
    return selected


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
        adapter_kwargs={"subfolder": task},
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
    """Encode texts in batches and return normalized float32 vectors on CPU."""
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
    transcripts = load_transcripts(
        args.input,
        limit=args.limit,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    print(f"Embedding {len(transcripts)} German transcripts...")
    model, tokenizer, device = load_model()
    embeddings = embed_texts(
        transcripts.get_column("Text").to_list(),
        model,
        tokenizer,
        device,
        args.batch_size,
    )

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
    output = transcripts.select(metadata_columns).with_columns(
        pl.Series("embedding", embeddings.tolist(), dtype=pl.List(pl.Float32))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(args.output)
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved {output.height} embedding rows to {args.output}")


if __name__ == "__main__":
    main()
