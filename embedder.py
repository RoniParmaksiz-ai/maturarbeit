"""Generate a small test batch of embeddings from cleaned German transcripts."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed a small batch of cleaned German parliamentary transcripts."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Cleaned transcript Parquet file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output embeddings Parquet file.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Maximum number of transcripts (default: 3).")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS, help="Minimum transcript length in characters.")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS, help="Maximum transcript length in characters.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.min_chars < 0 or args.max_chars < args.min_chars:
        parser.error("require 0 <= --min-chars <= --max-chars")
    return args


def load_small_transcripts(
    input_path: Path,
    limit: int,
    min_chars: int,
    max_chars: int,
) -> pl.DataFrame:
    """Choose a few non-empty, German transcript texts within the size limit."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Cleaned transcript file not found: {input_path}")

    columns = [
        "ID",
        "MeetingDate",
        "LanguageOfText",
        "Text",
        "MemberPartyName",
        "MemberPartyAbbreviation",
    ]
    transcripts = pl.read_parquet(input_path, columns=columns)
    selected = (
        transcripts.filter(
            (pl.col("LanguageOfText") == "DE")
            & pl.col("Text").is_not_null()
            & pl.col("Text").str.len_chars().is_between(min_chars, max_chars)
        )
        .head(limit)
    )
    if selected.is_empty():
        raise ValueError(
            f"No German transcripts between {min_chars} and {max_chars} characters in {input_path}"
        )
    return selected


def embed_texts(texts: list[str]) -> torch.Tensor:
    """Load Jina's classification adapter and return normalized mean-pooled vectors."""
    model_kwargs: dict[str, object] = {"trust_remote_code": True}
    use_flash_attention = (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and find_spec("flash_attn") is not None
    )
    if use_flash_attention:
        model_kwargs["_attn_implementation"] = "flash_attention_2"
        model_kwargs["torch_dtype"] = torch.bfloat16
        print("Using FlashAttention-2 with bfloat16.")
    else:
        print("FlashAttention-2 unavailable; using Transformers' default attention.")

    model = AutoModel.from_pretrained(MODEL_NAME, **model_kwargs)
    task = "classification"
    model.load_adapter(
        MODEL_NAME,
        adapter_name=task,
        subfolder=f"adapters/{task}",
        max_length=MAX_TOKENS,
    )
    model.set_adapter(task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_TOKENS,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        outputs = model(**encoded)

    mask = encoded["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
    pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return F.normalize(pooled, p=2, dim=1).cpu()


def main() -> None:
    args = parse_args()
    transcripts = load_small_transcripts(
        args.input,
        limit=args.limit,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    texts = transcripts.get_column("Text").to_list()
    print(f"Embedding {len(texts)} German transcripts ({args.min_chars}-{args.max_chars} characters each)...")

    embeddings = embed_texts(texts).numpy().astype(np.float32)
    output = transcripts.select(
        "ID", "MeetingDate", "MemberPartyName", "MemberPartyAbbreviation"
    ).with_columns(
        pl.Series("embedding", embeddings.tolist(), dtype=pl.List(pl.Float32))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(args.output)

    print(f"embeddings.shape: {embeddings.shape}")
    print(f"Saved {output.height} embedding rows to {args.output}")


if __name__ == "__main__":
    main()
