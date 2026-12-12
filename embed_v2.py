"""Embed transcripts with the model's native encode() semantics (v2).

Fixes relative to embedder.py (v1, used for transcript_embeddings.parquet):
- Adds the "Document: " prefix the adapters were trained with
  (prompt_name="document" in the model's own encode()).
- Uses last-token pooling (hidden state at the final non-pad token) instead
  of mean pooling, matching the model card's "Pooling Strategy: Last-token".

The classification adapter is kept by default (--adapter) so the change
isolated here is prefix + pooling; other adapters can be selected too.

Batches are formed after sorting by text length (dynamic padding), and the
vectors are restored to input order before writing.

With --scrub-party-mentions, party abbreviations and names found in the
input metadata are replaced by [PARTEI] in the text before embedding, so
the classifier cannot exploit in-text mentions like "Die SVP-Fraktion ...".
"""

import argparse
import re
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "jinaai/jina-embeddings-v5-text-nano"
DEFAULT_INPUT = Path("parlament_data/all_transcripts_de_cleaned.parquet")
DEFAULT_OUTPUT = Path("parlament_data/transcript_embeddings_v2.parquet")
METADATA_COLUMNS = (
    "ID",
    "MeetingDate",
    "MemberPartyName",
    "MemberPartyAbbreviation",
    "PersonNumber",
    "label",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed texts with Document-prefix + last-token pooling (v2)."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--adapter",
        default="classification",
        choices=["classification", "retrieval", "clustering", "text-matching"],
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Truncation length (default 8192; probe checks may use 2048).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--scrub-party-mentions",
        action="store_true",
        help="Replace party abbreviations/names in the text with [PARTEI] before embedding.",
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must not overwrite the input file")
    return args


def build_scrub_regex(df: pl.DataFrame):
    """Compile a word-boundary regex over party terms present in the metadata."""
    terms: set[str] = set()
    try:
        from test_model import PARTY_TO_CLASS_ALL

        for abbr in PARTY_TO_CLASS_ALL:
            terms.add(abbr)
            if abbr.isalpha():
                terms.add(abbr.upper())
    except ImportError:
        pass
    for col in ("MemberPartyAbbreviation", "MemberPartyName"):
        if col in df.columns:
            for value in df.get_column(col).drop_nulls().unique().to_list():
                value = str(value).strip()
                if len(value) >= 2:
                    terms.add(value)
                    if value.isalpha():
                        terms.add(value.upper())
    if not terms:
        return None
    left = r"(?<![0-9A-Za-zÄÖÜäöü])"
    right = r"(?![0-9A-Za-zÄÖÜäöü])"
    alternation = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return re.compile(f"{left}(?:{alternation}){right}")


def scrub_party_mentions(texts: list[str], pattern) -> tuple[list[str], int]:
    if pattern is None:
        return texts, 0
    cleaned = [pattern.sub("[PARTEI]", t) for t in texts]
    changed = sum(1 for a, b in zip(texts, cleaned) if a != b)
    return cleaned, changed


def load_model(adapter: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kwargs: dict[str, object] = {"trust_remote_code": True}
    use_flash = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
        and find_spec("flash_attn") is not None
    )
    if use_flash:
        kwargs["_attn_implementation"] = "flash_attention_2"
        kwargs["torch_dtype"] = torch.bfloat16
        print("Using FlashAttention-2 with bfloat16.")
    elif device.type == "cuda":
        kwargs["_attn_implementation"] = "sdpa"
        kwargs["torch_dtype"] = torch.bfloat16
        print(f"Using SDPA with bfloat16 on {device}.")
    else:
        print(f"Using default attention on {device}.")
    model = AutoModel.from_pretrained(MODEL_NAME, **kwargs)
    model.set_adapter(adapter)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return model, tokenizer, device


def embed_batch(texts, model, tokenizer, device, max_tokens):
    encoded = tokenizer(
        [f"Document: {t}" for t in texts],
        padding=True,
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
    mask = encoded["attention_mask"]
    last = mask.sum(dim=1) - 1
    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    return F.normalize(pooled, p=2, dim=1).float().cpu().numpy()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    df = pl.read_parquet(args.input)
    if "Text" not in df.columns:
        raise ValueError(f"Input must contain a Text column: {args.input}")
    df = df.filter(pl.col('Text').is_not_null() & (pl.col('Text').str.strip_chars() != ''))
    if args.limit is not None:
        df = df.head(args.limit)
    if df.is_empty():
        raise ValueError(f"No non-empty texts in {args.input}")
    texts = df.get_column("Text").to_list()
    if args.scrub_party_mentions:
        texts, changed = scrub_party_mentions(texts, build_scrub_regex(df))
        print(f"Scrubbed party mentions in {changed:,} / {len(texts):,} texts.")
    meta_cols = [c for c in METADATA_COLUMNS if c in df.columns]
    model, tokenizer, device = load_model(args.adapter)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 768), dtype=np.float32)
    with tqdm(total=len(texts), desc="Embedding (v2)", unit="text") as progress:
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            out = embed_batch([texts[i] for i in idx], model, tokenizer, device, args.max_tokens)
            vectors[idx] = out
            progress.update(len(idx))
    out_df = df.select(meta_cols).with_columns(pl.Series("embedding", vectors.tolist(), dtype=pl.List(pl.Float32)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(args.output)
    print(f"Embedding shape: {vectors.shape} (adapter={args.adapter}, max_tokens={args.max_tokens}, scrub_party_mentions={args.scrub_party_mentions})")
    print(f"Saved {len(texts):,} rows to {args.output}")


if __name__ == "__main__":
    main()
