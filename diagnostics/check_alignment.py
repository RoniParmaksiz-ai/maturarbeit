"""Diagnostics step 1c: alignment check.

Re-embeds 30 rows (5 per chunk, spread across chunk positions) using the
exact settings that produced transcript_embeddings_binary30k_scrubbed.parquet
(embed_v2.py: classification adapter, "Document: " prefix, last-token
pooling, max_tokens=2048, per-chunk party-mention scrubbing) and compares
cosine similarity to the stored vectors. PASS iff all cosines > 0.99.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import polars as pl

from embed_v2 import build_scrub_regex, embed_batch, load_model, scrub_party_mentions

POSITIONS = [0, 1234, 2499, 3765, 4999]
CHUNK_DIR = Path("parlament_data/binary_chunks")


def main() -> None:
    merged = pl.read_parquet("parlament_data/transcript_embeddings_binary30k_scrubbed.parquet")
    stored = np.asarray(merged.get_column("embedding").to_list(), dtype=np.float32)
    rows = []
    for ci in range(6):
        sample = pl.read_parquet(CHUNK_DIR / f"chunk_{ci:02d}.parquet")
        emb = pl.read_parquet(CHUNK_DIR / f"chunk_{ci:02d}_emb.parquet")
        assert sample.get_column("ID").to_list() == emb.get_column("ID").to_list(), f"chunk {ci} ID order mismatch"
        assert merged.slice(ci * 5000, 5000).get_column("ID").to_list() == sample.get_column("ID").to_list(), f"chunk {ci} merge order mismatch"
        regex = build_scrub_regex(sample)
        texts = [sample.get_column("Text")[p] for p in POSITIONS]
        scrubbed, _ = scrub_party_mentions(texts, regex)
        for pos, text in zip(POSITIONS, scrubbed):
            rows.append((ci, ci * 5000 + pos, int(sample.get_column("ID")[pos]), text))
    model, tokenizer, device = load_model("classification")
    vecs = embed_batch([r[3] for r in rows], model, tokenizer, device, 2048)
    out = []
    for (ci, gidx, tid, _), vec in zip(rows, vecs):
        cos = float(vec @ stored[gidx] / (np.linalg.norm(vec) * np.linalg.norm(stored[gidx])))
        out.append({"chunk": ci, "global_idx": gidx, "ID": tid, "cosine": cos})
        print(f"chunk {ci} idx {gidx} ID {tid}: cosine={cos:.6f}")
    pl.DataFrame(out).write_csv("diagnostics/alignment.csv")
    worst = min(o["cosine"] for o in out)
    print(f"\nmin cosine = {worst:.6f} -> {'PASS' if worst > 0.99 else 'FAIL'} (all 30 must be > 0.99)")


if __name__ == "__main__":
    main()
