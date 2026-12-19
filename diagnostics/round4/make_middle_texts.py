"""Create all CLEAN middle-party texts, including previously excluded switchers.

The complete ID-to-speaker mapping comes from the round-3 cache. We recompute
v3A and v3B from the original transcripts, then apply N1/N2/N3. An overlap
assertion verifies exact agreement with the round-3 v3A export.
"""
import sys
from collections import Counter
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "round3"))
from common3 import DROP_CODES
from middle_placement import MIDDLE_GROUPS
from normalize import build_vocab, normalize_n1, normalize_n2
from scrub_v3 import build_patterns, load_lexicon_data, scrub_text, surname_regex


def main():
    groups = {a: g for g, aa in MIDDLE_GROUPS.items() for a in aa}
    cleaned = pl.read_parquet(ROOT / "parlament_data/all_transcripts_de_cleaned.parquet",
        columns=["ID", "Text", "Function", "MemberPartyAbbreviation", "MeetingDate"])
    candidates = cleaned.filter(
        pl.col("MemberPartyAbbreviation").is_in(list(groups))
        & ~pl.col("Function").fill_null("").is_in(list(DROP_CODES))
        & pl.col("Text").is_not_null() & (pl.col("Text").str.strip_chars() != ""))
    cache = pl.read_parquet(OUT.parent / "round3/middle_speakers.parquet")
    assert cache["ID"].n_unique() == cache.height
    mid = candidates.join(cache, on="ID", how="left", validate="1:1")
    missing = mid["PersonNumber"].null_count()
    if missing:
        raise RuntimeError(f"{missing} middle speeches missing speaker mapping; cannot cross-fit safely")
    mid = mid.sort("ID")
    names, surnames = load_lexicon_data()
    patterns, sre = build_patterns(names), surname_regex(surnames)
    vocab = build_vocab(pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet", columns=["Text"])["Text"])
    rows = {"text_v3a": [], "text_v3b": [], "n1": [], "n2": [], "n3": [],
            "n1_repl": [], "n2_del": [], "n_tokens": []}
    for i, t in enumerate(mid["Text"]):
        if i % 10000 == 0:
            print(f"scrubbing middle speeches: {i}/{mid.height}", flush=True)
        a = scrub_text(t, patterns)[0]
        b = scrub_text(t, patterns, sre)[0]
        c1, c2 = Counter(), Counter()
        t1, t2 = normalize_n1(b, vocab, c1), normalize_n2(b, c2)
        for key, val in (("text_v3a", a), ("text_v3b", b), ("n1", t1), ("n2", t2),
                         ("n3", normalize_n1(t2, vocab)), ("n1_repl", sum(c1.values())),
                         ("n2_del", sum(c2.values())), ("n_tokens", len(b.split()))):
            rows[key].append(val)
    mid = mid.drop("Text").with_columns(
        pl.col("MemberPartyAbbreviation").replace_strict(groups).alias("party_group"),
        *[pl.Series(k, v) for k, v in rows.items()])
    previous = pl.read_parquet(OUT.parent / "round3/middle_party_data.parquet", columns=["ID", "text"])
    check = previous.join(mid.select("ID", "text_v3a"), on="ID", how="left", validate="1:1")
    assert check.height == previous.height and check["text_v3a"].null_count() == 0
    assert (check["text"] == check["text_v3a"]).all(), "v3A mismatch vs round 3"
    mid.write_parquet(OUT / "middle_texts_v4.parquet")
    print(f"wrote {mid.height} middle speeches, including {mid.height - previous.height} previously excluded; v3A matches round 3")


if __name__ == "__main__":
    main()
