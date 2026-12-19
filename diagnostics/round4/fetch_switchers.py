"""Find potential party switchers and resolve their transcript speakers from OData.

The cleaned transcript file has no PersonNumber. Candidates come from BOTH
multi-party membership histories and the existing ID->speaker caches. We fetch
all transcript IDs for each candidate by PersonNumber and join by ID to the
local corpus; the network cache and completion list are saved incrementally.
Absence from these sources cannot prove no other switchers exist.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import polars as pl
from swissparlpy import SwissParlClient

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT.parent / "round3"))
from middle_placement import MIDDLE_GROUPS, LR_GROUPS

GROUP = {a: g for g, aa in {**MIDDLE_GROUPS, **LR_GROUPS}.items() for a in aa}


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="optional smoke-test maximum number to fetch")
    args = ap.parse_args()
    hist = pl.read_parquet(ROOT / "parlament_data/member_party_history_2000_2025_de.parquet")
    clean = pl.read_parquet(ROOT / "parlament_data/all_transcripts_de_cleaned.parquet",
        columns=["ID", "MeetingDate", "MemberPartyAbbreviation", "Function"])
    # Known maps from the two round-3 sources, with consistency assertion.
    a = pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet", columns=["ID", "PersonNumber"])
    b = pl.read_parquet(OUT.parent / "round3/middle_speakers.parquet")
    maps = [a, b]
    full_map_path = OUT / "all_cleaned_speakers.parquet"
    if full_map_path.exists():
        maps.append(pl.read_parquet(full_map_path).drop_nulls(subset=["PersonNumber"]))
    known = pl.concat(maps).unique()
    assert known.group_by("ID").agg(pl.col("PersonNumber").n_unique().alias("n"))["n"].max() == 1
    observed = clean.join(known, on="ID", how="inner").filter(
        pl.col("MemberPartyAbbreviation").is_not_null() & (pl.col("MemberPartyAbbreviation").str.strip_chars() != ""))
    candidates = set(hist.filter(pl.col("PartyAbbreviation").is_not_null() & (pl.col("PartyAbbreviation").str.strip_chars() != ""))
        .group_by("PersonNumber").agg(pl.col("PartyAbbreviation").n_unique().alias("n"))
        .filter(pl.col("n") > 1)["PersonNumber"].drop_nulls().to_list())
    candidates |= set(observed.group_by("PersonNumber").agg(pl.col("MemberPartyAbbreviation").n_unique().alias("n"))
        .filter(pl.col("n") > 1)["PersonNumber"].to_list())
    path = OUT / "switcher_person_transcript_cache.parquet"
    progress_path = OUT / "switcher_fetch_progress.json"
    cache = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema={"ID": pl.Int64, "PersonNumber": pl.Int64})
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"completed": [], "errors": {}}
    done = set(progress["completed"])
    pending = sorted(candidates - done)
    if args.limit is not None: pending = pending[:args.limit]
    print(f"candidates={len(candidates)}, already fetched={len(done)}, pending this run={len(pending)}", flush=True)
    client = SwissParlClient(backend="odata")
    for j, person in enumerate(pending, 1):
        try:
            rows = []
            # The local corpus is Language=DE. Without this filter, OData
            # repeats each ID in five languages and some 2,000-row pages fail.
            response = client.get_data("Transcript", filter=f"PersonNumber eq {int(person)} and Language eq 'DE'")
            expected = len(response)
            for row in response:
                if row.get("ID") is not None and row.get("PersonNumber") is not None:
                    if int(row["PersonNumber"]) != int(person):
                        raise ValueError("OData returned a different PersonNumber")
                    rows.append({"ID": int(row["ID"]), "PersonNumber": int(person)})
            if len({r["ID"] for r in rows}) != expected:
                raise ValueError(f"OData incomplete: expected {expected} unique IDs, got {len({r['ID'] for r in rows})}")
            if rows:
                cache = pl.concat([cache, pl.DataFrame(rows)], how="vertical_relaxed").unique()
            if cache.group_by("ID").agg(pl.col("PersonNumber").n_unique().alias("n"))["n"].max() not in (None, 1):
                raise ValueError("ID maps to multiple speakers")
            tmp = path.with_suffix(".tmp.parquet"); cache.write_parquet(tmp); os.replace(tmp, path)
            done.add(person); progress["completed"] = sorted(done); progress["errors"].pop(str(person), None)
            atomic_json(progress_path, progress)
            print(f"{j}/{len(pending)} person={person}: {len(rows)} transcript IDs", flush=True)
        except Exception as exc:
            progress["errors"][str(person)] = repr(exc); atomic_json(progress_path, progress)
            print(f"ERROR person={person}: {exc!r}", flush=True)
    complete = candidates <= done
    # Join on ID only, do not infer speaker from surname, party or date.
    all_known = pl.concat([known, cache]).unique()
    assert all_known.group_by("ID").agg(pl.col("PersonNumber").n_unique().alias("n"))["n"].max() == 1
    speeches = clean.join(all_known, on="ID", how="inner", validate="1:1")
    speeches = speeches.filter(pl.col("PersonNumber").is_in(sorted(candidates)))
    speeches.write_parquet(OUT / "candidate_switcher_speeches.parquet")
    unresolved = clean.join(known, on="ID", how="left").filter(pl.col("PersonNumber").is_null())
    unresolved_with_party = unresolved.filter(pl.col("MemberPartyAbbreviation").is_not_null() & (pl.col("MemberPartyAbbreviation").str.strip_chars() != ""))
    metadata = {"candidate_speakers": len(candidates), "complete_speakers": len(candidates & done),
                "unfetched": sorted(candidates-done), "errors": progress["errors"],
                "mapped_cleaned_speeches": speeches.height, "complete_for_candidates": complete,
                "unresolved_local_speeches": unresolved.height, "unresolved_speeches_with_party": unresolved_with_party.height,
                "coverage_caveat": "Unresolved transcript speakers cannot be assigned, even if a speaker has a switch elsewhere."}
    atomic_json(OUT / "switcher_fetch_summary.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    if args.limit is None and not complete:
        raise SystemExit("Incomplete switcher fetch; re-run to retry failures")


if __name__ == "__main__": main()
