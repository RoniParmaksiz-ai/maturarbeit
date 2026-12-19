"""Resolve the cleaned corpus's speaker IDs, without downloading transcript text.

Keyset-paginate public Swiss Parliament OData, selecting only ID and
PersonNumber for German-language transcript variants. Checkpoint each page in
round4/speaker_pages. Remote data can change since the local snapshot: report
all missing or null identities rather than guessing.
"""
import json
import time
from pathlib import Path

import polars as pl
import requests

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
URL = "https://ws.parlament.ch/odata.svc/Transcript"


def main():
    ids = pl.read_parquet(ROOT / "parlament_data/all_transcripts_de_cleaned.parquet", columns=["ID"])
    assert ids["ID"].n_unique() == ids.height
    wanted = set(ids["ID"].to_list()); lo, hi = min(wanted), max(wanted)
    pages = OUT / "speaker_pages"; pages.mkdir(exist_ok=True)
    existing = sorted(pages.glob("page_*.parquet"))
    if existing:
        prev = pl.concat([pl.read_parquet(p) for p in existing])
        assert prev["ID"].n_unique() == prev.height
        cursor = prev["ID"].max()
    else:
        cursor = lo-1
    session = requests.Session()
    print(f"requesting ID>{cursor} through {hi}; {len(existing)} cached pages",flush=True)
    while cursor < hi:
        params = {"$format":"json", "$select":"ID,PersonNumber", "$orderby":"ID", "$top":"1000",
                  "$filter":f"Language eq 'DE' and LanguageOfText eq 'DE' and ID gt {cursor} and ID le {hi}"}
        for attempt in range(5):
            try:
                response = session.get(URL,params=params,timeout=90); response.raise_for_status()
                payload = response.json()["d"]
                rows = payload if isinstance(payload,list) else payload["results"]
                break
            except Exception:
                if attempt == 4: raise
                time.sleep(2**attempt)
        if not rows: break
        frame = pl.DataFrame({"ID":pl.Series([int(r["ID"]) for r in rows],dtype=pl.Int64),
                              "PersonNumber":pl.Series([r.get("PersonNumber") for r in rows],dtype=pl.Int64)})
        assert frame["ID"].is_sorted() and frame["ID"].n_unique()==frame.height and frame["ID"].min()>cursor
        cursor = frame["ID"].max()
        path = pages / f"page_{cursor:012d}.parquet"; frame.write_parquet(path)
        if len(existing)%20 == 0: print(f"  page {len(existing)+1}; through ID {cursor}",flush=True)
        existing.append(path)
    allrows = pl.concat([pl.read_parquet(p) for p in sorted(pages.glob('page_*.parquet'))])
    assert allrows["ID"].n_unique()==allrows.height
    mapped = ids.join(allrows,on="ID",how="left",validate="1:1")
    old = pl.concat([pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet",columns=["ID","PersonNumber"]),
                     pl.read_parquet(OUT.parent / "round3/middle_speakers.parquet")]).unique()
    assert old.group_by("ID").agg(pl.col("PersonNumber").n_unique().alias("n"))["n"].max()==1
    check = old.join(mapped,on="ID",how="inner",suffix="_new")
    conflicts = check.filter(pl.col("PersonNumber_new").is_not_null() & (pl.col("PersonNumber") != pl.col("PersonNumber_new")))
    if conflicts.height:
        conflicts.write_csv(OUT / "speaker_conflicts.csv")
        raise RuntimeError(f"{conflicts.height} speaker mapping conflicts; see speaker_conflicts.csv")
    # Preserve verified historical values when current API has no speaker.
    mapped = mapped.join(old,on="ID",how="left",suffix="_old").with_columns(
        pl.coalesce("PersonNumber","PersonNumber_old").alias("PersonNumber")).drop("PersonNumber_old")
    mapped.write_parquet(OUT / "all_cleaned_speakers.parquet")
    report={"local_transcripts":ids.height,"resolved":mapped.height-mapped["PersonNumber"].null_count(),
            "unresolved":mapped["PersonNumber"].null_count(),"api_records":allrows.height,
            "api_id_min":allrows["ID"].min(),"api_id_max":allrows["ID"].max(),
            "cached_historical_fallback":check["PersonNumber_new"].null_count(),"conflicts":conflicts.height,
            "caveat":"Current OData metadata may differ from the local transcript snapshot; unresolved speakers cannot be searched for switches."}
    (OUT / "all_cleaned_speaker_coverage.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
