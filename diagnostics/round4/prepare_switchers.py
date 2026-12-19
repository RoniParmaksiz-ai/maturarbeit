"""Build observed switcher events and CLEAN, normalized switcher speeches.

A transcript-level switch date is an interval: the first observed new-party
speech may occur well after the true change. Membership dates inside that
interval are preferred when available. We retain raw abbreviation changes,
flagging same-group relabellings separately from cross-group transitions.
"""
import json
import sys
from pathlib import Path

import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT))
sys.path.insert(0, str(OUT.parent / "round3"))
from common3 import DROP_CODES
from fetch_switchers import GROUP
from normalize import build_vocab, normalize_n1, normalize_n2
from scrub_v3 import build_patterns, load_lexicon_data, scrub_text, surname_regex


def group(a): return GROUP.get(a, a)


def main():
    meta = json.loads((OUT / "switcher_fetch_summary.json").read_text())
    if not meta["complete_for_candidates"]:
        raise RuntimeError("Candidate speaker fetch incomplete")
    a = pl.read_parquet(OUT / "candidate_switcher_speeches.parquet")
    # Discovery uses *all* nonempty local speeches, even government/presidency,
    # so the table is not conditional on the later CLEAN scoring restriction.
    valid = a.filter(pl.col("MemberPartyAbbreviation").is_not_null()
                     & (pl.col("MemberPartyAbbreviation").str.strip_chars() != "")
                     & pl.col("MeetingDate").is_not_null())
    people = valid.group_by("PersonNumber").agg(pl.col("MemberPartyAbbreviation").n_unique().alias("parties"))
    people = people.filter(pl.col("parties") > 1)["PersonNumber"].to_list()
    valid = valid.filter(pl.col("PersonNumber").is_in(people)).with_columns(
        pl.col("MeetingDate").str.to_date("%Y%m%d", strict=True).dt.strftime("%Y-%m-%d")
    ).sort(["PersonNumber", "MeetingDate", "ID"])
    history = pl.read_parquet(ROOT / "parlament_data/member_party_history_2000_2025_de.parquet")
    history_rows = history.to_dicts()
    byperson = {}
    for h in history_rows: byperson.setdefault(h["PersonNumber"], []).append(h)
    events = []
    substantive = []
    for key, frame in valid.partition_by("PersonNumber", as_dict=True).items():
        pid = key[0] if isinstance(key, tuple) else key
        rows = frame.to_dicts()
        names = byperson.get(pid, [])
        full_name = next(((str(h.get("FirstName") or "") + " " + str(h.get("LastName") or "")).strip()
                         for h in names if h.get("LastName")), "unknown")
        for i in range(1, len(rows)):
            old, new = rows[i-1], rows[i]
            if old["MemberPartyAbbreviation"] == new["MemberPartyAbbreviation"]: continue
            before, after = old["MemberPartyAbbreviation"], new["MemberPartyAbbreviation"]
            lo, hi = old["MeetingDate"][:10], new["MeetingDate"][:10]
            matching = []
            for h in names:
                date, party = h.get("DateJoining"), h.get("PartyAbbreviation")
                if date is not None and party == after and lo <= str(date)[:10] <= hi:
                    matching.append(str(date)[:10])
            when = min(matching) if matching else hi
            events.append({"speaker": int(pid), "name": full_name, "from_party": before, "to_party": after,
                "from_group": group(before), "to_group": group(after), "same_group_relabel": group(before) == group(after),
                "switch_date": when, "date_source": "membership joining" if matching else "first observed new-party speech",
                "last_old_speech": lo, "first_new_speech": hi, "same_day_ambiguous": lo == hi,
                "speeches_before": sum(r["MeetingDate"][:10] < when and r["MemberPartyAbbreviation"] == before for r in rows),
                "speeches_after": sum(r["MeetingDate"][:10] >= when and r["MemberPartyAbbreviation"] == after for r in rows)})
        # Some real switches (notably SVP -> BDP) pass through an independent
        # '-' spell. Bridge only that explicit code, not arbitrary parties.
        # Treat CVP/M-E and FDP/FDP-Liberale as within-group relabellings.
        partisan = [r for r in rows if r["MemberPartyAbbreviation"] != "-"]
        for i in range(1, len(partisan)):
            old, new = partisan[i-1], partisan[i]
            before, after = old["MemberPartyAbbreviation"], new["MemberPartyAbbreviation"]
            if group(before) == group(after): continue
            lo, hi = old["MeetingDate"][:10], new["MeetingDate"][:10]
            joining = sorted(str(h["DateJoining"])[:10] for h in names
                if h.get("DateJoining") is not None and group(h.get("PartyAbbreviation")) == group(after)
                and lo <= str(h["DateJoining"])[:10] <= hi)
            when = joining[0] if joining else hi
            substantive.append({"speaker": int(pid), "name": full_name, "from_party": before, "to_party": after,
                "from_group": group(before), "to_group": group(after), "switch_date": when,
                "date_source": "membership joining" if joining else "first observed new-party speech",
                "last_old_speech": lo, "first_new_speech": hi, "same_day_ambiguous": lo == hi,
                "independent_speeches_between": sum(lo <= r["MeetingDate"][:10] <= hi and r["MemberPartyAbbreviation"] == "-" for r in rows),
                "speeches_before": sum(r["MeetingDate"][:10] < when and group(r["MemberPartyAbbreviation"]) == group(before) for r in rows),
                "speeches_after": sum(r["MeetingDate"][:10] >= when and group(r["MemberPartyAbbreviation"]) == group(after) for r in rows)})
    if not events: raise RuntimeError("No observed party changes in fetched candidates")
    events_frame = pl.DataFrame(events)
    events_frame.write_csv(OUT / "switcher_events.csv")
    if substantive:
        pl.DataFrame(substantive).write_csv(OUT / "switcher_substantive_events.csv")
    valid.write_parquet(OUT / "observed_switcher_speeches.parquet")
    # Score every CLEAN local speech, including before/after parties and records
    # without a party code, for each observed switcher.
    all_ids = a.filter(pl.col("PersonNumber").is_in(people)).select("ID", "PersonNumber")
    source = pl.read_parquet(ROOT / "parlament_data/all_transcripts_de_cleaned.parquet",
        columns=["ID", "Text", "Function", "MeetingDate", "MemberPartyAbbreviation"])
    clean = source.join(all_ids, on="ID", how="inner", validate="1:1").filter(
        ~pl.col("Function").fill_null("").is_in(list(DROP_CODES)) & pl.col("Text").is_not_null()
        & (pl.col("Text").str.strip_chars() != "")).sort("ID")
    names, surnames = load_lexicon_data(); patterns, sre = build_patterns(names), surname_regex(surnames)
    vocab = build_vocab(pl.read_parquet(ROOT / "diagnostics/prepared_30k.parquet", columns=["Text"])["Text"])
    main_spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
    text = []
    for i, raw in enumerate(clean["Text"]):
        if i % 10000 == 0: print(f"scrub switcher texts {i}/{clean.height}", flush=True)
        if main_spec == "v3a":
            val = scrub_text(raw, patterns)[0]
        elif main_spec == "n3":
            val = normalize_n1(normalize_n2(scrub_text(raw, patterns, sre)[0]), vocab)
        else:
            raise ValueError(f"unsupported main spec {main_spec}")
        text.append(val)
    clean = clean.drop("Text").with_columns(pl.Series("text", text))
    clean.write_parquet(OUT / "switcher_texts_v4.parquet")
    print(f"observed switchers={len(people)}, transitions={len(events)}, CLEAN speeches={clean.height}; spec={main_spec}")


if __name__ == "__main__": main()
