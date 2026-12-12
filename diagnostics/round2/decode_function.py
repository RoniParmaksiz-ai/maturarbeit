"""Round 2 step A: decode Function codes.

Per code: count per label, distinct speakers, median char length, 5 random
openings (first 200 chars, seed 7). Classifications (justified in REPORT2.md):
  member speech:          Mit-M, Mit-F, MIT-M, MIT-F, *, '', B
  presidency/procedural:  P-M, P-F, 1VP-M, 1VP-F, 2VP-M, 2VP-F
  government:             BR-M, BR-F, BPR-M, VPBR-M
  rapporteur:             (no code; rapporteur role is in the text, not coded)
Function is re-joined from all_transcripts_de_cleaned.parquet on ID and
asserted identical to prepared_30k.parquet's Function column.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import polars as pl

OUT = Path(__file__).resolve().parent
DECISIONS = {
    "Mit-M": ("member speech", "substantive debate speeches, both labels, median ~1.5k chars"),
    "Mit-F": ("member speech", "substantive debate speeches, median ~2k chars"),
    "MIT-M": ("member speech", "uppercase variant of Mit-M; substantive speeches"),
    "MIT-F": ("member speech", "uppercase variant of Mit-F; substantive speech"),
    "*": ("member speech", "substantive policy speeches, balanced labels, median ~2k chars"),
    "": ("member speech", "substantive policy speeches, balanced labels, median ~1.9k chars"),
    "B": ("member speech", "substantive debate speeches (median ~1.7k chars), both labels; openings are ordinary member interventions"),
    "P-M": ("presidency/procedural", "median ~200 chars; vote announcements, session procedure"),
    "P-F": ("presidency/procedural", "median ~140 chars; vote/session announcements"),
    "1VP-M": ("presidency/procedural", "median ~130 chars; withdrawals, votes, results announced"),
    "1VP-F": ("presidency/procedural", "median ~110 chars; withdrawals and procedural notes"),
    "2VP-M": ("presidency/procedural", "median ~110 chars; faction position announcements"),
    "2VP-F": ("presidency/procedural", "single row; code pattern is 2nd vice-presidency"),
    "BR-M": ("government", "Federal Council member speaking for the Bundesrat"),
    "BR-F": ("government", "Federal Council member speaking for the Bundesrat"),
    "BPR-M": ("government", "Bundespräsident (Federal Council member), substantive BR statements"),
    "VPBR-M": ("government", "Vizepräsident des Bundesrates; speaks as head of department (VBS)"),
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    prepared = pl.read_parquet(root / "diagnostics/prepared_30k.parquet", columns=["ID", "Text", "Function", "label", "PersonNumber", "CharLen"])
    cleaned = pl.read_parquet(root / "parlament_data/all_transcripts_de_cleaned.parquet", columns=["ID", "Function"])
    joined = prepared.drop("Function").join(cleaned, on="ID", how="left", suffix="_cleaned")
    assert joined.get_column("Function").fill_null("").to_list() == prepared.get_column("Function").fill_null("").to_list(), "Function join mismatch"
    rows, openings = [], {}
    for code in sorted(prepared.get_column("Function").fill_null("").unique().to_list()):
        sub = prepared.filter(pl.col("Function").fill_null("") == code)
        vc = {r["label"]: r["len"] for r in sub.group_by("label").len().iter_rows(named=True)}
        cls, why = DECISIONS[code]
        rows.append({
            "Function": code if code else "(empty)", "n_left": vc.get("left", 0), "n_right": vc.get("right", 0),
            "n_total": sub.height, "n_speakers": sub.get_column("PersonNumber").n_unique(),
            "median_chars": float(sub.get_column("CharLen").median()), "classification": cls, "justification": why,
        })
        samp = sub.sample(min(5, sub.height), shuffle=True, seed=7)
        openings[code] = [t[:200] for t in samp.get_column("Text").to_list()]
    pl.DataFrame(rows).sort("n_total", descending=True).write_csv(OUT / "function_table.csv")
    (OUT / "function_openings.json").write_text(json.dumps(openings, indent=2, ensure_ascii=False))
    (OUT / "function_decisions.json").write_text(json.dumps(DECISIONS, indent=2, ensure_ascii=False))
    print(pl.DataFrame(rows).sort("n_total", descending=True))
    print("wrote function_table.csv, function_openings.json, function_decisions.json")


if __name__ == "__main__":
    main()
