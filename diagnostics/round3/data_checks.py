"""Round 3 step B: */empty decision evidence, gender shares, label share by year/period."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from common3 import OUT, clean_indices, load_all

COMM_RE = re.compile(r"(für die Kommission|im Namen der Kommission|Berichterstatter(in)?|Sprecher(in)? der Kommission)", re.IGNORECASE)


def main() -> None:
    data = load_all(); df = data["df"]
    comm = np.array([bool(COMM_RE.search(t)) for t in data["texts_raw"]])
    grp = np.array(["star_empty" if f in ("*", "") else "Mit" if f.startswith("Mit-") or f.startswith("MIT-") else "other" for f in data["funcs"]])
    rows = []
    for yr in sorted(set(data["year"].tolist())):
        m = data["year"] == yr
        row = {"year": int(yr), "n": int(m.sum())}
        for g in ("star_empty", "Mit", "other"):
            mm = m & (grp == g)
            row[f"n_{g}"] = int(mm.sum())
            row[f"share_{g}"] = float(mm.sum() / m.sum()) if m.sum() else 0
            row[f"comm_{g}"] = float(comm[mm].mean()) if mm.sum() else 0
            row[f"medlen_{g}"] = float(np.median(data["charlen"][mm])) if mm.sum() else None
        rows.append(row)
    pl.DataFrame(rows).write_csv(OUT / "star_empty_by_year.csv")
    overall = {}
    for g in ("star_empty", "Mit", "other"):
        mm = grp == g
        overall[g] = {"n": int(mm.sum()), "comm_share": float(comm[mm].mean()), "median_chars": float(np.median(data["charlen"][mm]))}
    # gender shares per label and split (source: Function suffix validated vs history first names in round-3 exploration)
    gender_stats = {}
    splits = clean_indices(data)
    for lab, labname in ((0, "left"), (1, "right")):
        m = data["y"] == lab
        known = m & (data["gender"] != "unknown")
        gender_stats[labname] = {
            "n": int(m.sum()), "n_female": int((m & (data["gender"] == "F")).sum()),
            "n_male": int((m & (data["gender"] == "M")).sum()), "n_unknown": int((m & (data["gender"] == "unknown")).sum()),
            "female_share_all": float((m & (data["gender"] == "F")).sum() / m.sum()),
            "female_share_known": float((known & (data["gender"] == "F")).sum() / known.sum()),
        }
    for sname, idx in splits.items():
        for labname, lab in (("left", 0), ("right", 1)):
            m = data["y"][idx] == lab
            known = m & (data["gender"][idx] != "unknown")
            gender_stats[f"{sname}_{labname}"] = {"n": int(m.sum()), "female_share_known": float((data["gender"][idx][known] == "F").mean()) if known.sum() else None}
    # label share by year and period
    by_year = pl.DataFrame({"year": data["year"], "left": data["y"] == 0}).group_by("year").agg(pl.col("left").mean().alias("left_share"), pl.len().alias("n")).sort("year")
    by_year.write_csv(OUT / "label_share_by_year.csv")
    by_period = pl.DataFrame({"period": data["period"], "left": data["y"] == 0}).group_by("period").agg(pl.col("left").mean().alias("left_share"), pl.len().alias("n")).sort("period")
    by_period.write_csv(OUT / "label_share_by_period.csv")
    out = {"star_empty_by_year": rows, "overall_by_group": overall, "gender": gender_stats,
           "decision_star_empty": "KEEP: */empty is the pre-2004 coding regime (790/794 rows in 2000 are star/empty; Mit codes appear from 2003/04). Dropping them would delete ~99% of 2000-2002 data and bias period analyses. Texts are substantive member speeches (median ~2k chars); commission-pattern share is higher (5.9% vs 1.1% for Mit) but small in absolute terms.",
           "gender_source": "Function suffix (-F female / -M male), validated against first names in member_party_history (all -F speakers have female first names, -M male in top lists); */empty/B rows are gender-unknown."}
    (OUT / "data_checks.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(overall, indent=2))
    print(json.dumps(gender_stats, indent=2))
    print(by_period)


if __name__ == "__main__":
    main()
