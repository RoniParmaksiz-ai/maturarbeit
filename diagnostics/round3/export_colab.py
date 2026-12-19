"""Round 3 step E: export colab_data.parquet (CLEAN, scrub v3 A) and middle_party_data.parquet."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import polars as pl

from common3 import OUT, clean_indices, load_all
from scrub_v3 import build_patterns, load_lexicon_data, scrub_text


def main() -> None:
    data = load_all()
    idx = clean_indices(data)
    split_of = {}
    for name, ii in idx.items():
        for i in ii:
            split_of[i] = name.replace("_idx", "")
    rows = []
    for i in range(len(data["y"])):
        if i not in split_of:
            continue
        rows.append({
            "ID": int(data["ids"][i]), "text": data["text_a"][i],
            "label": "left" if data["y"][i] == 0 else "right",
            "speaker": int(data["speakers"][i]), "split": split_of[i],
            "Function": data["funcs"][i], "gender": data["gender"][i],
            "MeetingDate": data["meeting_date"][i], "n_chars": len(data["text_a"][i]),
        })
    colab = pl.DataFrame(rows).sort("ID")
    colab.write_parquet(OUT / "colab_data.parquet")
    print("colab_data:", colab.shape, colab.group_by(["split", "label"]).len().sort(["split", "label"]).to_dicts())

    # middle parties: scored IDs from step D
    scored = pl.read_parquet(OUT / "middle_scores.parquet", columns=["ID", "party_group", "PersonNumber", "MeetingDate"])
    root = Path(__file__).resolve().parents[2]
    cleaned = pl.read_parquet(root / "parlament_data/all_transcripts_de_cleaned.parquet", columns=["ID", "Text", "Function", "MemberPartyAbbreviation"])
    mid = cleaned.join(scored, on="ID", how="inner")
    full_names, _ = load_lexicon_data(); patterns = build_patterns(full_names)
    texts = [scrub_text(t, patterns)[0] for t in mid.get_column("Text").to_list()]
    gender = {i: ("F" if str(f).endswith("-F") else "M" if str(f).endswith("-M") else "unknown") for i, f in enumerate(mid.get_column("Function").fill_null("").to_list())}
    mid_out = pl.DataFrame({
        "ID": mid.get_column("ID"), "text": texts,
        "label": mid.get_column("party_group"), "speaker": mid.get_column("PersonNumber"),
        "split": pl.Series(["middle"] * mid.height),
        "Function": mid.get_column("Function").fill_null(""),
        "gender": [gender[i] for i in range(mid.height)],
        "MeetingDate": mid.get_column("MeetingDate"), "n_chars": [len(t) for t in texts],
    }).sort("ID")
    mid_out.write_parquet(OUT / "middle_party_data.parquet")
    print("middle_party_data:", mid_out.shape, mid_out.group_by("label").len().sort("label").to_dicts())
    print("wrote colab_data.parquet + middle_party_data.parquet")


if __name__ == "__main__":
    main()
