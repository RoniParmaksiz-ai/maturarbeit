"""Round 2 step B: CLEAN dataset summary (drop government + presidency codes)."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from common import DROP_CODES, OUT, condition_indices, load_all


def main() -> None:
    data = load_all()
    summary = {"drop_codes": sorted(DROP_CODES), "splits": {}}
    for split_name, idx in data["split"].items():
        kept = condition_indices(data, "CLEAN")[("train_idx", "val_idx", "test_idx").index(split_name)]
        y = data["y"]
        entry = {
            "n_full": int(len(idx)), "n_clean": int(len(kept)), "n_dropped": int(len(idx) - len(kept)),
            "dropped_left": int((y[idx][~data["clean_mask"][idx]] == 0).sum()),
            "dropped_right": int((y[idx][~data["clean_mask"][idx]] == 1).sum()),
            "kept_left": int((y[kept] == 0).sum()), "kept_right": int((y[kept] == 1).sum()),
            "speakers_full": int(len(np.unique(data["speakers"][idx]))),
            "speakers_clean": int(len(np.unique(data["speakers"][kept]))),
        }
        summary["splits"][split_name] = entry
        print(split_name, entry)
        assert entry["kept_left"] > 0 and entry["kept_right"] > 0, f"{split_name} lost a whole class"
    per_code = {}
    for code in sorted(DROP_CODES):
        m = np.array([f == code for f in data["funcs"]])
        per_code[code] = {"n": int(m.sum()), "left": int((data["y"][m] == 0).sum()), "right": int((data["y"][m] == 1).sum())}
    summary["dropped_per_code"] = per_code
    (OUT / "clean_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote clean_summary.json")


if __name__ == "__main__":
    main()
