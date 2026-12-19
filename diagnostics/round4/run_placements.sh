#!/usr/bin/env bash
# Run from the project root after normalization, all benchmark fits, and
# middle text generation. Each output is written only after all five folds.
set -euo pipefail
test diagnostics/round4/benchmark4_summary.json -nt diagnostics/round4/normalized_texts.parquet
uv run python - <<'PY'
import polars as pl
m=pl.read_parquet('diagnostics/round4/middle_texts_v4.parquet')
assert {'party_group','PersonNumber','text_v3a','text_v3b','n1','n2','n3'} <= set(m.columns)
assert m.height == 52819 and m['PersonNumber'].null_count() == 0
PY
for spec in v3a v3b n1 n2 n3; do
  uv run python diagnostics/round4/crossfit_placement.py --spec "$spec"
done
uv run --with matplotlib python diagnostics/round4/summarize_placement.py
uv run --with matplotlib python diagnostics/round4/compare_spec_trends.py
for start in 1999 2003 2007 2011 2015 2019 2023; do
  uv run python diagnostics/round4/period_models.py --period "$start-$((start+4))"
done
uv run --with matplotlib python diagnostics/round4/compare_period_models.py
