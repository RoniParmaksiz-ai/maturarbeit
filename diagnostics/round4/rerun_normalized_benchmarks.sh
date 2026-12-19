#!/usr/bin/env bash
# Recompute results affected by changes to normalize.py; run from project root.
set -euo pipefail
uv run python diagnostics/round4/normalize.py
uv run python diagnostics/round4/make_middle_texts.py
for spec in n1 n2 n3; do
  for model in word12 wordchar; do
    uv run python diagnostics/round4/benchmark4.py --spec "$spec" --model "$model"
  done
done
uv run python diagnostics/round4/assemble_benchmark4.py
