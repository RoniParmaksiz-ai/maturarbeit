"""Round 3 step F (local): compare fine-tuned Colab probabilities vs the TF-IDF benchmark.

Usage:
  uv run python diagnostics/round3/compare_finetuned.py \
      --probs path/to/test_probs.csv [--middle-probs path/to/middle_probs.csv]

Reports test macro F1 [speaker-bootstrap CI], paired-bootstrap difference vs
the step-C benchmark (best scrub-v3 model), subgroup F1 (gender / period /
length quartile), and middle-party placement if middle probabilities are given.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round2"))

import numpy as np
import polars as pl

from common import bootstrap_ci, macro_f1, paired_bootstrap_ci
from common3 import OUT, load_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="CSV with ID,p_right (test probabilities from Colab)")
    ap.add_argument("--middle-probs", default=None, help="Optional CSV with ID,p_right for middle speeches")
    ap.add_argument("--benchmark-key", default="wordchar", help="Benchmark model key in probs_benchmark_best.npz")
    args = ap.parse_args()

    data = load_all()
    bench = np.load(OUT / "probs_benchmark_best.npz")
    te_idx = bench["test_idx"]
    bench_ids = data["ids"][te_idx]
    bench_p = bench[f"{args.benchmark_key}__test"]
    bench_by_id = {int(i): float(p) for i, p in zip(bench_ids, bench_p)}

    ft = pl.read_csv(args.probs)
    test_rows = pl.read_parquet(OUT / "colab_data.parquet").filter(pl.col("split") == "test")
    joined = test_rows.join(ft, on="ID", how="inner").with_columns(
        pl.col("ID").replace_strict(bench_by_id, default=None, return_dtype=pl.Float64).alias("p_bench")
    )
    print(f"matched {joined.height} test speeches with both fine-tuned and benchmark probs")
    y = np.array([0 if v == "left" else 1 for v in joined.get_column("label").to_list()])
    p_ft = joined.get_column("p_right").to_numpy(); p_bench = joined.get_column("p_bench").to_numpy()
    spk = joined.get_column("speaker").to_numpy()
    rng = np.random.default_rng(20261212)
    pred_ft = (p_ft >= 0.5).astype(int); pred_b = (p_bench >= 0.5).astype(int)
    f1_ft = macro_f1(y, pred_ft)
    ci = bootstrap_ci(y, pred_ft, spk, rng)
    print(f"fine-tuned test macro F1 = {f1_ft:.4f} [95% CI {ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"benchmark ({args.benchmark_key}) test macro F1 = {macro_f1(y, pred_b):.4f}")
    pci, _ = paired_bootstrap_ci(y, pred_ft, pred_b, spk, rng)
    print(f"paired diff (ft - benchmark) = {f1_ft - macro_f1(y, pred_b):+.4f} CI [{pci[0]:+.4f}, {pci[1]:+.4f}] "
          f"-> {'improvement' if pci[0] > 0 else 'no improvement'}")

    def subgroup(name, mask):
        if mask.sum() >= 20 and len(np.unique(y[mask])) == 2:
            print(f"  {name}: n={int(mask.sum())} F1={macro_f1(y[mask], pred_ft[mask]):.4f} (benchmark {macro_f1(y[mask], pred_b[mask]):.4f})")
    gender = joined.get_column("gender").to_numpy()
    for g in ("F", "M", "unknown"):
        subgroup(f"gender_{g}", gender == g)
    dates = joined.get_column("MeetingDate").to_list()
    from common3 import period_of
    periods = np.array([period_of(int(str(d)[:4])) for d in dates])
    for per in sorted(set(periods.tolist())):
        subgroup(f"period_{per}", periods == per)
    nchars = joined.get_column("n_chars").to_numpy()
    bounds = np.percentile(nchars, [25, 50, 75]); q = np.digitize(nchars, bounds) + 1
    for qi in (1, 2, 3, 4):
        subgroup(f"length_q{qi}", q == qi)

    if args.middle_probs:
        mid = pl.read_parquet(OUT / "middle_party_data.parquet")
        mp = pl.read_csv(args.middle_probs)
        pc = pl.col("p_right").clip(1e-6, 1 - 1e-6)
        m = mid.join(mp, on="ID", how="inner").with_columns((pc.log() - (1 - pc).log()).alias("logodds"))
        print("\nmiddle-party placement (mean log-odds, speaker bootstrap CI):")
        for g in sorted(m.get_column("label").unique().to_list()):
            sub = m.filter(pl.col("label") == g)
            lo = sub.get_column("logodds").to_numpy(); sp = sub.get_column("speaker").to_numpy()
            uniq = np.unique(sp); pos = {s: np.flatnonzero(sp == s) for s in uniq}
            boots = []
            for _ in range(1000):
                sampled = rng.choice(uniq, size=len(uniq), replace=True)
                boots.append(float(np.mean(np.concatenate([lo[pos[s]] for s in sampled]))))
            print(f"  {g}: n={sub.height} mean={lo.mean():+.2f} CI [{np.percentile(boots, 2.5):+.2f}, {np.percentile(boots, 97.5):+.2f}]")


if __name__ == "__main__":
    main()
