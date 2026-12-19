"""Compare pooled and period-specific relative positions with paired bootstrap.

For each party/period, resample speakers within party. Reuse identical draws
for pooled and period scores so the difference has a paired CI. For trends,
resample each party's speakers once across all periods, preserving repeated
speakers over time. All relative positions use speech-weighted party means.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl

from summarize_placement import OUT, PERIODS, PARTIES, expanded, party_period_sums


def paired_boots(pool, period, seed=81):
    rng = np.random.default_rng(seed)
    means, boots, sizes = {}, {}, {}
    for party in PARTIES + ["SP_GPS"]:
        if party == "SP_GPS":
            f1 = pool.filter(pl.col("party_group").is_in(["SP", "GPS"])).with_columns(pl.lit(party).alias("party_group"))
            f2 = period.filter(pl.col("party_group").is_in(["SP", "GPS"])).with_columns(pl.lit(party).alias("party_group"))
        else:
            f1, f2 = pool, period
        s1, a, n = party_period_sums(f1, party)
        s2, b, n2 = party_period_sums(f2, party)
        if not s1: continue
        assert s1 == s2 and np.array_equal(n, n2), f"speaker/count mismatch {party}"
        draws = rng.integers(0, len(s1), size=(1000, len(s1)))
        denom = n.sum(axis=0)
        bd = n[draws].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            means[party] = (a.sum(axis=0)/denom, b.sum(axis=0)/denom)
            boots[party] = (a[draws].sum(axis=1)/bd, b[draws].sum(axis=1)/bd)
        sizes[party] = denom
    return means, boots, sizes


def quantile_or_nan(draw):
    finite = draw[np.isfinite(draw)]
    return (np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) >= 900 else [np.nan, np.nan]), len(finite)


def main():
    spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
    pooled = pl.read_parquet(OUT / f"placement_scores_{spec}.parquet").sort("ID")
    period = pl.concat([pl.read_parquet(OUT / f"period_scores_{p}.parquet") for p in PERIODS]).sort("ID")
    assert pooled["ID"].to_list() == period["ID"].to_list()
    assert pooled["PersonNumber"].to_list() == period["PersonNumber"].to_list()
    means, boots, sizes = paired_boots(pooled, period)
    rows, trends = [], []
    parties = ["GLP", "CVP", "Mitte", "BDP", "FDP", "EVP"]
    for anchor in ("SP", "SP_GPS"):
        for party in parties:
            if party not in means: continue
            with np.errstate(divide="ignore", invalid="ignore"):
                point = [(means[party][j]-means[anchor][j])/(means["SVP"][j]-means[anchor][j]) for j in (0,1)]
                boot = [(boots[party][j]-boots[anchor][j])/(boots["SVP"][j]-boots[anchor][j]) for j in (0,1)]
            for k, per in enumerate(PERIODS):
                ci0, n0 = quantile_or_nan(boot[0][:,k]); ci1, n1 = quantile_or_nan(boot[1][:,k])
                cid, nd = quantile_or_nan(boot[1][:,k] - boot[0][:,k])
                rows.append({"party":party,"period":per,"anchor":anchor,"speeches":sizes[party][k],
                    "pooled":point[0][k],"pooled_low":ci0[0],"pooled_high":ci0[1],
                    "period_model":point[1][k],"period_low":ci1[0],"period_high":ci1[1],
                    "period_minus_pooled":point[1][k]-point[0][k],"paired_low":cid[0],"paired_high":cid[1],
                    "valid_bootstraps":nd})
            valid = np.flatnonzero(np.isfinite(point[0]) & np.isfinite(point[1]))
            if len(valid) < 2: continue
            first, last = valid[0], valid[-1]
            t0, t1 = point[0][last]-point[0][first], point[1][last]-point[1][first]
            b0, b1 = boot[0][:,last]-boot[0][:,first], boot[1][:,last]-boot[1][:,first]
            c0, _ = quantile_or_nan(b0); c1, _ = quantile_or_nan(b1); cd, nd = quantile_or_nan(b1-b0)
            trends.append({"party":party,"anchor":anchor,"first_period":PERIODS[first],"last_period":PERIODS[last],
                "pooled_change":t0,"pooled_low":c0[0],"pooled_high":c0[1],
                "period_change":t1,"period_low":c1[0],"period_high":c1[1],
                "period_minus_pooled_change":t1-t0,"paired_low":cd[0],"paired_high":cd[1],"valid_bootstraps":nd})
    pl.DataFrame(rows).write_csv(OUT / "relative_period_comparison.csv")
    pl.DataFrame(trends).write_csv(OUT / "relative_trend_comparison.csv")
    metrics = [json.loads((OUT / f"period_metrics_{p}.json").read_text()) for p in PERIODS]
    (OUT / "period_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("wrote relative_period_comparison.csv, relative_trend_comparison.csv, period_metrics.json")


if __name__ == "__main__": main()
