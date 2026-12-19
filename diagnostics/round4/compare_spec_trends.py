"""Paired speaker-bootstrap change in anchored trends across specifications.

Each spec uses its validation-selected model/C. Ratios mitigate score scale
changes but model/regularization and vocabulary can still differ; differences
are a sensitivity analysis, not a causal estimate of language's contribution.
"""
import numpy as np
import polars as pl
from compare_period_models import OUT, PERIODS, paired_boots, quantile_or_nan


def main():
    contrasts = [("v3a","v3b"),("v3b","n1"),("v3b","n2"),("v3b","n3"),("v3a","n3")]
    frames = {s:pl.read_parquet(OUT / f"placement_scores_{s}.parquet").sort("ID") for s in ["v3a","v3b","n1","n2","n3"]}
    rows=[]
    for first_spec, second_spec in contrasts:
        a,b=frames[first_spec],frames[second_spec]
        assert a["ID"].to_list()==b["ID"].to_list()
        means,boots,_=paired_boots(a,b,seed=81)
        for anchor in ("SP","SP_GPS"):
            for party in ("GLP","CVP","Mitte","BDP","FDP","EVP"):
                if party not in means: continue
                with np.errstate(divide="ignore",invalid="ignore"):
                    point=[(means[party][j]-means[anchor][j])/(means["SVP"][j]-means[anchor][j]) for j in (0,1)]
                    boot=[(boots[party][j]-boots[anchor][j])/(boots["SVP"][j]-boots[anchor][j]) for j in (0,1)]
                valid=np.flatnonzero(np.isfinite(point[0])&np.isfinite(point[1]))
                if len(valid)<2: continue
                lo,hi=valid[0],valid[-1]
                tr=[p[hi]-p[lo] for p in point]
                draws=[p[:,hi]-p[:,lo] for p in boot]
                ci0,n0=quantile_or_nan(draws[0]); ci1,n1=quantile_or_nan(draws[1]); cid,nd=quantile_or_nan(draws[1]-draws[0])
                rows.append({"baseline":first_spec,"alternative":second_spec,"party":party,"anchor":anchor,
                    "first_period":PERIODS[lo],"last_period":PERIODS[hi],
                    "baseline_change":tr[0],"baseline_low":ci0[0],"baseline_high":ci0[1],
                    "alternative_change":tr[1],"alternative_low":ci1[0],"alternative_high":ci1[1],
                    "change_difference":tr[1]-tr[0],"paired_low":cid[0],"paired_high":cid[1],"valid_bootstraps":nd})
    pl.DataFrame(rows).write_csv(OUT / "paired_relative_spec_trends.csv")
    print("wrote paired_relative_spec_trends.csv")

if __name__ == "__main__": main()
