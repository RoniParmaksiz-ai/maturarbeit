"""Speaker-bootstrap party placements, paired trend contrasts, rates and plots.

Scores must first be produced by crossfit_placement.py for every specification.
Mean log-odds are speech-weighted. Within-party bootstrap draws resample whole
speakers, preserving a speaker's speeches and periods. Differences between
specifications reuse the same speaker draws. Comparisons across differently
trained models are descriptive, not a causal decomposition of drift.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent
SPECS = ["v3a", "v3b", "n1", "n2", "n3"]
PERIODS = [f"{s}-{s+4}" for s in range(1999, 2024, 4)]
PARTIES = ["SP", "GPS", "GLP", "EVP", "CVP", "BDP", "Mitte", "FDP", "SVP"]


def cluster_stats(df, value="logodds"):
    agg = df.group_by("PersonNumber").agg(pl.col(value).sum().alias("sum"), pl.len().alias("n")).sort("PersonNumber")
    return agg["PersonNumber"].to_numpy(), agg["sum"].to_numpy(), agg["n"].to_numpy()


def boot_mean(df, rng, n_boot=1000):
    speakers, sums, n = cluster_stats(df)
    if len(speakers) < 2:
        return [None, None]
    draws = rng.integers(0, len(speakers), size=(n_boot, len(speakers)))
    values = sums[draws].sum(axis=1) / n[draws].sum(axis=1)
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def expanded(df):
    return pl.concat([df, df.filter(pl.col("party_group").is_in(["CVP", "BDP"]))
                      .with_columns(pl.lit("Mitte").alias("party_group"))])


def save_placements(frames):
    rng = np.random.default_rng(42)
    rows = []
    for spec, frame in frames.items():
        f = expanded(frame)
        for party in PARTIES:
            pf = f.filter(pl.col("party_group") == party)
            if pf.is_empty(): continue
            for period in ["overall"] + PERIODS:
                sub = pf if period == "overall" else pf.filter(pl.col("period") == period)
                if sub.is_empty(): continue
                ci = boot_mean(sub, rng)
                nt = sub["n_tokens"].sum()
                rows.append({"spec": spec, "party": party, "period": period,
                             "speeches": sub.height, "speakers": sub["PersonNumber"].n_unique(),
                             "mean_logodds": sub["logodds"].mean(), "ci_low": ci[0], "ci_high": ci[1],
                             "n1_per_1000_tokens": 1000 * sub["n1_repl"].sum() / nt if nt else None,
                             "n2_per_1000_tokens": 1000 * sub["n2_del"].sum() / nt if nt else None})
    out = pl.DataFrame(rows)
    out.write_csv(OUT / "placement_summary.csv")
    return out


def party_period_sums(df, party, periods=PERIODS):
    sub = expanded(df).filter(pl.col("party_group") == party)
    out = sub.group_by(["PersonNumber", "period"]).agg(pl.col("logodds").sum().alias("sum"), pl.len().alias("n"))
    speakers = sorted(out["PersonNumber"].unique().to_list())
    lookup, per_lookup = {s: i for i, s in enumerate(speakers)}, {p: i for i, p in enumerate(periods)}
    sums = np.zeros((len(speakers), len(periods))); counts = np.zeros_like(sums)
    for row in out.iter_rows(named=True):
        if row["period"] in per_lookup:
            i, j = lookup[row["PersonNumber"]], per_lookup[row["period"]]
            sums[i, j], counts[i, j] = row["sum"], row["n"]
    return speakers, sums, counts


def paired_trends(frames):
    # Same speakers and draws for each specification; estimates are last minus first
    # observed requested period, not a regression or claim of causation.
    rng = np.random.default_rng(451)
    rows = []
    ref = frames["v3a"]
    for party in PARTIES:
        if party in ("SP", "GPS", "SVP"): continue
        ss, sums_a, counts = party_period_sums(ref, party)
        if len(ss) < 2: continue
        totals = counts.sum(axis=0)
        valid = np.flatnonzero(totals > 0)
        if len(valid) < 2: continue
        first, last = valid[0], valid[-1]
        draws = rng.integers(0, len(ss), size=(1000, len(ss)))
        def differences(sums):
            den = counts[draws].sum(axis=1)
            num = sums[draws].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return num[:, last] / den[:, last] - num[:, first] / den[:, first]
        da = differences(sums_a)
        trend_a = sums_a[:, last].sum()/totals[last] - sums_a[:, first].sum()/totals[first]
        for spec, frame in frames.items():
            ss2, sums, counts2 = party_period_sums(frame, party)
            assert ss2 == ss and np.array_equal(counts, counts2)
            trend = sums[:, last].sum()/totals[last] - sums[:, first].sum()/totals[first]
            db = differences(sums)
            diffs = db - da
            finite = np.isfinite(diffs)
            lo, hi = (np.quantile(diffs[finite], [0.025, 0.975]) if finite.sum() >= 900 else (np.nan, np.nan))
            rows.append({"party": party, "spec": spec, "first_period": PERIODS[first], "last_period": PERIODS[last],
                         "trend": trend, "trend_vs_v3a": trend-trend_a, "paired_low": lo, "paired_high": hi,
                         "valid_bootstraps": int(finite.sum())})
    pl.DataFrame(rows).write_csv(OUT / "paired_trend_differences.csv")


def relative_positions(frame):
    rng = np.random.default_rng(123)
    # Matrix of independent within-party speaker-bootstrap means in each period.
    means, boots, sizes = {}, {}, {}
    for party in PARTIES + ["SP_GPS"]:
        src = frame.filter(pl.col("party_group").is_in(["SP", "GPS"])) if party == "SP_GPS" else expanded(frame).filter(pl.col("party_group") == party)
        ss, sums, counts = party_period_sums(src.with_columns(pl.lit(party).alias("party_group")), party)
        if not ss: continue
        den = counts.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            means[party] = sums.sum(axis=0) / den
            draws = rng.integers(0, len(ss), size=(1000, len(ss)))
            boots[party] = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        sizes[party] = counts.sum(axis=0)
    rows = []
    for anchor in ("SP", "SP_GPS"):
        for party in ("GLP", "CVP", "Mitte", "BDP", "FDP", "EVP"):
            if party not in means: continue
            for k, period in enumerate(PERIODS):
                denom = means["SVP"][k] - means[anchor][k]
                point = (means[party][k]-means[anchor][k]) / denom if np.isfinite(denom) and abs(denom)>1e-9 else np.nan
                with np.errstate(divide="ignore", invalid="ignore"):
                    draw = (boots[party][:, k]-boots[anchor][:, k]) / (boots["SVP"][:, k]-boots[anchor][:, k])
                finite = np.isfinite(draw)
                ci = np.quantile(draw[finite], [0.025, 0.975]) if finite.sum() >= 900 else [np.nan, np.nan]
                rows.append({"party": party, "period": period, "anchor": anchor, "relative": point,
                             "ci_low": ci[0], "ci_high": ci[1], "speeches": sizes[party][k], "valid_bootstraps": int(finite.sum())})
    result = pl.DataFrame(rows)
    result.write_csv(OUT / "relative_positions.csv")
    return result


def figures(table, rel, main):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, spec in zip(axes, ["v3a", main]):
        for party in ("SP", "GPS", "GLP", "Mitte", "CVP", "BDP", "FDP", "SVP"):
            sub = table.filter((pl.col("spec") == spec) & (pl.col("party") == party) & (pl.col("period") != "overall"))
            x = [PERIODS.index(p) for p in sub["period"]]
            ax.plot(x, sub["mean_logodds"], marker="o", label=party)
        ax.set_xticks(range(len(PERIODS)), PERIODS, rotation=45, ha="right")
        ax.set_title(spec); ax.grid(alpha=.2); ax.axhline(0, color="grey", linewidth=.5)
    axes[0].set_ylabel("Mean out-of-speaker log-odds of right")
    axes[1].legend(bbox_to_anchor=(1.03, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_placement_comparison.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    for party in ("GLP", "CVP", "Mitte", "BDP", "FDP", "EVP"):
        sub = rel.filter((pl.col("anchor") == "SP") & (pl.col("party") == party))
        ax.plot([PERIODS.index(p) for p in sub["period"]], sub["relative"], marker="o", label=party)
    ax.set_xticks(range(len(PERIODS)), PERIODS, rotation=45, ha="right")
    ax.axhline(0, color="grey", linewidth=.5); ax.axhline(1, color="grey", linewidth=.5)
    ax.set_ylabel("Relative position (SP=0, SVP=1)"); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig_relative_position.png", dpi=150); plt.close(fig)


def main():
    frames = {s: pl.read_parquet(OUT / f"placement_scores_{s}.parquet") for s in SPECS}
    summary = json.loads((OUT / "benchmark4_summary.json").read_text())
    chosen = summary["decision"]["main_spec"]
    tab = save_placements(frames)
    paired_trends(frames)
    rel = relative_positions(frames[chosen])
    figures(tab, rel, chosen)
    print("wrote placement_summary.csv, paired_trend_differences.csv, relative_positions.csv and figures")


if __name__ == "__main__": main()
