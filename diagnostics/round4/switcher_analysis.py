"""Switcher trajectories and descriptive, speaker-bootstrap event studies.

Event cohorts use observed transitions between party groups, bridging an
explicit independent ('-') spell. A switch date is membership date when that
falls between the last old-party and first new-party speech; otherwise the
latter is an upper bound. Controls are non-candidate speakers from the pooled
placement data, calendar-year matched to the switchers' event years. Controls
and switchers are distinct people: contrast intervals use independent cluster
resamples, not a false claim of within-person pairing. Small N and changing
speaker/speech composition preclude causal interpretation.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parent


def cluster_arrays(frame):
    data = frame.group_by("PersonNumber").agg(pl.col("logodds").sum().alias("s"), pl.len().alias("n"))
    return data["s"].to_numpy(), data["n"].to_numpy()


def boot_mean(frame, rng):
    if frame.is_empty(): return np.nan, [np.nan, np.nan], np.full(1000, np.nan), 0
    sums, ns = cluster_arrays(frame)
    estimate = sums.sum() / ns.sum()
    if len(ns) < 2: return estimate, [np.nan, np.nan], np.full(1000, np.nan), len(ns)
    draws = rng.integers(0, len(ns), size=(1000, len(ns)))
    bs = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
    return estimate, np.quantile(bs,[.025,.975]).tolist(), bs, len(ns)


def year(t): return int(str(t)[:4])


def main():
    main_spec = json.loads((OUT / "benchmark4_summary.json").read_text())["decision"]["main_spec"]
    sw = pl.read_parquet(OUT / f"switcher_scores_{main_spec}.parquet").with_columns(
        pl.col("MeetingDate").str.slice(0,4).cast(pl.Int32).alias("year"))
    pool = pl.read_parquet(OUT / f"placement_scores_{main_spec}.parquet").with_columns(
        pl.col("MeetingDate").str.slice(0,4).cast(pl.Int32).alias("year"))
    # Exclude history or speech evidence of a *group* switch, but retain
    # administrative within-group renamings (e.g. CVP -> M-E); otherwise
    # the contemporary CVP controls disappear almost entirely.
    from fetch_switchers import GROUP
    root = OUT.parents[1]
    hist = pl.read_parquet(root / "parlament_data/member_party_history_2000_2025_de.parquet")
    hist = hist.filter(pl.col("PartyAbbreviation").is_not_null() & ~pl.col("PartyAbbreviation").is_in(["", "-"]))
    hist = hist.with_columns(pl.col("PartyAbbreviation").replace_strict(GROUP, default=pl.col("PartyAbbreviation")).alias("group"))
    candidates = set(hist.group_by("PersonNumber").agg(pl.col("group").n_unique().alias("n"))
                     .filter(pl.col("n") > 1)["PersonNumber"].drop_nulls().to_list())
    events = pl.read_csv(OUT / "switcher_substantive_events.csv")
    candidates.update(events["speaker"].to_list())
    pool = pool.filter(~pl.col("PersonNumber").is_in(sorted(candidates)))
    raw_events = pl.read_csv(OUT / "switcher_events.csv")
    # One small-multiple panel for every observed raw-abbreviation switcher.
    people = raw_events.select("speaker", "name").unique(subset=["speaker"]).sort("name").to_dicts()
    with PdfPages(OUT / "fig_switchers_all.pdf") as pdf:
        for start in range(0, len(people), 16):
            fig, axes = plt.subplots(4,4,figsize=(15,10), squeeze=False)
            for ax, person in zip(axes.flat, people[start:start+16]):
                s = sw.filter(pl.col("PersonNumber") == person["speaker"]).group_by("year").agg(pl.col("logodds").mean()).sort("year")
                ax.plot(s["year"], s["logodds"], marker=".", linewidth=.9)
                ev = raw_events.filter((pl.col("speaker") == person["speaker"]) & ~pl.col("same_group_relabel"))
                # If there is only an administrative abbreviation change, mark it as well.
                if ev.is_empty(): ev = raw_events.filter(pl.col("speaker") == person["speaker"])
                for date in ev["switch_date"]:
                    ax.axvline(year(date), color="firebrick", linewidth=.8, alpha=.7)
                ax.set_title(person["name"], fontsize=8); ax.axhline(0,color="grey",linewidth=.4); ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(people[start:start+16]):]: ax.axis("off")
            fig.suptitle("Annual mean scores; red = observed party-change year", fontsize=12)
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    cohorts = events.group_by("from_group","to_group").agg(pl.col("speaker").n_unique().alias("n"))
    cohorts = cohorts.filter(pl.col("n") >= 3).sort(["from_group","to_group"])
    rng = np.random.default_rng(2026)
    rows, comparisons, before_after = [], [], []
    for cohort in cohorts.iter_rows(named=True):
        old, new = cohort["from_group"], cohort["to_group"]
        ev = events.filter((pl.col("from_group")==old)&(pl.col("to_group")==new)).unique(subset=["speaker"],keep="first")
        # Compare the same speakers before and after, excluding the switch
        # year. Equal-speaker weighting rather than pooling speech counts.
        paired = []
        for e in ev.iter_rows(named=True):
            person = sw.filter(pl.col("PersonNumber") == e["speaker"])
            y0 = year(e["switch_date"])
            bef = person.filter((pl.col("year") >= y0-4) & (pl.col("year") < y0))["logodds"]
            aft = person.filter((pl.col("year") > y0) & (pl.col("year") <= y0+4))["logodds"]
            if len(bef) and len(aft): paired.append((float(bef.mean()), float(aft.mean())))
        if len(paired) >= 2:
            a = np.array(paired)
            draws = rng.integers(0,len(a),size=(1000,len(a)))
            bs = (a[draws,1]-a[draws,0]).mean(axis=1)
            ci = np.quantile(bs,[.025,.975])
            before_after.append({"transition":f"{old}->{new}","paired_speakers":len(a),
                "before_mean":a[:,0].mean(),"after_mean":a[:,1].mean(),
                "after_minus_before":(a[:,1]-a[:,0]).mean(),"ci_low":ci[0],"ci_high":ci[1],
                "method":"paired speaker bootstrap, equal speaker weights; years -4:-1 vs +1:+4"})
        for rel in range(-4,5):
            year_frames = []
            for e in ev.iter_rows(named=True):
                year_frames.append(sw.filter((pl.col("PersonNumber")==e["speaker"]) & (pl.col("year")==year(e["switch_date"])+rel)))
            treatment = pl.concat(year_frames) if year_frames else sw.head(0)
            event_years = [year(e["switch_date"])+rel for e in ev.iter_rows(named=True)]
            treat_est, treat_ci, treat_bs, treat_n = boot_mean(treatment,rng)
            rows.append({"transition":f"{old}->{new}","relative_year":rel,"group":"switchers",
                "mean_logodds":treat_est,"ci_low":treat_ci[0],"ci_high":treat_ci[1],
                "speakers":treat_n,"speeches":treatment["ID"].n_unique(),"weighted_speeches":treatment.height,"event_speakers":ev.height,"calendar_years":','.join(map(str,sorted(set(event_years))))})
            for party in (old,new):
                # Repeating a year once per event weights controls by the event-year distribution.
                ctrl = pl.concat([pool.filter((pl.col("party_group")==party)&(pl.col("year")==y)) for y in event_years])
                estimate, ci, bs, n = boot_mean(ctrl,rng)
                rows.append({"transition":f"{old}->{new}","relative_year":rel,"group":f"{party} control",
                    "mean_logodds":estimate,"ci_low":ci[0],"ci_high":ci[1],"speakers":n,"speeches":ctrl["ID"].n_unique(),"weighted_speeches":ctrl.height,
                    "event_speakers":ev.height,"calendar_years":','.join(map(str,sorted(set(event_years))))})
                if treat_n >= 2 and n >= 2:
                    diff = treat_bs-bs
                    low, high = np.quantile(diff,[.025,.975])
                    comparisons.append({"transition":f"{old}->{new}","relative_year":rel,"comparison":f"switchers - {party} control",
                        "difference":treat_est-estimate,"ci_low":low,"ci_high":high,
                        "switcher_speakers":treat_n,"control_speakers":n,
                        "method":"independent speaker-cluster bootstrap, calendar-year matched"})
    if not rows: raise RuntimeError("No transition group has at least three speakers")
    study = pl.DataFrame(rows)
    study.write_csv(OUT / "event_study.csv")
    if comparisons: pl.DataFrame(comparisons).write_csv(OUT / "event_study_comparisons.csv")
    if before_after: pl.DataFrame(before_after).write_csv(OUT / "event_study_paired_before_after.csv")
    fig, axes = plt.subplots(1, cohorts.height, figsize=(7*cohorts.height,5), squeeze=False)
    for ax, cohort in zip(axes.flat, cohorts.iter_rows(named=True)):
        name=f"{cohort['from_group']}->{cohort['to_group']}"
        for group in ("switchers",f"{cohort['from_group']} control",f"{cohort['to_group']} control"):
            sub=study.filter((pl.col("transition")==name)&(pl.col("group")==group)).sort("relative_year")
            x=sub["relative_year"].to_numpy(); y=sub["mean_logodds"].to_numpy()
            ax.plot(x,y,marker='o',label=group)
            ax.fill_between(x,sub["ci_low"].to_numpy(),sub["ci_high"].to_numpy(),alpha=.13)
        ax.axvline(0,color='grey',linewidth=.8); ax.set_title(f"{name} (n={cohort['n']} switchers)")
        ax.set_xlabel("Years relative to switch"); ax.set_ylabel("Mean log-odds right"); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "fig_event_study.png", dpi=150); plt.close(fig)
    print(f"wrote {len(people)} switcher panels, {cohorts.height} event-study cohorts")


if __name__ == "__main__": main()
