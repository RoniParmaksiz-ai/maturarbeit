"""Round 3 step D figures from middle_summary.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
s = json.loads((OUT / "middle_summary.json").read_text())
pp = s["per_party"]
groups = [g for g in pp if pp[g]["n"] >= 90]
groups.sort(key=lambda g: pp[g]["mean_logodds"])
fig, ax = plt.subplots(figsize=(8, 4.5))
y = np.arange(len(groups))
means = [pp[g]["mean_logodds"] for g in groups]
lo = [pp[g]["ci95"][0] for g in groups]; hi = [pp[g]["ci95"][1] for g in groups]
ax.errorbar(means, y, xerr=[[m - l for m, l in zip(means, lo)], [h - m for m, h in zip(means, hi)]], fmt="o", capsize=4)
ax.set_yticks(y); ax.set_yticklabels(groups)
ax.axvline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Mean log-odds of P(right)  (bootstrap over speakers, 95% CI)")
ax.set_title("Party placement scores (TF-IDF word+char benchmark model)")
for yi, g in zip(y, groups):
    ax.text(pp[g]["mean_logodds"], yi + 0.18, f"{pp[g]['mean_logodds']:+.2f}", ha="center", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_parties.png", dpi=160); plt.close(fig)

per = s["per_period_fig2"]
order = ["SP", "GPS", "GLP", "Mitte", "FDP", "SVP"]
periods = ["1999-2003", "2003-2007", "2007-2011", "2011-2015", "2015-2019", "2019-2023", "2023-2027"]
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for g in order:
    xs, ys, los, his = [], [], [], []
    for i, p in enumerate(periods):
        rec = per.get(g, {}).get(p)
        if rec:
            xs.append(i); ys.append(rec["mean_logodds"])
            if rec.get("ci95"):
                los.append(rec["mean_logodds"] - rec["ci95"][0]); his.append(rec["ci95"][1] - rec["mean_logodds"])
            else:
                los.append(0); his.append(0)
    ax.errorbar(xs, ys, yerr=[los, his], marker="o", capsize=3, label=g)
ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xticks(range(len(periods))); ax.set_xticklabels(periods, rotation=20)
ax.set_ylabel("Mean log-odds of P(right)")
ax.set_title("Placement scores by legislative period")
ax.legend(ncol=3, fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig_periods.png", dpi=160); plt.close(fig)
print("wrote fig_parties.png fig_periods.png")
