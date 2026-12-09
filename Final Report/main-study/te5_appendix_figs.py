"""Appendix figures + weight-share stats for the 5% predicted-TE runs (or 2.5% with TE=25 for testing).
Writes te5/app_cum.png, app_turnover.png, app_coef_<set>.png, te5_weights.csv.
Run:  python3 te5_appendix_figs.py          (5%, reads results/report/te5_series.csv)
      TE=25 python3 te5_appendix_figs.py    (2.5% test, reads junk_series.csv)
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TE = os.environ.get("TE", "5")
if TE == "5":
    SRC, OUT, SUF = HERE / "results/report/te5_series.csv", HERE / "te5", "_te5"
else:
    SRC, OUT, SUF = HERE / "results/report/junk_series.csv", HERE / "te5_test25", ""
OUT.mkdir(exist_ok=True)
END = "2025-07-03"
SETS = {"core3": "Core 3", "plus_mom": "Core 3 + momentum", "allsig": "All nine"}
MN = {"eq": "EA", "amrw": "AMRW", "mve": "MPM", "anc": "Anchor"}
SIGN = dict(barra_momentum="Barra momentum", barra_reversal="Barra reversal", ivol="Idiosyncratic vol",
            momentum="Momentum", reversal="Reversal", bma_rev="BMA reversal", bab="Betting against beta",
            qmj="Quality (QMJ)", path_area="Path-area momentum")
SIGSETS = {"core3": ["barra_momentum", "barra_reversal", "ivol"],
           "plus_mom": ["barra_momentum", "barra_reversal", "ivol", "momentum"],
           "allsig": ["reversal", "barra_reversal", "bma_rev", "ivol", "bab", "qmj", "momentum", "barra_momentum", "path_area"]}
SCOL = dict(reversal="#B8322A", barra_reversal="#E07B6A", bma_rev="#F2B8A8", ivol="#3F8A55", bab="#8FC49B",
            qmj="#D08A2E", momentum="#2F6DB5", barra_momentum="#7FA8DA", path_area="#C3D6EE")
COL = {"EA": "#A9AFB9", "AMRW": "#2F6DB5", "MPM": "#D08A2E", "Anchor": "#1B2433"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def nm(m, s, f):
    return {"eq": f"eq_{s}_{f}{SUF}", "amrw": f"amrw_{s}_{f}_eta300{SUF}", "mve": f"amrwmve_{s}_{f}{SUF}",
            "anc": f"amrwanc_{s}_{f}{SUF}"}[m]


want = {nm(m, s, f) for m in MN for s in SETS for f in ("daily", "monthly")}
cols = ["signal_date", "strategy", "rebalance", "portfolio_return", "benchmark_return", "turnover", "active_return"] + \
       [f"c_{x}" for x in SIGN]
hdr = pd.read_csv(SRC, nrows=0).columns
S = pd.read_csv(SRC, usecols=[c for c in cols if c in hdr], parse_dates=["signal_date"], low_memory=False)
S = S[S.strategy.isin(want)]
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
print("have", len(G), "of", len(want)); print("missing", sorted(want - set(G)))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)
    print("wrote", name)


yrs = [pd.Timestamp(f"{y}-01-01") for y in (2000, 2005, 2010, 2015, 2020, 2025)]
# cumulative log active return: rows daily/monthly, cols sets
fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True)
for i, f in enumerate(("daily", "monthly")):
    for j, (s, sl) in enumerate(SETS.items()):
        ax = axes[i, j]
        for m, ml in MN.items():
            n = nm(m, s, f)
            if n in G:
                d = G[n]
                c = 100 * (np.log1p(d.portfolio_return.fillna(0)) - np.log1p(d.benchmark_return.fillna(0))).cumsum()
                ax.plot(c.index, c.values, color=COL[ml], lw=1.3, label=ml)
        ax.axhline(0, color="#888", lw=0.6)
        ax.set_title(f"{sl}, {f}", fontsize=11); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_xticks(yrs[::2], [str(y.year) for y in yrs[::2]])
    axes[i, 0].set_ylabel("Cumulative log active return (%)")
axes[0, 0].legend(fontsize=9, loc="upper left")
fig.tight_layout(); save(fig, "app_cum")

# turnover: trailing 252-day one-way turnover (times per year)
fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True)
for i, f in enumerate(("daily", "monthly")):
    for j, (s, sl) in enumerate(SETS.items()):
        ax = axes[i, j]
        for m, ml in MN.items():
            n = nm(m, s, f)
            if n in G:
                t = G[n].turnover.fillna(0).rolling(252, min_periods=200).sum()
                ax.plot(t.index, t.values, color=COL[ml], lw=1.1, label=ml)
        ax.set_title(f"{sl}, {f}", fontsize=11); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_ylim(bottom=0)
        ax.set_xticks(yrs[::2], [str(y.year) for y in yrs[::2]])
    axes[i, 0].set_ylabel("One-way turnover, trailing year (×/yr)")
axes[0, 0].legend(fontsize=9, loc="upper left")
fig.tight_layout(); save(fig, "app_turnover")

# coefficient shares |c_j|/sum|c| on rebalance dates: one figure per set, rows AMRW/MPM/Anchor, cols daily/monthly
wrows = []
for s, sl in SETS.items():
    sig = SIGSETS[s]
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True, sharey=True)
    for i, m in enumerate(("amrw", "mve", "anc")):
        for j, f in enumerate(("daily", "monthly")):
            ax = axes[i, j]; n = nm(m, s, f)
            ax.set_title(f"{MN[m]}, {f}", fontsize=11)
            if n not in G:
                ax.text(0.5, 0.5, "pending", ha="center", va="center", transform=ax.transAxes, color="#888"); continue
            d = G[n]
            if f == "monthly" and "rebalance" in d:
                d = d[d.rebalance.astype(str).str.lower().isin(["true", "1", "1.0"])]
            C = d[[f"c_{x}" for x in sig]].abs()
            W = C.div(C.sum(axis=1), axis=0).dropna()
            ax.stackplot(W.index, W.T.values, colors=[SCOL[x] for x in sig], labels=[SIGN[x] for x in sig], lw=0)
            ax.set_ylim(0, 1); ax.set_xticks(yrs[::2], [str(y.year) for y in yrs[::2]])
            for x in sig:
                w = W[f"c_{x}"]
                wrows.append(dict(set=s, freq=f, method=MN[m], signal=x, mean=w.mean(), median=w.median(),
                                  min=w.min(), max=w.max(), zero=(w < 0.01).mean(), n=len(w)))
        axes[i, 0].set_ylabel("Weight share")
    h, l = axes[0, 0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="lower center", ncol=min(5, len(sig)), fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Signal weight shares, {sl}", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97)); save(fig, f"app_coef_{s}")
pd.DataFrame(wrows).to_csv(OUT / "te5_weights.csv", index=False); print("wrote te5_weights.csv")
