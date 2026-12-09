"""5% predicted-TE study (9 Dec 2026): EA, AMRW, MVE and Anchor on core 3, core 3 + momentum and all nine signals,
daily and monthly. Reads results/report/te5_series.csv; writes te5/ (te5_results.csv, set_tests.csv, figures).
Run from research-20261201:  python3 te5_report_local.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "te5"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
END = "2025-07-03"
S = pd.read_csv(HERE / "results/report/te5_series.csv", parse_dates=["signal_date"], low_memory=False)
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
SETS = {"core3": "Core 3", "plus_mom": "Core 3 + momentum", "allsig": "All nine"}
MN = {"eq": "EA", "amrw": "AMRW", "mve": "MVE", "anc": "Anchor"}
PER = {"2000-19": ("2000-01-01", "2019-12-31"), "2020-25": ("2020-01-01", END), "2000-25": ("2000-01-01", END)}
CRISES = [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-05-31")]
INK, PAPER, MUTED, GREY, LIGHT = "#1B2433", "#F5F3EE", "#5B6372", "#A9AFB9", "#D9D5CC"
BLUE, RED, GREEN, ORANGE = "#2F6DB5", "#B8322A", "#3F8A55", "#D08A2E"
COL = {"EA": GREY, "AMRW": BLUE, "MVE": ORANGE, "Anchor": INK}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 17, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.titleweight": "bold", "axes.titlesize": 19,
    "axes.titlelocation": "left", "legend.frameon": False})


def nm(m, s, f):
    return {"eq": f"eq_{s}_{f}_te5", "amrw": f"amrw_{s}_{f}_eta300_te5", "mve": f"amrwmve_{s}_{f}_te5",
            "anc": f"amrwanc_{s}_{f}_te5"}[m]


def nw_t(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def ex_crises(a):
    m = pd.Series(True, index=a.index)
    for lo, hi in CRISES:
        m[(a.index >= lo) & (a.index <= hi)] = False
    return a[m]


def perf(d):
    a = d["active_return"].dropna()
    if len(a) < 60:
        return None
    rel = np.cumsum(np.log1p(d["portfolio_return"].fillna(0)) - np.log1p(d["benchmark_return"].fillna(0)))
    x = ex_crises(a)
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                pred_te=d["predicted_te"].mean(), turnover=d["turnover"].fillna(0).sum() / (len(a) / 252),
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()),
                ir_ex_crises=math.sqrt(252) * x.mean() / x.std(ddof=1))


def diff(n1, n2, lo, hi):
    j = G[n1].loc[lo:hi][["active_return"]].join(G[n2].loc[lo:hi][["active_return"]], rsuffix="_r").dropna()
    dd = j.active_return - j.active_return_r
    return 252 * dd.mean(), nw_t(dd)


rows = []
for s in SETS:
    for f in ("daily", "monthly"):
        for m in MN:
            n = nm(m, s, f)
            if n not in G:
                print("missing", n); continue
            for p, (lo, hi) in PER.items():
                r = perf(G[n].loc[lo:hi])
                if r is None:
                    continue
                r = dict(set=s, freq=f, method=m, period=p, **r)
                for ref in ("eq", "amrw"):
                    if m != ref and nm(ref, s, f) in G:
                        r[f"vs_{ref}"], r[f"vs_{ref}_t"] = diff(n, nm(ref, s, f), lo, hi)
                rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "te5_results.csv", index=False)
for v in ("te", "ir", "active", "ir_ex_crises", "turnover"):
    print(f"\n=== {v}")
    print(R.pivot_table(index=["freq", "set", "method"], columns="period", values=v).reindex(columns=list(PER))
          .round(3).to_string())
print("\n=== vs EA / vs AMRW (annual, NW t)")
print(R[R.method != "eq"][["freq", "set", "method", "period", "vs_eq", "vs_eq_t", "vs_amrw", "vs_amrw_t"]]
      .round(3).to_string(index=False))

# which signal set: same method, bigger set minus smaller set
srows = []
for f in ("daily", "monthly"):
    for m in MN:
        for a, b in (("allsig", "core3"), ("allsig", "plus_mom"), ("plus_mom", "core3")):
            if nm(m, a, f) in G and nm(m, b, f) in G:
                for p, (lo, hi) in PER.items():
                    d_, t_ = diff(nm(m, a, f), nm(m, b, f), lo, hi)
                    srows.append(dict(freq=f, method=m, sets=f"{a} - {b}", period=p, diff=d_, t=t_))
SR = pd.DataFrame(srows); SR.to_csv(OUT / "set_tests.csv", index=False)
print("\n=== set comparison (annual active-return difference, NW t)")
print(SR.round(3).to_string(index=False))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=120, bbox_inches="tight", pad_inches=0.15); plt.close(fig); print("wrote", name)


# fig 1: realized TE by period, daily and monthly, grouped by set, vs the 5% target
fig, axes = plt.subplots(1, 2, figsize=(13.9, 6.2), sharey=True)
for ax, f in zip(axes, ("daily", "monthly")):
    x0 = 0
    ticks, labels = [], []
    for s, sl in SETS.items():
        for i, (m, ml) in enumerate(MN.items()):
            q = R[(R.set == s) & (R.freq == f) & (R.method == m)].set_index("period")
            if q.empty:
                continue
            x = x0 + i
            ax.bar(x, 100 * q.loc["2000-25", "te"], 0.8, color=COL[ml])
            ax.plot([x - 0.3, x + 0.3], [100 * q.loc["2000-19", "te"]] * 2, color=INK, lw=2)
            ax.plot([x - 0.3, x + 0.3], [100 * q.loc["2020-25", "te"]] * 2, color=RED, lw=2)
        ticks.append(x0 + 1.5); labels.append(sl.replace(" + ", "\n+ "))
        x0 += len(MN) + 1.2
    ax.axhline(5, color=RED, ls="--", lw=1.5)
    ax.set_xticks(ticks, labels, fontsize=15); ax.set_title(f"{f.capitalize()} rebalancing")
    ax.grid(axis="y", color=LIGHT, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Realized tracking error (%)")
axes[0].text(0.01, 0.97, "dashed: 5% predicted-TE target", transform=axes[0].transAxes, color=RED, fontsize=14, va="top")
from matplotlib.lines import Line2D
axes[1].legend(handles=[Patch(color=COL[m], label=m) for m in MN.values()] +
               [Line2D([], [], color=INK, lw=2, label="2000-19"), Line2D([], [], color=RED, lw=2, label="2020-25")],
               loc="upper right", fontsize=13, ncol=2)
save(fig, "fig_te")

# fig 2: IR heatmap, methods x (set, period), daily and monthly
cmap = LinearSegmentedColormap.from_list("rg", [RED, "#F1D9D4", PAPER, "#D4E7D7", GREEN])
fig, axes = plt.subplots(2, 1, figsize=(13.9, 7.6))
cols = [(s, p) for s in SETS for p in PER]
for ax, f in zip(axes, ("daily", "monthly")):
    A = np.full((len(MN), len(cols)), np.nan)
    for i, m in enumerate(MN):
        for j, (s, p) in enumerate(cols):
            q = R[(R.set == s) & (R.freq == f) & (R.method == m) & (R.period == p)]
            if len(q):
                A[i, j] = q.ir.iloc[0]
    ax.imshow(np.ma.masked_invalid(A), cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=14)
    for k in (3, 6):
        ax.axvline(k - 0.5, color=INK, lw=2)
    ax.set_yticks(range(len(MN)), list(MN.values()))
    ax.set_xticks(range(len(cols)), [f"{SETS[s]}\n{p}" if p == "2020-25" else p for s, p in cols], fontsize=12)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{f.capitalize()} rebalancing: information ratio")
fig.tight_layout()
save(fig, "fig_ir")

# fig 3: cumulative active return, daily, each set (sum of daily, %)
fig, axes = plt.subplots(1, 3, figsize=(13.9, 5.4), sharey=True)
for ax, (s, sl) in zip(axes, SETS.items()):
    for lo, hi in CRISES:
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color=LIGHT, alpha=0.7, lw=0)
    for m, ml in MN.items():
        n = nm(m, s, "daily")
        if n in G:
            c = 100 * G[n]["active_return"].fillna(0).cumsum()
            ax.plot(c.index, c.values, color=COL[ml], lw=2.2, label=ml)
    ax.set_title(sl); ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2000, 2010, 2020)], ["2000", "2010", "2020"])
axes[0].set_ylabel("Cumulative active return, daily (%)"); axes[0].legend(fontsize=13, loc="upper left")
save(fig, "fig_cum")
