"""Signed AMRW (negative weights allowed) vs floored AMRW and Equal-Alpha Pooling, core 3 and core 3 + junk 0.5.
Input: results/report/junk_series.csv (junk_export.py). Outputs in amrwneg/: neg_results.csv, fig_coef_signed.png,
fig_perf_signed.png. Periods: full 2000-Jul 2025, test 2015-Jul 2025, test 2020-Jul 2025 (eta fixed at 300; no selection)."""
import math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "amrwneg"; OUT.mkdir(exist_ok=True)
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"])
END = pd.Timestamp("2025-07-03")
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
PER = {"2000-25": "2000-01-01", "2015-25": "2015-01-01", "2020-25": "2020-01-01"}
SETS = {"core3": "", "core3_junk_x050": "junk_x050_"}
SIG = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic vol", "junk_x050": "Junk (x = 0.5)"}
SCOL = {"barra_momentum": "#1f77b4", "barra_reversal": "#ff7f0e", "ivol": "#2ca02c", "junk_x050": "#7f7f7f"}


def nm(method, s, freq):
    j = SETS[s]
    return {"eq": f"eq_core3_{j}{freq}", "amrw": f"amrw_core3_{j}{freq}_eta300",
            "signed": f"amrwneg_{s}_{freq}_eta300"}[method]


def nw_t(x, lags=5):
    x = np.asarray(x, float); n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def perf(d):
    a = d["active_return"].dropna()
    rel = np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                turnover=d["turnover"].fillna(0).sum() / (len(a) / 252),
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


rows = []
for s in SETS:
    for freq in ("daily", "monthly"):
        for p, lo in PER.items():
            ref = G[nm("amrw", s, freq)].loc[lo:]
            for m in ("eq", "amrw", "signed"):
                d = G[nm(m, s, freq)].loc[lo:]
                r = dict(set=s, freq=freq, period=p, method=m, **perf(d))
                if m == "signed":
                    b = d[["active_return"]].join(ref[["active_return"]], rsuffix="_f").dropna()
                    df = b.active_return - b.active_return_f
                    r.update(diff_vs_floored=252 * df.mean(), diff_t=nw_t(df))
                rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "neg_results.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))

# weights: share c_j / sum|c| (signed), rebalance dates
print("\nsigned-AMRW weight summary (share of sum|c|):")
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True)
for i, s in enumerate(SETS):
    for k, freq in enumerate(("daily", "monthly")):
        d = G[nm("signed", s, freq)]
        cols = [f"c_{x}" for x in SIG if f"c_{x}" in d.columns and d[f"c_{x}"].notna().any()]
        r = d[d["rebalance"] == True][cols].dropna()
        sh = r.div(r.abs().sum(1), axis=0)
        ax = axes[i, k]
        for c in cols:
            x = c[2:]
            ax.plot(sh.index, sh[c], color=SCOL[x], lw=2.0 if x.startswith("junk") else 1.4,
                    ls="--" if x.startswith("junk") else "-", label=SIG[x])
            print(f"  {s:16s} {freq:7s} {x:15s} mean 2000-25 {sh[c].mean():+.2f}  2015-25 {sh[c]['2015':].mean():+.2f}  "
                  f"end {sh[c].iloc[-1]:+.2f}  share<0 {float((sh[c] < 0).mean()):.0%}")
        ax.axhline(0, color="#555", lw=0.9); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(f"Signed AMRW, {freq}, {'core 3' if s == 'core3' else 'core 3 + junk (x = 0.5)'}",
                     loc="left", fontsize=12, fontweight="bold")
        if k == 0: ax.set_ylabel("Weight / Σ|c|  (negative = short the signal)")
        ax.legend(frameon=False, fontsize=9, loc="best")
fig.suptitle("Signed AMRW weights (negative weights allowed; η = 300, start c = 1 in 2000)",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_coef_signed.png", dpi=180); plt.close(fig)

# performance: rows daily/monthly, cols core3 / core3+junk; 3 lines each
STY = {"eq": ("Equal-Alpha Pooling", "#222222", "-"), "amrw": ("AMRW (weights ≥ 0)", "#c0392b", "-"),
       "signed": ("AMRW (signed)", "#2f6db5", "--")}
fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
for i, freq in enumerate(("daily", "monthly")):
    for k, s in enumerate(SETS):
        ax = axes[i, k]
        for m, (lb, col, ls) in STY.items():
            d = G[nm(m, s, freq)]
            cum = np.expm1(np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))) * 100
            ax.plot(cum.index, cum, color=col, ls=ls, lw=2.0, label=lb)
        ax.set_title(f"{freq.capitalize()}, {'core 3' if s == 'core3' else 'core 3 + junk (x = 0.5)'}",
                     loc="left", fontsize=12, fontweight="bold")
        ax.axhline(0, color="#999", lw=0.8); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if k == 0: ax.set_ylabel("Cumulative active return (%)")
        ax.legend(frameon=False, fontsize=10, loc="best")
fig.suptitle("Cumulative active return, 2000 to July 2025: signed vs floored AMRW", fontsize=14,
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_perf_signed.png", dpi=180); plt.close(fig)
print("figures written")
