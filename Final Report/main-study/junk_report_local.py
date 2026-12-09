"""Junk-signal test: tables and charts from results/report/junk_series.csv (from junk_export.py). Runs locally.
Outputs in junk/: junk_results.csv, fig_coef_amrw_junk.png, fig_perf_daily.png, fig_perf_monthly.png."""
import math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "junk"; OUT.mkdir(exist_ok=True)
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"])
START, END = pd.Timestamp("2000-01-01"), pd.Timestamp("2025-07-03")
S = S[(S.signal_date >= START) & (S.signal_date <= END)]
G = {k: v.set_index("signal_date").sort_index() for k, v in S.groupby("strategy")}
JX = {"junk_x010": "x = 0.1", "junk_x050": "x = 0.5"}
SIG = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic vol", "junk": "Junk"}
SCOL = {"barra_momentum": "#1f77b4", "barra_reversal": "#ff7f0e", "ivol": "#2ca02c", "junk": "#7f7f7f"}


def name(method, freq, j=None):
    if method == "eq":
        return f"eq_core3_{j + '_' if j else ''}{freq}"
    return f"amrw_core3_{j + '_' if j else ''}{freq}_eta300"


def nw_t(x, lags):
    x = np.asarray(x, float); n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def perf(d):
    a = d["active_return"].dropna()
    rel = np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))
    yrs = len(a) / 252
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                turnover=d["turnover"].fillna(0).sum() / yrs,
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


def shares(d, j):
    cols = ["c_barra_momentum", "c_barra_reversal", "c_ivol"] + ([f"c_{j}"] if j else [])
    r = d[d["rebalance"] == True][cols].dropna()
    tot = r.abs().sum(1).replace(0, np.nan)
    sh = r.div(tot, axis=0)
    sh.columns = [c[2:] if not c.startswith("c_junk") else "junk" for c in cols]
    return sh


rows = []
for freq in ("daily", "monthly"):
    for method in ("eq", "amrw"):
        base = G[name(method, freq)]
        rows.append(dict(freq=freq, method=method, junk="none", **perf(base)))
        for j, lab in JX.items():
            d = G[name(method, freq, j)]
            p = perf(d)
            both = d[["active_return"]].join(base[["active_return"]], rsuffix="_b", how="inner").dropna()
            diff = both.active_return - both.active_return_b
            extra = dict(diff_vs_nojunk=252 * diff.mean(), diff_t=nw_t(diff, 5))
            if method == "amrw":
                sh = shares(d, j)["junk"]
                extra.update(junk_share_2000_04=sh[:"2004"].mean(), junk_share_2005_14=sh["2005":"2014"].mean(),
                             junk_share_2015_25=sh["2015":].mean(), junk_share_end=sh.iloc[-1],
                             junk_zero_frac=float((sh <= 1e-12).mean()))
            rows.append(dict(freq=freq, method=method, junk=lab, **p, **extra))
R = pd.DataFrame(rows)
R.to_csv(OUT / "junk_results.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(4).to_string(index=False))

# ---------- coefficient chart: rows = junk speed, cols = daily / monthly; 4 lines per panel
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True)
for i, (j, lab) in enumerate(JX.items()):
    for k, freq in enumerate(("daily", "monthly")):
        ax = axes[i, k]; sh = shares(G[name("amrw", freq, j)], j)
        for s in SIG:
            ax.plot(sh.index, sh[s], color=SCOL[s], lw=2.0 if s == "junk" else 1.4,
                    ls="--" if s == "junk" else "-", label=SIG[s])
        ax.set_title(f"AMRW, {freq} rebalancing, junk {lab}", loc="left", fontsize=12, fontweight="bold")
        ax.axhline(0, color="#999", lw=0.8); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if k == 0: ax.set_ylabel("Share of total weight  c_j / Σ|c|")
axes[0, 0].legend(frameon=False, fontsize=10, loc="best", ncol=2)
fig.suptitle("AMRW signal weights with a junk signal added (core 3 + junk, η = 300, start c = 1 in 2000)",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_coef_amrw_junk.png", dpi=180); plt.close(fig)

# ---------- performance: one figure per frequency, one panel per junk speed, 4 lines each
STY = {("eq", False): ("Equal-Alpha Pooling", "#222222", "-"), ("eq", True): ("Equal-Alpha Pooling + junk", "#8a8a8a", "--"),
       ("amrw", False): ("AMRW", "#c0392b", "-"), ("amrw", True): ("AMRW + junk", "#f0a29a", "--")}
for freq in ("daily", "monthly"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
    for ax, (j, lab) in zip(axes, JX.items()):
        for (method, jk), (lb, col, ls) in STY.items():
            d = G[name(method, freq, j if jk else None)]
            cum = np.expm1(np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))) * 100
            ax.plot(cum.index, cum, color=col, ls=ls, lw=2.0, label=lb)
        ax.set_title(f"Junk {lab}", loc="left", fontsize=12, fontweight="bold")
        ax.axhline(0, color="#999", lw=0.8); ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Cumulative active return (%)")
    axes[0].legend(frameon=False, fontsize=10, loc="best")
    fig.suptitle(f"Cumulative active return, {freq} rebalancing, 2000 to July 2025: with and without a junk signal",
                 fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_perf_{freq}.png", dpi=180); plt.close(fig)
print("figures written")
