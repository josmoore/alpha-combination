"""7 Dec 2026 overnight runs: ridge on 4 signal sets (forecast tests, coefficients) and the two ridge-driven AMRW
variants (ridge-pull, hybrid) vs Equal-Alpha Pooling and floored AMRW. Local; reads results/report/junkreg_*.csv and
results/report/junk_series.csv. Outputs in overnight/."""
import math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "overnight"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
SETS = {"core3": "Core 3", "core3_junk_x050": "Core 3 + junk", "plus_mom": "Core 3 + momentum",
        "plus_mom_junk_x050": "Core 3 + momentum + junk"}
LAB = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic vol",
       "momentum": "Momentum", "junk_x050": "Junk"}
COL = {"barra_momentum": "#1f77b4", "barra_reversal": "#ff7f0e", "ivol": "#2ca02c", "momentum": "#9467bd",
       "junk_x050": "#7f7f7f"}


def nw_t(x, lags):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def style(ax):
    ax.grid(axis="y", alpha=0.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)


# ======================= 1. ridge forecast tests
T = pd.read_csv(HERE / "results/report/junkreg_forecast.csv", parse_dates=["signal_date"])
T = T[T.signal_date <= "2025-07-03"]
rows = []
for (freq, s, w, m), g in T.groupby(["freq", "set", "window", "method"]):
    L = 5 if freq == "daily" else 2
    rows.append(dict(freq=freq, set=s, window=w, method=m, rank_ic=g.ic_rank.mean(), rank_ic_t=nw_t(g.ic_rank, L),
                     ic=g.ic.mean(), ic_t=nw_t(g.ic, L), fm=g.fm_slope.mean(), fm_t=nw_t(g.fm_slope, L)))
FT = pd.DataFrame(rows); FT.to_csv(OUT / "ridge_forecast_tests.csv", index=False)
print("=== ridge/OLS forecast tests 2005-Jul 2025 (mean, NW t)")
print(FT[FT.method == "ridge"].round(4).to_string(index=False))

# ======================= 2. ridge coefficients (expanding ridge, s_j = bz_j / mean|bz|)
F = pd.read_csv(HERE / "results/report/junkreg_fits.csv", parse_dates=["signal_date"])
F = F[(F.window == "expanding") & (F.method == "ridge") & (F.signal_date <= "2025-07-03")]
SIGS = {"core3": ["barra_momentum", "barra_reversal", "ivol"], "core3_junk_x050": ["barra_momentum", "barra_reversal", "ivol", "junk_x050"],
        "plus_mom": ["barra_momentum", "barra_reversal", "ivol", "momentum"],
        "plus_mom_junk_x050": ["barra_momentum", "barra_reversal", "ivol", "momentum", "junk_x050"]}
print("\n=== expanding-ridge strength s_j = bz_j / mean|bz| (mean 2005-25 | value at Jul 2025)")
for s, sig in SIGS.items():
    for freq in ("daily", "monthly"):
        g = F[(F.set == s) & (F.freq == freq)].set_index("signal_date")
        bz = g[[f"bz_{x}" for x in sig]]
        sv = bz.div(bz.abs().mean(1), axis=0)
        print(f"  {s:20s} {freq:8s} " + "  ".join(f"{x}: {sv[f'bz_{x}']['2005':].mean():+.2f} | {sv[f'bz_{x}'].iloc[-1]:+.2f}" for x in sig))
fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
for i, s in enumerate(("core3_junk_x050", "plus_mom")):
    for k, freq in enumerate(("daily", "monthly")):
        g = F[(F.set == s) & (F.freq == freq)].set_index("signal_date")["2001":]
        ax = axes[i, k]
        for x in SIGS[s]:
            ax.plot(g.index, g[f"bz_{x}"] * 1e4 if freq == "daily" else g[f"bz_{x}"] * 1e2, color=COL[x], lw=1.6,
                    ls="--" if x == "junk_x050" else "-", label=LAB[x])
        ax.axhline(0, color="#555", lw=0.8); style(ax)
        ax.set_title(f"Expanding ridge, {freq}, {SETS[s]}", loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("bp per 1 sd of alpha, next day" if freq == "daily" else "% per 1 sd of alpha, next month")
        ax.legend(frameon=False, fontsize=9, loc="best")
fig.suptitle("Ridge regression coefficients (standardized; fitted only on returns known at each date)",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_ridge_coef.png", dpi=170); plt.close(fig)

# ======================= 3. backtests
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"])
G = {k: v.set_index("signal_date").sort_index().loc[:"2025-07-03"] for k, v in S.groupby("strategy")}
EQN = {"core3": "eq_core3", "core3_junk_x050": "eq_core3_junk_x050", "plus_mom": "eq_plus_mom", "plus_mom_junk_x050": "eq_plus_mom_junk_x050"}
def nm(m, s, f):
    return {"eq": f"{EQN[s]}_{f}", "amrw": f"amrw_{s}_{f}_eta300", "rp": f"amrwrp_{s}_{f}", "hy": f"amrwhy_{s}_{f}"}[m]
MN = {"eq": "Equal-Alpha Pooling", "amrw": "AMRW (floored)", "rp": "Ridge-pull AMRW", "hy": "Hybrid AMRW"}
PER = {"2000-25": "2000-01-01", "2015-25": "2015-01-01", "2020-25": "2020-01-01"}


def perf(d):
    a = d["active_return"].dropna()
    rel = np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                turnover=d["turnover"].fillna(0).sum() / (len(a) / 252),
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


rows = []
for s in SETS:
    for f in ("daily", "monthly"):
        for p, lo in PER.items():
            base = {m: G[nm(m, s, f)].loc[lo:] for m in MN}
            for m in MN:
                r = dict(set=s, freq=f, period=p, method=m, **perf(base[m]))
                for ref in ("eq", "amrw"):
                    if m in (ref, "eq"):
                        continue
                    j = base[m][["active_return"]].join(base[ref][["active_return"]], rsuffix="_r").dropna()
                    dd = j.active_return - j.active_return_r
                    r[f"vs_{ref}"] = 252 * dd.mean(); r[f"vs_{ref}_t"] = nw_t(dd, 5)
                rows.append(r)
B = pd.DataFrame(rows); B.to_csv(OUT / "backtest_results.csv", index=False)
print("\n=== backtests")
print(B.round(3).to_string(index=False))

# weights summary for new methods
print("\n=== weight share c_j / sum|c| (mean 2000-25 | 2015-25 | end) for the new methods")
for m in ("amrw", "rp", "hy"):
    for s, sig in SIGS.items():
        for f in ("daily", "monthly"):
            d = G[nm(m, s, f)]
            c = d[d["rebalance"] == True][[f"c_{x}" for x in sig]].dropna()
            sh = c.div(c.abs().sum(1).replace(0, np.nan), axis=0)
            print(f"  {m:4s} {s:20s} {f:8s} " + "  ".join(f"{x}: {sh[f'c_{x}'].mean():.2f}|{sh[f'c_{x}']['2015':].mean():.2f}|{sh[f'c_{x}'].iloc[-1]:.2f}" for x in sig))

# performance figures: one per frequency, panel per set, 4 lines
STY = {"eq": ("#222222", "-"), "amrw": ("#c0392b", "-"), "rp": ("#2f6db5", "--"), "hy": ("#e69f00", "--")}
for f in ("daily", "monthly"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    for ax, s in zip(axes.flat, SETS):
        for m in MN:
            d = G[nm(m, s, f)]
            cum = np.expm1(np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))) * 100
            ax.plot(cum.index, cum, color=STY[m][0], ls=STY[m][1], lw=2.0, label=MN[m])
        ax.axhline(0, color="#999", lw=0.8); style(ax)
        ax.set_title(SETS[s], loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("Cumulative active return (%)"); ax.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(f"Cumulative active return, {f} rebalancing, 2000 to July 2025", fontsize=14, fontweight="bold",
                 x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_perf_{f}.png", dpi=170); plt.close(fig)

# weight figures: one per new method; rows = core3+junk, core3+momentum; cols = daily, monthly (4 lines each)
for m in ("rp", "hy"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True)
    for i, s in enumerate(("core3_junk_x050", "plus_mom")):
        for k, f in enumerate(("daily", "monthly")):
            d = G[nm(m, s, f)]
            c = d[d["rebalance"] == True][[f"c_{x}" for x in SIGS[s]]].dropna()
            sh = c.div(c.abs().sum(1).replace(0, np.nan), axis=0)
            ax = axes[i, k]
            for x in SIGS[s]:
                ax.plot(sh.index, sh[f"c_{x}"], color=COL[x], lw=1.6, ls="--" if x == "junk_x050" else "-", label=LAB[x])
            ax.axhline(0, color="#999", lw=0.8); style(ax)
            ax.set_title(f"{MN[m]}, {f}, {SETS[s]}", loc="left", fontsize=12, fontweight="bold")
            if k == 0: ax.set_ylabel("Share of total weight  c_j / Σ|c|")
            ax.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(f"{MN[m]} signal weights", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_coef_{m}.png", dpi=170); plt.close(fig)
print("figures written")
