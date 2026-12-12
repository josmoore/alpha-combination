"""7 Dec evening runs: fixed hybrid AMRW (renormalized), ridge-cap AMRW (cap = min(1, 2 x ridge share)), and the BAB
marginal tilt vs Equal-Alpha (daily). Local; reads results/report/junk_series.csv. Outputs in dec7/."""
import math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "dec7"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"])
G = {k: v.set_index("signal_date").sort_index().loc[:"2025-07-03"] for k, v in S.groupby("strategy")}
SETS = {"core3": "Core 3", "core3_junk_x050": "Core 3 + junk", "plus_mom": "Core 3 + momentum",
        "plus_mom_junk_x050": "Core 3 + momentum + junk"}
SIGS = {"core3": ["barra_momentum", "barra_reversal", "ivol"], "core3_junk_x050": ["barra_momentum", "barra_reversal", "ivol", "junk_x050"],
        "plus_mom": ["barra_momentum", "barra_reversal", "ivol", "momentum"],
        "plus_mom_junk_x050": ["barra_momentum", "barra_reversal", "ivol", "momentum", "junk_x050"]}
LAB = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic vol",
       "momentum": "Momentum", "junk_x050": "Junk"}
COL = {"barra_momentum": "#1f77b4", "barra_reversal": "#ff7f0e", "ivol": "#2ca02c", "momentum": "#9467bd", "junk_x050": "#7f7f7f"}
EQN = {"core3": "eq_core3", "core3_junk_x050": "eq_core3_junk_x050", "plus_mom": "eq_plus_mom", "plus_mom_junk_x050": "eq_plus_mom_junk_x050"}
MN = {"eq": "Equal-Alpha Pooling", "amrw": "AMRW (floored)", "rp": "Ridge-pull", "hy2": "Hybrid (fixed)", "cap": "Ridge-cap AMRW"}
PER = {"2000-25": "2000-01-01", "2015-25": "2015-01-01", "2020-25": "2020-01-01"}


def nm(m, s, f):
    return {"eq": f"{EQN[s]}_{f}", "amrw": f"amrw_{s}_{f}_eta300", "rp": f"amrwrp_{s}_{f}", "hy2": f"amrwhy2_{s}_{f}",
            "cap": f"amrwcap_{s}_{f}"}[m]


def nw_t(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def perf(d):
    a = d["active_return"].dropna()
    rel = np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                turnover=d["turnover"].fillna(0).sum() / (len(a) / 252),
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


def style(ax):
    ax.grid(axis="y", alpha=0.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)


def shares(d, sig):
    c = d[d["rebalance"] == True][[f"c_{x}" for x in sig]].dropna()
    return c.div(c.abs().sum(1).replace(0, np.nan), axis=0)


# ---------------- backtest table
rows = []
for s in SETS:
    for f in ("daily", "monthly"):
        for p, lo in PER.items():
            base = {m: G[nm(m, s, f)].loc[lo:] for m in MN}
            for m in MN:
                r = dict(set=s, freq=f, period=p, method=m, **perf(base[m]))
                if m != "eq":
                    for ref in ("eq", "amrw"):
                        if m == ref:
                            continue
                        j = base[m][["active_return"]].join(base[ref][["active_return"]], rsuffix="_r").dropna()
                        dd = j.active_return - j.active_return_r
                        r[f"vs_{ref}"] = 252 * dd.mean(); r[f"vs_{ref}_t"] = nw_t(dd)
                rows.append(r)
B = pd.DataFrame(rows); B.to_csv(OUT / "backtest_results.csv", index=False)
piv = B.pivot_table(index=["set", "freq", "method"], columns="period", values="ir").reindex(columns=list(PER))
print("=== IR by period"); print(piv.round(2).to_string())
print("\n=== vs floored AMRW (annual, NW t), new methods")
print(B[B.method.isin(["hy2", "cap", "rp"])][["set", "freq", "period", "method", "active", "te", "turnover", "vs_amrw", "vs_amrw_t"]].round(3).to_string(index=False))

# ---------------- weights summary
print("\n=== weight share (mean 2000-25 | 2015-25 | end)")
for m in ("hy2", "cap"):
    for s, sig in SIGS.items():
        for f in ("daily", "monthly"):
            sh = shares(G[nm(m, s, f)], sig)
            print(f"  {m:4s} {s:20s} {f:8s} " + "  ".join(f"{x}: {sh[f'c_{x}'].mean():.2f}|{sh[f'c_{x}']['2015':].mean():.2f}|{sh[f'c_{x}'].iloc[-1]:.2f}" for x in sig))
d = G[nm("cap", "core3_junk_x050", "daily")]
caps = d[[c for c in d.columns if c.startswith("cap_")]].dropna()
print("\ncap levels, ridge-cap core3+junk daily (mean 2005-25):", caps["2005":].mean().round(3).to_dict())

# ---------------- figures: performance (4 lines: eq, amrw, hy2, cap)
STY = {"eq": ("#222222", "-"), "amrw": ("#c0392b", "-"), "hy2": ("#e69f00", "--"), "cap": ("#2f6db5", "--")}
for f in ("daily", "monthly"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    for ax, s in zip(axes.flat, SETS):
        for m in ("eq", "amrw", "hy2", "cap"):
            dd = G[nm(m, s, f)]
            cum = np.expm1(np.cumsum(np.log1p(dd["portfolio_return"]) - np.log1p(dd["benchmark_return"]))) * 100
            ax.plot(cum.index, cum, color=STY[m][0], ls=STY[m][1], lw=2.0, label=MN[m])
        ax.axhline(0, color="#999", lw=0.8); style(ax)
        ax.set_title(SETS[s], loc="left", fontsize=12, fontweight="bold"); ax.set_ylabel("Cumulative active return (%)")
        ax.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(f"Cumulative active return, {f} rebalancing, 2000 to July 2025", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_perf_{f}.png", dpi=170); plt.close(fig)
# weights (core3+junk and core3+momentum; 4 lines each)
for m in ("hy2", "cap"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True, sharey=True)
    for i, s in enumerate(("core3_junk_x050", "plus_mom")):
        for k, f in enumerate(("daily", "monthly")):
            sh = shares(G[nm(m, s, f)], SIGS[s]); ax = axes[i, k]
            for x in SIGS[s]:
                ax.plot(sh.index, sh[f"c_{x}"], color=COL[x], lw=1.6, ls="--" if x == "junk_x050" else "-", label=LAB[x])
            ax.axhline(0, color="#999", lw=0.8); style(ax)
            ax.set_title(f"{MN[m]}, {f}, {SETS[s]}", loc="left", fontsize=12, fontweight="bold")
            if k == 0: ax.set_ylabel("Share of total weight  c_j / Σ|c|")
            ax.legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(f"{MN[m]} signal weights", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(OUT / f"fig_coef_{m}.png", dpi=170); plt.close(fig)

# ---------------- BAB marginal tilt (daily)
eq, t01, t1 = G["eq_core3_daily"], G["fixed_core3_bab001_daily"], G["fixed_core3_bab1_daily"]
J = eq[["active_return"]].join(t01[["active_return"]], rsuffix="_t01").join(t1[["active_return"]], rsuffix="_t1").dropna()
J["tilt01"] = J.active_return_t01 - J.active_return               # return of a 0.01 BAB tilt
J["marg"] = J.tilt01 / 0.01                                         # per unit of BAB coefficient
J["full"] = J.active_return_t1 - J.active_return                    # adding BAB at full weight 1
J.to_csv(OUT / "bab_tilt_daily.csv")
print("\n=== BAB tilt vs Equal-Alpha (core 3), daily")
for p, lo in PER.items():
    x = J.loc[lo:]
    print(f"  {p}: marginal per unit {252 * x.marg.mean():+.4f}/yr (NW t {nw_t(x.marg):+.2f}, hit {np.mean(x.marg > 0):.2f})"
          f" | full weight: {252 * x.full.mean():+.4f}/yr (t {nw_t(x.full):+.2f})")
for p, lo in PER.items():
    print(f"  {p}: EA IR {perf(eq.loc[lo:])['ir']:.3f}  EA+BAB0.01 IR {perf(t01.loc[lo:])['ir']:.3f}  EA+BAB1 IR {perf(t1.loc[lo:])['ir']:.3f}"
          f"  turnover {perf(eq.loc[lo:])['turnover']:.0f}/{perf(t1.loc[lo:])['turnover']:.0f}")
yr = J.groupby(J.index.year).agg(marg=("marg", lambda v: 252 * v.mean()), full=("full", lambda v: 252 * v.mean()))
print("  by year (annualized):"); print(yr.round(4).T.to_string())
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ax = axes[0]
ax.plot(J.index, J.marg.cumsum() * 100, color="#2f6db5", lw=1.8, label="Marginal BAB tilt (per unit of weight)")
ax.plot(J.index, J.full.cumsum() * 100, color="#c0392b", lw=1.8, ls="--", label="Adding BAB at weight 1")
ax.axhline(0, color="#999", lw=0.8); style(ax); ax.legend(frameon=False, fontsize=10, loc="best")
ax.set_title("Return from tilting toward BAB, relative to Equal-Alpha", loc="left", fontsize=12, fontweight="bold")
ax.set_ylabel("Cumulative difference in active return (%)")
ax = axes[1]
for d_, lb, col, ls in ((eq, "Equal-Alpha Pooling (core 3)", "#222222", "-"), (t01, "+ BAB tilt 0.01", "#2f6db5", "--"),
                        (t1, "+ BAB at weight 1", "#c0392b", "--")):
    cum = np.expm1(np.cumsum(np.log1p(d_["portfolio_return"]) - np.log1p(d_["benchmark_return"]))) * 100
    ax.plot(cum.index, cum, color=col, ls=ls, lw=1.8, label=lb)
ax.axhline(0, color="#999", lw=0.8); style(ax); ax.legend(frameon=False, fontsize=10, loc="best")
ax.set_title("Daily portfolio: cumulative active return", loc="left", fontsize=12, fontweight="bold")
ax.set_ylabel("Cumulative active return (%)")
fig.suptitle("Betting against beta: marginal tilt vs Equal-Alpha Pooling, daily rebalancing, 2000 to July 2025",
             fontsize=14, fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_bab_tilt.png", dpi=170); plt.close(fig)
print("figures written")
