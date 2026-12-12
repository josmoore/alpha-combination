"""Final signal-combination report (9 Dec 2026): every method x signal set x rebalancing frequency, with the
training window (2000-2019), the post-COVID test window (2020-Jul 2025) and the full sample. Local; reads
results/report/junk_series.csv. Outputs in final/."""
import math
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "final"; OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"], low_memory=False)
G = {k: v.set_index("signal_date").sort_index().loc[:"2025-07-03"] for k, v in S.groupby("strategy")}
SETS = {"core3": "Core 3", "core3_junk_x050": "Core 3 + junk", "plus_mom": "Core 3 + momentum",
        "plus_mom_junk_x050": "Core 3 + momentum + junk", "allsig": "All 9 signals"}
EQN = {"core3": "eq_core3", "core3_junk_x050": "eq_core3_junk_x050", "plus_mom": "eq_plus_mom",
       "plus_mom_junk_x050": "eq_plus_mom_junk_x050", "allsig": "eq_allsig"}
MN = {"eq": "Equal-Alpha", "amrw": "AMRW", "signed": "Signed AMRW", "rp": "Ridge-pull", "hy2": "Hybrid",
      "cap": "Ridge-cap", "mir": "Marginal-IR", "mve": "Tilt MVE", "anc": "Ridge-anchored AMRW"}
PER = {"2000-19": ("2000-01-01", "2019-12-31"), "2020-25": ("2020-01-01", "2025-07-03"), "2000-25": ("2000-01-01", "2025-07-03")}


def nm(m, s, f):
    return {"eq": f"{EQN[s]}_{f}", "amrw": f"amrw_{s}_{f}_eta300", "signed": f"amrwneg_{s}_{f}_eta300",
            "rp": f"amrwrp_{s}_{f}", "hy2": f"amrwhy2_{s}_{f}", "cap": f"amrwcap_{s}_{f}", "mir": f"amrwmir_{s}_{f}",
            "mve": f"amrwmve_{s}_{f}", "anc": f"amrwanc_{s}_{f}"}[m]


def nw_t(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


def perf(d):
    a = d["active_return"].dropna()
    if len(a) < 60:
        return None
    rel = np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))
    return dict(ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(), te=math.sqrt(252) * a.std(ddof=1),
                turnover=d["turnover"].fillna(0).sum() / (len(a) / 252),
                maxdd=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


rows = []
for s in SETS:
    for f in ("daily", "monthly"):
        for m in MN:
            n = nm(m, s, f)
            if n not in G:
                continue
            for p, (lo, hi) in PER.items():
                d = G[n].loc[lo:hi]; r = perf(d)
                if r is None:
                    continue
                r = dict(set=s, freq=f, method=m, period=p, **r)
                for ref in ("eq", "amrw"):
                    rn = nm(ref, s, f)
                    if m != ref and rn in G:
                        j = d[["active_return"]].join(G[rn].loc[lo:hi][["active_return"]], rsuffix="_r").dropna()
                        dd = j.active_return - j.active_return_r
                        r[f"vs_{ref}"] = 252 * dd.mean(); r[f"vs_{ref}_t"] = nw_t(dd)
                rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "all_results.csv", index=False)
piv = R.pivot_table(index=["freq", "set", "method"], columns="period", values="ir").reindex(columns=list(PER))
print("=== IR by period"); print(piv.round(2).to_string())
post = R[R.period == "2020-25"].pivot_table(index="method", columns=["freq", "set"], values="ir")
print("\n=== post-COVID IR"); print(post.round(2).to_string())
print("\n=== all 9 signals, detail"); print(R[R.set == "allsig"].round(3).to_string(index=False))

# ------------- figure: post-COVID IR heatmaps (daily, monthly)
methods = [m for m in MN if m in set(R.method)]
fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
for ax, f in zip(axes, ("daily", "monthly")):
    M = np.full((len(methods), len(SETS)), np.nan)
    for i, m in enumerate(methods):
        for j, s in enumerate(SETS):
            v = R[(R.method == m) & (R.set == s) & (R.freq == f) & (R.period == "2020-25")].ir
            if len(v): M[i, j] = v.iloc[0]
    im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(SETS)), [SETS[s] for s in SETS], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(methods)), [MN[m] for m in methods], fontsize=10)
    for i in range(len(methods)):
        for j in range(len(SETS)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(M[i, j]) > 0.6 else "black")
            else:
                ax.text(j, i, "–", ha="center", va="center", fontsize=9, color="#999")
    ax.set_title(f"{f.capitalize()} rebalancing", loc="left", fontsize=12, fontweight="bold")
fig.colorbar(im, ax=axes, shrink=0.8, label="Information ratio, 2020 to Jul 2025")
fig.suptitle("Post-COVID information ratio by method and signal set (long-only, 2.5% TE target)", fontsize=14,
             fontweight="bold", x=0.01, ha="left")
fig.savefig(OUT / "fig_postcovid_ir.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ------------- figure: all-signals cumulative active return (4 lines per panel)
def cum(d):
    return np.expm1(np.cumsum(np.log1p(d["portfolio_return"]) - np.log1p(d["benchmark_return"]))) * 100
STY = {"eq": ("#222222", "-"), "amrw": ("#c0392b", "-"), "rp": ("#2f6db5", "--"), "cap": ("#e69f00", "--")}
fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
for ax, f in zip(axes, ("daily", "monthly")):
    for m, (col, ls) in STY.items():
        n = nm(m, "allsig", f)
        if n in G:
            ax.plot(G[n].index, cum(G[n]), color=col, ls=ls, lw=1.9, label=MN[m])
    ax.axvline(pd.Timestamp("2020-01-01"), color="#888", lw=1, ls=":")
    ax.axhline(0, color="#999", lw=0.8); ax.grid(axis="y", alpha=0.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title(f"All 9 signals, {f} rebalancing", loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel("Cumulative active return (%)"); ax.legend(frameon=False, fontsize=10, loc="best")
fig.suptitle("Combining all 9 signals: cumulative active return, 2000 to July 2025 (dotted line: 2020)", fontsize=14,
             fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(OUT / "fig_allsig_perf.png", dpi=170); plt.close(fig)

# ------------- figure: long-short screen
scr = pd.read_csv(HERE / "results/report/screen_results.csv")
scr = scr[scr.ir.notna()].sort_values("ir")
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.barh(scr.signal, scr.ir, color=["#c0392b" if v <= 0 else "#2f6db5" for v in scr.ir])
for y, v in enumerate(scr.ir):
    ax.text(v + (0.04 if v >= 0 else -0.04), y, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10)
ax.axvline(0, color="#555", lw=0.8); ax.grid(axis="x", alpha=0.3)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_xlabel("Information ratio, long-short, zero beta, 1% TE, daily, 2000-2019")
ax.set_title("Signal screen: every candidate on its own", loc="left", fontsize=13, fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "fig_screen.png", dpi=170); plt.close(fig)

# ------------- figure: AMRW weights on all signals, grouped into 4 families
FAM = {"Reversal family": ["reversal", "barra_reversal", "bma_rev"], "Momentum family": ["momentum", "barra_momentum", "path_area"],
       "Low risk (BAB, ivol)": ["bab", "ivol"], "Quality": ["qmj"]}
FCOL = {"Reversal family": "#ff7f0e", "Momentum family": "#1f77b4", "Low risk (BAB, ivol)": "#2ca02c", "Quality": "#9467bd"}
for m in ("amrw", "rp", "cap"):
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.6), sharey=True)
    ok = False
    for ax, f in zip(axes, ("daily", "monthly")):
        n = nm(m, "allsig", f)
        if n not in G:
            continue
        d = G[n]; d = d[d["rebalance"] == True]
        cols = [c for c in d.columns if c.startswith("c_") and not c.startswith("c_prev") and d[c].notna().any()]
        c = d[cols].dropna(); sh = c.div(c.abs().sum(1).replace(0, np.nan), axis=0)
        for fam, sigs in FAM.items():
            cc = [f"c_{x}" for x in sigs if f"c_{x}" in sh.columns]
            ax.plot(sh.index, sh[cc].sum(1), color=FCOL[fam], lw=1.7, label=fam)
        ok = True
        ax.grid(axis="y", alpha=0.3)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_title(f"{MN[m]}, {f}", loc="left", fontsize=12, fontweight="bold"); ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0].set_ylabel("Share of total weight")
    fig.suptitle(f"{MN[m]} weights on all 9 signals, grouped by family", fontsize=14, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    if ok: fig.savefig(OUT / f"fig_weights_allsig_{m}.png", dpi=170)
    plt.close(fig)

# ------------- junk share by method (core3 + junk)
print("\n=== junk share of total weight (core3 + junk), mean 2000-25 | 2020-25")
for f in ("daily", "monthly"):
    for m in MN:
        n = nm(m, "core3_junk_x050", f)
        if n not in G or m == "eq":
            continue
        d = G[n]; d = d[d["rebalance"] == True]
        c = d[[x for x in ("c_barra_momentum", "c_barra_reversal", "c_ivol", "c_junk_x050") if x in d.columns]].dropna()
        sh = c["c_junk_x050"] / c.abs().sum(1)
        print(f"  {f:8s} {MN[m]:22s} {sh.mean():.3f} | {sh['2020':].mean():.3f}")
print("done")
