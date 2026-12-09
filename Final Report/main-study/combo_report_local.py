"""Signal-combination report: Equal-Alpha Pooling vs OLS vs ridge vs AMRW (core 3 signals), daily and monthly.
Input: results/report/combo_series_core3.csv (from combo_export.py). Output: combo/*.png, combo/*.csv.
Training period 1: through 2014, test 2015-01-01..end. Training period 2: through 2019, test 2020-01-01..end.
OLS/ridge window and AMRW eta are chosen by training IR; regression portfolios start in 2005, so every method's
training IR is measured from 2005 (AMRW's eta choice is also checked on its full 2000+ history)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).parent / "results" / "report"; D = Path(__file__).parent / "combo"; D.mkdir(exist_ok=True)
S = pd.read_csv(R / "combo_series_core3.csv", parse_dates=["signal_date"])
SIG = ["barra_momentum", "barra_reversal", "ivol"]
SLAB = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic volatility"}
END = S.signal_date.max()
TP = {1: pd.Timestamp("2015-01-01"), 2: pd.Timestamp("2020-01-01")}
TRAIN_START = pd.Timestamp("2005-01-01")
WIN = ["roll5y", "decay3y", "expanding"]; WLAB = {"roll5y": "5-year rolling", "decay3y": "3-year half-life", "expanding": "expanding"}
ETAS = sorted({float(n.split("eta")[1]) for n in S.strategy.unique() if "amrw" in n})
METH = ["Equal-Alpha Pooling", "OLS", "Ridge", "AMRW"]
COL = {"Equal-Alpha Pooling": "#555555", "OLS": "#1f77b4", "Ridge": "#2ca02c", "AMRW": "#d62728"}
G = {n: g.set_index("signal_date").sort_index() for n, g in S.groupby("strategy")}


def nw_t(x, L=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (L + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, L + 1))
    return x.mean() / np.sqrt(v / n)


def stats(name, lo, hi):
    d = G[name].loc[lo:hi]; a = d.active_return.values
    rel = np.cumsum(np.log1p(d.portfolio_return) - np.log1p(d.benchmark_return)).values
    return dict(days=len(a), ir=np.sqrt(252) * a.mean() / a.std(ddof=1), active=a.mean() * 252, te=a.std(ddof=1) * np.sqrt(252),
                turnover=d.turnover.fillna(0).sum() / (len(a) / 252), maxdd=np.expm1(rel - np.maximum.accumulate(rel)).min())


def choose(freq, split):
    """Selected strategy name per method for a frequency and training period (best training IR)."""
    tr_end = split - pd.Timedelta(days=1)
    out, notes = {"Equal-Alpha Pooling": f"eq_core3_{freq}"}, {}
    for m, key in (("OLS", "ols"), ("Ridge", "ridge")):
        c = {w: stats(f"reg_{freq}_{key}_{w}", TRAIN_START, tr_end)["ir"] for w in WIN}
        best = max(c, key=c.get); out[m] = f"reg_{freq}_{key}_{best}"; notes[m] = (WLAB[best], c)
    c = {e: stats(f"amrw_core3_{freq}_eta{e:g}", TRAIN_START, tr_end)["ir"] for e in ETAS}
    c00 = {e: stats(f"amrw_core3_{freq}_eta{e:g}", pd.Timestamp("2000-01-01"), tr_end)["ir"] for e in ETAS}
    best = max(c00, key=c00.get); out["AMRW"] = f"amrw_core3_{freq}_eta{best:g}"
    notes["AMRW"] = (f"eta={best:g}", c00, max(c, key=c.get))
    return out, notes


rows, sel = [], {}
for k, split in TP.items():
    for freq in ("daily", "monthly"):
        ch, notes = choose(freq, split); sel[(k, freq)] = (ch, notes)
        eq = G[f"eq_core3_{freq}"].loc[split:END, "active_return"]
        for m in METH:
            n = ch[m]; tr = stats(n, TRAIN_START, split - pd.Timedelta(days=1)); te = stats(n, split, END)
            diff = (G[n].loc[split:END, "active_return"] - eq).dropna()
            setting = "c = 1" if m.startswith("Equal") else notes[m][0]
            rows.append(dict(period=k, freq=freq, method=m, strategy=n, setting=setting, train_ir=tr["ir"], test_ir=te["ir"],
                             test_active=te["active"], test_te=te["te"], test_turnover=te["turnover"], test_maxdd=te["maxdd"],
                             diff_vs_eq=diff.mean() * 252 if m != METH[0] else np.nan,
                             diff_t=nw_t(diff.values) if m != METH[0] else np.nan))
T = pd.DataFrame(rows); T.to_csv(D / "combo_results.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False))
for key, (ch, notes) in sel.items():
    print(key, {m: (notes[m][0], {k: round(v, 2) for k, v in notes[m][1].items()}) for m in ("OLS", "Ridge")},
          "AMRW 2000+:", {k: round(v, 2) for k, v in notes["AMRW"][1].items()}, "AMRW best on 2005+:", notes["AMRW"][2])


def style(ax, title):
    ax.set_title(title, fontsize=12, weight="bold", loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5"); ax.axhline(0, color="#999", lw=.8)


# Figure 1: test-period cumulative active return, 4 lines per panel
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for i, (k, split) in enumerate(TP.items()):
    for j, freq in enumerate(("daily", "monthly")):
        ax = axes[i, j]; ch = sel[(k, freq)][0]
        for m in METH:
            d = G[ch[m]].loc[split:END]
            lab = m if m.startswith("Equal") else f"{m} ({sel[(k, freq)][1][m][0]})"
            ax.plot(d.index, d.active_return.cumsum() * 100, color=COL[m], lw=2 if m in ("AMRW", METH[0]) else 1.5, label=lab)
        style(ax, f"Training period {k} → test {split.year}–{END.year}, {freq} rebalancing")
        ax.legend(frameon=False, fontsize=9, loc="best")
        if j == 0: ax.set_ylabel("Cumulative active return (%)")
fig.tight_layout(); fig.savefig(D / "fig_performance.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# Figure 2: turnover (rolling one-year, annualized), 4 lines per panel; settings from training period 2
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=False)
for ax, freq in zip(axes, ("daily", "monthly")):
    ch = sel[(2, freq)][0]
    for m in METH:
        d = G[ch[m]].loc[TRAIN_START:END, "turnover"].fillna(0).resample("ME").sum().rolling(12).sum()
        ax.plot(d.index, d, color=COL[m], lw=1.6, label=m)
    style(ax, f"{freq.capitalize()} rebalancing"); ax.set_ylabel("Turnover over trailing year (× portfolio)"); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle("Portfolio turnover: one-way turnover summed over the trailing 12 months", fontsize=13, weight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(D / "fig_turnover.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# Figures 3-5: coefficient shares c_j / sum|c| at each rebalance, daily and monthly panels, 3 lines each
SCOL = {"barra_momentum": "#1f77b4", "barra_reversal": "#ff7f0e", "ivol": "#2ca02c"}
for m in ("OLS", "Ridge", "AMRW"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, freq in zip(axes, ("daily", "monthly")):
        n = sel[(2, freq)][0][m]; d = G[n]; d = d[d.rebalance.astype(str).str.lower() == "true"]
        C = d[[f"c_{s}" for s in SIG]]; share = C.div(C.abs().sum(axis=1), axis=0)
        for s in SIG:
            ax.plot(share.index, share[f"c_{s}"], color=SCOL[s], lw=1.4, label=SLAB[s])
        for x in TP.values(): ax.axvline(x, color="#bbb", ls=":", lw=1)
        style(ax, f"{freq.capitalize()} ({sel[(2, freq)][1][m][0]})"); ax.set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("Share of total weight  c_j / Σ|c|"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"{m}: weight on each alpha through time (dotted lines: start of test periods 1 and 2)",
                 fontsize=13, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / f"fig_coef_{m.lower()}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("figures written")
