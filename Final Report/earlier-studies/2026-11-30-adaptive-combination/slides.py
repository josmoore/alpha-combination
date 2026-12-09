"""Slide table + charts from results/slides/daily_all.csv (made by export.py). Runs locally."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
D = Path(__file__).parent / "results" / "slides"
d = pd.read_csv(D / "daily_all.csv", parse_dates=["date", "execution_date"])
TR0, TR1, TE0, TE1 = "2010-01-04", "2015-06-30", "2015-07-02", "2025-07-03"
d = d[(d.date >= TR0) & (d.date <= TE1)]
ORDER = ["Equal-Alpha Pooling", "Ridge Regression (no TC adjustment)", "Ridge Regression (TC adjustment)", "AMRW"]
HP = {"Equal-Alpha Pooling": "c = [1, 1, 1]", "Ridge Regression (no TC adjustment)": "HL 126, λ 50, ν=1",
      "Ridge Regression (TC adjustment)": "HL 126, λ 50, κ=1, ν=0.5", "AMRW": "η = 100"}
COL = {"Equal-Alpha Pooling": "#7f7f7f", "Ridge Regression (no TC adjustment)": "#1f77b4", "Ridge Regression (TC adjustment)": "#6baed6",
       "AMRW": "#d62728"}

def st(x):
    a = x.active_return.values; tv = x.turnover.dropna().values
    rel = np.cumsum(np.log1p(x.portfolio_return) - np.log1p(x.benchmark_return)).values
    return dict(ret=a.mean()*252, te=a.std(ddof=1)*np.sqrt(252), ir=np.sqrt(252)*a.mean()/a.std(ddof=1),
                to=tv.mean()*252, dd=np.expm1(rel - np.maximum.accumulate(rel)).min(), n=len(a))
rows = []
for s in ORDER:
    x = d[d.strategy == s].sort_values("date")
    tr = st(x[x.date <= TR1]); te = st(x[x.date >= TE0])
    rows.append([s, HP[s], f"{tr['ir']:.2f}", f"{tr['ret']*100:+.2f}%", f"{tr['te']*100:.2f}%", f"{tr['to']:.0f}×",
                 f"{te['ir']:.2f}", f"{te['ret']*100:+.2f}%", f"{te['te']*100:.2f}%", f"{te['to']:.0f}×", f"{te['dd']*100:.1f}%"])
    print(s, tr['n'], te['n'])
pd.DataFrame(rows, columns=["Method","Hyperparameters","Tr IR","Tr ret","Tr TE","Tr TO","Te IR","Te ret","Te TE","Te TO","Te MaxDD"]).to_csv(D/"table.csv", index=False)

# ---- table image
hdr = ["Method", "Hyperparameters", "IR", "Active\nreturn", "Realized\nTE", "Turnover\n/ yr", "IR", "Active\nreturn", "Realized\nTE", "Turnover\n/ yr", "Max rel.\ndrawdown"]
fig, ax = plt.subplots(figsize=(18, 3.4)); ax.axis("off")
t = ax.table(cellText=rows, colLabels=hdr, loc="center", cellLoc="center",
             colWidths=[.25, .17, .055, .065, .065, .065, .055, .065, .065, .065, .075])
t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 2.1)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0: cell.set_facecolor("#1f2d3d"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold"); cell.set_height(cell.get_height()*1.35)
    elif c >= 6: cell.set_facecolor("#f3f7fb")
    if c == 0 and r > 0: cell._loc = "left"; cell.PAD = 0.03
best = int(np.argmax([float(r[6]) for r in rows])) + 1
t[best, 6].get_text().set_weight("bold")
fig.canvas.draw()
bb0 = t[0, 2].get_window_extent(); bb1 = t[0, 5].get_window_extent(); bb2 = t[0, 6].get_window_extent(); bb3 = t[0, 10].get_window_extent()
inv = ax.transAxes.inverted()
for (a, b, lab) in [(bb0, bb1, f"Training  (Jan 2010 – Jun 2015)"), (bb2, bb3, f"Test  (Jul 2015 – Jul 2025)")]:
    x0 = inv.transform((a.x0, a.y1))[0]; x1 = inv.transform((b.x1, b.y1))[0]; y = inv.transform((a.x0, a.y1))[1]
    ax.annotate("", xy=(x0, y+.03), xytext=(x1, y+.03), xycoords="axes fraction", arrowprops=dict(arrowstyle="-", lw=1.5))
    ax.text((x0+x1)/2, y+.06, lab, ha="center", va="bottom", fontsize=12, weight="bold", transform=ax.transAxes)
ax.text(0.0, -0.04, "Gross of trading costs. Target predicted TE 2.5%. Same optimizer and constraints for every method. Training window shown is the common one for all methods.", fontsize=10, color="#555", transform=ax.transAxes, va="top")
fig.savefig(D / "table.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

def base(ax, title, ylabel):
    ax.axvspan(pd.Timestamp(TR0), pd.Timestamp(TR1), color="#eeeeee", zorder=0)
    ax.axvline(pd.Timestamp(TE0), color="black", lw=1, ls="--")
    ax.text(pd.Timestamp("2012-10-01"), 1.01, "Training", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=11, color="#555")
    ax.text(pd.Timestamp("2020-07-01"), 1.01, "Test (out of sample)", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=11, color="#555")
    ax.set_title(title, fontsize=15, weight="bold", loc="left", pad=24); ax.set_ylabel(ylabel, fontsize=12)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5"); ax.legend(frameon=False, fontsize=10, loc="upper left")

# ---- cumulative active return
fig, ax = plt.subplots(figsize=(12, 5.5))
for s in ORDER:
    x = d[d.strategy == s].sort_values("date")
    ax.plot(x.date, x.active_return.cumsum()*100, color=COL[s], lw=2.2 if "AMRW" in s else 1.6, label=s)
ax.axhline(0, color="#999", lw=.8); base(ax, "Cumulative active return", "Cumulative active return (%)")
fig.savefig(D / "active_return.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---- test-only cumulative active return (restarted at 0)
fig, ax = plt.subplots(figsize=(12, 5.5))
for s in ORDER:
    x = d[(d.strategy == s) & (d.date >= TE0)].sort_values("date")
    ax.plot(x.date, x.active_return.cumsum()*100, color=COL[s], lw=2.2 if "AMRW" in s else 1.6, label=s)
ax.axhline(0, color="#999", lw=.8); ax.set_title("Cumulative active return, test period only", fontsize=15, weight="bold", loc="left")
ax.set_ylabel("Cumulative active return (%)", fontsize=12); ax.grid(axis="y", color="#e5e5e5"); ax.legend(frameon=False, fontsize=10, loc="upper left")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.savefig(D / "active_return_test.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---- turnover: rolling 1-year
fig, ax = plt.subplots(figsize=(12, 5.5))
for s in ORDER:
    x = d[d.strategy == s].sort_values("date").set_index("date")
    r = x.turnover.rolling(252, min_periods=200).mean()*252
    ax.plot(r.index, r, color=COL[s], lw=2.2 if "AMRW" in s else 1.6, label=s)
base(ax, "Turnover (rolling 1-year, annualized)", "Annual turnover (× portfolio)")
ax.legend(frameon=False, fontsize=10, loc="lower left", ncol=2); ax.set_ylim(bottom=0)
fig.savefig(D / "turnover.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
print(open(D/"table.csv").read())

# ---- coefficients
SIG = {"c_barra_momentum": ("Barra momentum", "#1f77b4"), "c_barra_reversal": ("Barra reversal", "#ff7f0e"), "c_ivol": ("Idiosyncratic vol", "#2ca02c")}
M = ["Ridge Regression (no TC adjustment)", "Ridge Regression (TC adjustment)", "AMRW"]
fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
for ax, s in zip(axes, M):
    x = d[d.strategy == s].sort_values("date")
    tot = x[list(SIG)].sum(axis=1).replace(0, np.nan)
    for c, (lab, col) in SIG.items():
        ax.plot(x.date, x[c] / tot, color=col, lw=1.3, label=lab)
    ax.set_ylim(-0.02, 1.02)
    ax.axvspan(pd.Timestamp(TR0), pd.Timestamp(TR1), color="#eeeeee", zorder=0)
    ax.axvline(pd.Timestamp(TE0), color="black", lw=1, ls="--"); ax.axhline(0, color="#999", lw=.7)
    ax.set_title(s, fontsize=13, weight="bold", loc="left"); ax.grid(axis="y", color="#e5e5e5")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=11, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
for a in axes: a.set_title(a.get_title(loc="left"), fontsize=13, weight="bold", loc="left", pad=16)
axes[1].set_ylabel("Share of total coefficient  c(t,j) / Σⱼ c(t,j)", fontsize=12)
fig.text(0.99, 0.005, "Shaded: training period (to Jun 2015). Unshaded: test period.", ha="right", fontsize=10, color="#555")
fig.tight_layout(); fig.savefig(D / "coefficients.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
