"""Slide figures for the final signal-combination deck (9 Dec 2026).

Reads results/report/junk_series.csv (local export) and writes PNGs to final/slides/.
Picks up the three fixes (amrwmir / amrwmve / amrwanc) automatically once they are exported.
Run from research-20261201:  python3 slides_figs_local.py
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

OUT = "final/slides"
os.makedirs(OUT, exist_ok=True)
END = "2025-07-03"
INK, PAPER, MUTED, GREY, LIGHT = "#1B2433", "#F5F3EE", "#5B6372", "#A9AFB9", "#D9D5CC"
BLUE, RED, GREEN = "#2F6DB5", "#B8322A", "#3F8A55"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 17, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.titleweight": "bold", "axes.titlesize": 19,
    "axes.titlelocation": "left", "legend.frameon": False})
W, H, DPI = 13.9, 6.2, 120

METHODS = [("eq", "EA"), ("amrw", "AMRW"), ("amrwneg", "Signed AMRW"), ("amrwrp", "Ridge-pull"),
           ("amrwhy2", "Hybrid"), ("amrwcap", "Ridge-cap"), ("amrwmir", "Fix 1: MIR"),
           ("amrwmve", "Fix 2: MVE"), ("amrwanc", "Fix 3: Anchor")]
SETS = [("core3", "Core 3"), ("core3_junk_x050", "+ junk"), ("plus_mom", "+ mom"),
        ("plus_mom_junk_x050", "+ mom\n+ junk"), ("allsig", "All 9")]
CRISES = [("2008-09-01", "2009-06-30"), ("2020-02-15", "2020-05-31")]


def sname(tag, s, f):
    if tag in ("amrw", "amrwneg"):
        return f"{tag}_{s}_{f}_eta300"
    return f"{tag}_{s}_{f}"


S = pd.read_csv("results/report/junk_series.csv", parse_dates=["signal_date"], low_memory=False)
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
have = lambda n: n in G and G[n]["active_return"].notna().sum() > 250
present = [(t, l) for t, l in METHODS if any(have(sname(t, s, f)) for s, _ in SETS for f in ("daily", "monthly"))]


def ir(a):
    a = a.dropna()
    return math.sqrt(252) * a.mean() / a.std()


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


# 1. screen -------------------------------------------------------------------------------------------------
NICE = dict(barra_reversal="Barra reversal", reversal="Reversal", ivol="Idiosyncratic vol", qmj="Quality (QMJ)",
            bab="Betting against beta", bma_rev="BMA reversal", barra_momentum="Barra momentum",
            momentum="Momentum", path_area="Path-area momentum", illiq="Illiquidity")
scr = {k: ir(G[f"ls_{k}_daily"]["active_return"].loc["2000":"2019"]) for k in NICE if have(f"ls_{k}_daily")}
scr = pd.Series(scr).sort_values()
fig, ax = plt.subplots(figsize=(W, H))
ax.barh([NICE[k] for k in scr.index], scr.values, color=[BLUE if v > 0 else RED for v in scr.values], height=0.66)
for i, v in enumerate(scr.values):
    ax.text(v + (0.04 if v > 0 else -0.04), i, f"{v:.2f}", va="center", ha="left" if v > 0 else "right", fontsize=16)
ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel("Information ratio alone: long-short, zero beta, 1% TE, daily, 2000-2019")
ax.set_xlim(-1.1, 3.2)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "s_screen")

# 2. IR of each method on all nine signals ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
for ax, f in zip(axes, ("daily", "monthly")):
    rows = [(l, ir(G[sname(t, "allsig", f)]["active_return"].loc["2000":END]),
             ir(G[sname(t, "allsig", f)]["active_return"].loc["2020":END])) for t, l in present
            if have(sname(t, "allsig", f))]
    x = np.arange(len(rows))
    full = [r[1] for r in rows]; post = [r[2] for r in rows]
    c1 = [GREY if r[0] == "EA" else BLUE for r in rows]
    ax.bar(x - 0.2, full, 0.38, color=c1, label="2000 to Jul 2025")
    ax.bar(x + 0.2, post, 0.38, color=c1, alpha=0.45, label="2020 to Jul 2025")
    for i in range(len(rows)):
        ax.text(x[i] - 0.2, full[i] + 0.03, f"{full[i]:.2f}", ha="center", fontsize=13)
        ax.text(x[i] + 0.2, max(post[i], 0) + 0.03, f"{post[i]:.2f}", ha="center", fontsize=13, color=MUTED)
    lab = {"Signed AMRW": "Signed\nAMRW", "Ridge-pull": "Ridge-\npull", "Ridge-cap": "Ridge-\ncap", "Hybrid": "Hybrid",
           "Fix 1: MIR": "Fix 1\nMIR", "Fix 2: MVE": "Fix 2\nMVE", "Fix 3: Anchor": "Fix 3\nAnchor"}
    ax.set_xticks(x, [lab.get(r[0], r[0]) for r in rows], fontsize=14)
    ax.set_ylim(0, 2.15)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(f"{f.capitalize()} rebalancing")
    ax.grid(axis="y", color=LIGHT, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Information ratio")
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=BLUE, label="2000 to Jul 2025"), Patch(color=BLUE, alpha=0.45, label="2020 to Jul 2025")],
               loc="upper right", fontsize=15)
save(fig, "s_allsig_ir")

# 3. cumulative active return, daily, all nine --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, H))
for lo, hi in CRISES:
    ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color=LIGHT, alpha=0.7, lw=0)
lines = [("eq", "EA", GREY, "-"), ("amrw", "AMRW", RED, "-"), ("amrwrp", "Ridge-pull", BLUE, "-"),
         ("amrwcap", "Ridge-cap", INK, "--")]
for t, l, c, ls in lines:
    n = sname(t, "allsig", "daily")
    if not have(n):
        continue
    cum = 100 * G[n]["active_return"].fillna(0).loc["2000":END].cumsum()
    ax.plot(cum.index, cum.values, color=c, ls=ls, lw=2.6 if t in ("amrw", "eq") else 2)
    ax.text(cum.index[-1] + pd.Timedelta(days=60), cum.values[-1], f"{l}  {cum.values[-1]:.0f}%", va="center",
            color=c, fontsize=16, fontweight="bold")
ax.set_ylabel("Cumulative active return (sum of daily, %)")
ax.text(pd.Timestamp("2008-10-01"), ax.get_ylim()[1] * 0.97, "crisis\nwindows", color=MUTED, fontsize=13, va="top")
ax.grid(axis="y", color=LIGHT, lw=0.8); ax.set_axisbelow(True)
ax.set_xlim(pd.Timestamp("2000-01-01"), pd.Timestamp("2029-06-01"))
ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2000, 2025, 4)], [str(y) for y in range(2000, 2025, 4)])
save(fig, "s_cum")

# 4. post-COVID heatmap -------------------------------------------------------------------------------------
cmap = LinearSegmentedColormap.from_list("rg", [RED, "#F1D9D4", PAPER, "#D4E7D7", GREEN])
fig, axes = plt.subplots(1, 2, figsize=(W, 0.62 * len(present) + 2.2), sharey=True)
for ax, f in zip(axes, ("daily", "monthly")):
    M = np.full((len(present), len(SETS)), np.nan)
    for i, (t, l) in enumerate(present):
        for j, (s, _) in enumerate(SETS):
            n = sname(t, s, f)
            if have(n):
                M[i, j] = ir(G[n]["active_return"].loc["2020":END])
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=15,
                        fontweight="bold" if j == len(SETS) - 1 else "normal")
    ax.add_patch(plt.Rectangle((len(SETS) - 1.5, -0.5), 1, len(present), fill=False, ec=INK, lw=2))
    if len(present) > 6:
        ax.axhline(5.5, color=INK, lw=1.5)
    ax.set_xticks(range(len(SETS)), [s[1] for s in SETS], fontsize=14)
    ax.set_yticks(range(len(present)), [p[1] for p in present])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    pos = int(np.nansum(np.round(M, 2) > 0)); tot = int(np.isfinite(M).sum())
    ax.set_title(f"{f.capitalize()} rebalancing: {pos} of {tot} positive")
save(fig, "s_postcovid")

# 5. AMRW minus EA by year ----------------------------------------------------------------------------------
d = (G[sname("amrw", "allsig", "daily")]["active_return"] - G["eq_allsig_daily"]["active_return"]).loc[:END]
y = 100 * d.groupby(d.index.year).sum()
crisis_years = {2008, 2009, 2020}
fig, ax = plt.subplots(figsize=(W, H))
ax.bar(y.index, y.values, color=[BLUE if k in crisis_years else GREY for k in y.index], width=0.72)
for k, v in y.items():
    if k in crisis_years:
        ax.text(k, v + 0.8, f"+{v:.0f}", ha="center", fontsize=16, fontweight="bold")
ax.axhline(0, color=MUTED, lw=1)
ax.set_ylabel("AMRW minus EA, percentage points")
ax.grid(axis="y", color=LIGHT, lw=0.8); ax.set_axisbelow(True)
share = sum(d.loc[lo:hi].sum() for lo, hi in CRISES) / d.sum()
ax.text(0.99, 0.95, f"Crisis windows alone: {100 * share:.0f}% of the total lead", transform=ax.transAxes,
        ha="right", fontsize=16, color=MUTED)
save(fig, "s_yearly")

# 6. junk share ---------------------------------------------------------------------------------------------
rows = []
for t, l in present:
    if t == "eq":
        continue
    v = []
    for f in ("daily", "monthly"):
        n = sname(t, "core3_junk_x050", f)
        if not have(n) or "c_junk_x050" not in G[n]:
            v.append(np.nan); continue
        c = G[n][[x for x in ("c_barra_momentum", "c_barra_reversal", "c_ivol", "c_junk_x050")]].dropna()
        v.append(100 * (c["c_junk_x050"].abs() / c.abs().sum(1)).mean())
    rows.append((l, *v))
J = pd.DataFrame(rows, columns=["m", "daily", "monthly"]).dropna(how="all", subset=["daily", "monthly"])
J = J.sort_values("monthly", ascending=True)
fig, ax = plt.subplots(figsize=(W, H))
yy = np.arange(len(J))
ax.barh(yy + 0.2, J["daily"], 0.38, color=BLUE, label="Daily")
ax.barh(yy - 0.2, J["monthly"], 0.38, color=BLUE, alpha=0.45, label="Monthly")
for i, (dv, mv) in enumerate(zip(J["daily"], J["monthly"])):
    ax.text(max(dv, 0) + 0.6, i + 0.2, f"{dv:.0f}%", va="center", fontsize=14)
    ax.text(max(mv, 0) + 0.6, i - 0.2, f"{mv:.0f}%", va="center", fontsize=14, color=MUTED)
ax.axvline(25, color=RED, ls="--", lw=1.6)
ax.text(25.5, len(J) - 0.45, "EA gives junk 25%", color=RED, fontsize=15)
ax.set_yticks(yy, J["m"]); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Average share of total weight on the junk signal, core 3 + junk, 2000 to Jul 2025 (%)")
ax.legend(loc="lower right", fontsize=15)
save(fig, "s_junk")

# 7. AMRW weights by family, daily, all nine ----------------------------------------------------------------
FAM = [("Reversal", ["reversal", "barra_reversal", "bma_rev"], RED), ("Low risk", ["bab", "ivol"], BLUE),
       ("Quality", ["qmj"], "#7A8FB0"), ("Momentum", ["momentum", "barra_momentum", "path_area"], GREY)]
x = G[sname("amrw", "allsig", "daily")]
Wt = x[[f"c_{s}" for _, ss, _ in FAM for s in ss]].abs()
Wt = Wt.div(Wt.sum(1), axis=0).resample("ME").mean()
F = pd.DataFrame({n: Wt[[f"c_{s}" for s in ss]].sum(1) for n, ss, _ in FAM}).dropna()
fig, ax = plt.subplots(figsize=(W, H))
ax.stackplot(F.index, [100 * F[n] for n, _, _ in FAM], colors=[c for _, _, c in FAM], alpha=0.9, lw=0)
cum = 0
for n, _, c in FAM:
    mid = cum + 50 * F[n].iloc[-12:].mean()
    ax.text(F.index[-1] + pd.Timedelta(days=90), mid, n, va="center", color=c, fontsize=16, fontweight="bold")
    cum += 100 * F[n].iloc[-12:].mean()
ax.set_ylim(0, 100); ax.set_ylabel("Share of total weight (%)")
ax.set_xlim(F.index[0], F.index[-1] + pd.Timedelta(days=1300))
ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2000, 2025, 4)], [str(y) for y in range(2000, 2025, 4)])
save(fig, "s_weights")

# 8. realized TE vs target, daily, all nine -----------------------------------------------------------------
rows = [(l, 100 * math.sqrt(252) * G[sname(t, "allsig", "daily")]["active_return"].loc["2000":END].std())
        for t, l in present if have(sname(t, "allsig", "daily"))]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(W, H * 0.85))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[GREY if r[0] == "EA" else BLUE for r in rows], height=0.62)
for i, r in enumerate(rows):
    ax.text(r[1] + 0.08, i, f"{r[1]:.1f}%", va="center", fontsize=15)
ax.axvline(2.5, color=RED, ls="--", lw=1.8)
ax.text(2.55, len(rows) - 0.5, "2.5% predicted-TE target", color=RED, fontsize=15)
ax.set_xlabel("Realized tracking error, daily, all nine signals, 2000 to Jul 2025 (%)")
ax.tick_params(axis="y", length=0)
save(fig, "s_te")
print("methods present:", [p[1] for p in present])
