"""Figures for the three fixes (MIR, MVE, Anchor) vs EA and AMRW. Writes final/slides/f_*.png.
Run from research-20261201:  python3 fix_figs_local.py
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

OUT, END = "final/slides", "2025-07-03"
INK, PAPER, MUTED, GREY, LIGHT = "#1B2433", "#F5F3EE", "#5B6372", "#A9AFB9", "#D9D5CC"
BLUE, RED, GREEN = "#2F6DB5", "#B8322A", "#3F8A55"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 17, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.titleweight": "bold", "axes.titlesize": 19,
    "axes.titlelocation": "left", "legend.frameon": False})
W, H, DPI = 13.9, 6.2, 120
M = [("eq", "EA"), ("amrw", "AMRW"), ("amrwmir", "MIR"), ("amrwmve", "MVE"), ("amrwanc", "Anchor")]
SETS = [("core3", "Core 3"), ("core3_junk_x050", "+ junk"), ("allsig", "All 9")]
COL = {"EA": GREY, "AMRW": BLUE, "MIR": RED, "MVE": "#D08A2E", "Anchor": INK}
cols = ["c_barra_momentum", "c_barra_reversal", "c_ivol", "c_junk_x050"]


def sname(t, s, f):
    return f"{t}_{s}_{f}_eta300" if t == "amrw" else f"{t}_{s}_{f}"


S = pd.read_csv("results/report/junk_series.csv", parse_dates=["signal_date"], low_memory=False)
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
ir = lambda a: math.sqrt(252) * a.dropna().mean() / a.dropna().std()


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


# 1. IR on all nine, daily and monthly, full and post-COVID
fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
for ax, f in zip(axes, ("daily", "monthly")):
    x = np.arange(len(M))
    full = [ir(G[sname(t, "allsig", f)]["active_return"].loc["2000":]) for t, _ in M]
    post = [ir(G[sname(t, "allsig", f)]["active_return"].loc["2020":]) for t, _ in M]
    c = [COL[l] for _, l in M]
    ax.bar(x - 0.2, full, 0.38, color=c)
    ax.bar(x + 0.2, post, 0.38, color=c, alpha=0.45)
    for i in range(len(M)):
        ax.text(x[i] - 0.2, max(full[i], 0) + 0.03, f"{full[i]:.2f}", ha="center", fontsize=14)
        ax.text(x[i] + 0.2, max(post[i], 0) + 0.03, f"{post[i]:.2f}", ha="center", fontsize=14, color=MUTED)
    ax.set_xticks(x, [l for _, l in M]); ax.axhline(0, color=MUTED, lw=1)
    ax.set_title(f"All nine signals, {f}")
    ax.grid(axis="y", color=LIGHT, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel("Information ratio"); axes[0].set_ylim(-0.45, 2.15)
axes[1].legend(handles=[Patch(color=MUTED, label="2000 to Jul 2025"), Patch(color=MUTED, alpha=0.45, label="2020 to Jul 2025")],
               loc="upper right", fontsize=15)
save(fig, "f_ir")

# 2. junk share
rows = []
for t, l in M[1:]:
    v = []
    for f in ("daily", "monthly"):
        c = G[sname(t, "core3_junk_x050", f)][cols].dropna()
        sh = c["c_junk_x050"].abs() / c.abs().sum(1)
        v += [100 * sh.mean(), 100 * (sh < 0.01).mean()]
    rows.append((l, *v))
J = pd.DataFrame(rows, columns=["m", "d", "dz", "mo", "mz"])
fig, ax = plt.subplots(figsize=(W, H * 0.9))
yy = np.arange(len(J))[::-1]
ax.barh(yy + 0.2, J["d"], 0.38, color=[COL[m] for m in J.m])
ax.barh(yy - 0.2, J["mo"], 0.38, color=[COL[m] for m in J.m], alpha=0.45)
for y, (_, r) in zip(yy, J.iterrows()):
    ax.text(r.d + 0.5, y + 0.2, f"daily {r.d:.0f}%  (zero on {r.dz:.0f}% of days)", va="center", fontsize=14)
    ax.text(r.mo + 0.5, y - 0.2, f"monthly {r.mo:.0f}%  (zero on {r.mz:.0f}%)", va="center", fontsize=14, color=MUTED)
ax.axvline(25, color=RED, ls="--", lw=1.6); ax.text(25.4, len(J) - 0.55, "EA gives junk 25%", color=RED, fontsize=15)
ax.set_yticks(yy, J.m); ax.tick_params(axis="y", length=0); ax.set_xlim(0, 58)
ax.set_xlabel("Average junk share of total weight, core 3 + junk, 2000 to Jul 2025 (%)")
save(fig, "f_junk")

# 3. post-COVID heatmap for the fixes
cmap = LinearSegmentedColormap.from_list("rg", [RED, "#F1D9D4", PAPER, "#D4E7D7", GREEN])
fig, axes = plt.subplots(1, 2, figsize=(W, 0.62 * len(M) + 2.0), sharey=True)
for ax, f in zip(axes, ("daily", "monthly")):
    A = np.array([[ir(G[sname(t, s, f)]["active_return"].loc["2020":]) for s, _ in SETS] for t, _ in M])
    ax.imshow(A, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=16, fontweight="bold" if j == 2 else "normal")
    ax.add_patch(plt.Rectangle((1.5, -0.5), 1, len(M), fill=False, ec=INK, lw=2))
    ax.axhline(1.5, color=INK, lw=1.2)
    ax.set_xticks(range(len(SETS)), [s[1] for s in SETS]); ax.set_yticks(range(len(M)), [l for _, l in M])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{f.capitalize()}: {int((np.round(A, 2) > 0).sum())} of {A.size} positive")
save(fig, "f_postcovid")
