"""Summary charts built only from results/base_portfolios.csv and results/marginal_tilts.csv."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "results/"
base = list(csv.DictReader(open(R + "base_portfolios.csv")))
tilt = list(csv.DictReader(open(R + "marginal_tilts.csv")))
periods = [("train_2005_2014", "Train 2005-14"), ("test_2015_on", "Test 2015-26")]
mandates = [("long_short", "Long-short"), ("long_only", "Long-only")]
methods = [("equal", "Equal weight"), ("ridge", "Ridge 252/0.5")]
signals = [("barra_momentum", "Barra momentum"), ("barra_reversal", "Barra reversal"), ("ivol", "ivol")]

def get(rows, **k):
    out = [r for r in rows if all(r[a] == b for a, b in k.items())]
    assert len(out) == 1, k
    return out[0]

# 1. IR grid of each method.
rows = [(m, md) for m in methods for md in mandates]
ir = np.array([[float(get(base, method=m[0], mandate=md[0], period=p[0])["information_ratio"]) for p in periods] for m, md in rows])
fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(ir, cmap="RdYlGn", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(2), [p[1] for p in periods]); ax.set_yticks(range(4), [f"{m[1]}, {md[1]}" for m, md in rows])
for i, (m, md) in enumerate(rows):
    for j, p in enumerate(periods):
        r = get(base, method=m[0], mandate=md[0], period=p[0])
        ax.text(j, i, f"IR {float(r['information_ratio']):.2f}\nactive {100*float(r['annual_active_return']):.1f}%/yr\nrealized TE {100*float(r['realized_te']):.1f}%",
                ha="center", va="center", fontsize=10)
ax.set_title("Information ratio by method (gross, 2.5% predicted TE cap)")
fig.colorbar(im, label="Information ratio"); fig.tight_layout(); fig.savefig(R + "figures/method_ir_grid.png", dpi=200); plt.close(fig)

# 2. Marginal tilt performance: annual tilt return (bp) with t-stats, and change in IR.
fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharey="row")
cols = [(p, md) for p in periods for md in mandates]
x = np.arange(len(signals)); width = 0.38
for c, (p, md) in enumerate(cols):
    for k, m in enumerate(methods):
        rs = [get(tilt, method=m[0], mandate=md[0], period=p[0], signal=s[0]) for s in signals]
        bp = [float(r["tilt_annual_return_bp"]) for r in rs]
        t = [float(r["tilt_t_stat"]) for r in rs]
        dir_ = [float(r["delta_ir"]) for r in rs]
        b1 = axes[0, c].bar(x + (k - .5) * width, bp, width, label=m[1])
        for bar, tv in zip(b1, t):
            h = bar.get_height()
            axes[0, c].text(bar.get_x() + bar.get_width() / 2, h + (0.6 if h >= 0 else -0.6), f"t={tv:.1f}",
                            ha="center", va="bottom" if h >= 0 else "top", fontsize=7)
        axes[1, c].bar(x + (k - .5) * width, dir_, width, label=m[1])
    for r in (0, 1):
        axes[r, c].axhline(0, color="k", lw=.6); axes[r, c].set_xticks(x, [s[1] for s in signals], fontsize=8)
    axes[0, c].set_title(f"{p[1]}, {md[1]}")
axes[0, 0].set_ylabel("Tilt return (bp per year)"); axes[1, 0].set_ylabel("Change in portfolio IR")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Marginal effect of a 1% tilt toward each signal (tilted minus base active portfolio)")
fig.tight_layout(); fig.savefig(R + "figures/tilt_performance_grid.png", dpi=200); plt.close(fig)
print("done")
