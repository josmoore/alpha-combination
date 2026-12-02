"""Rolling 2-year Newey-West t-statistics of forecast quality for the 6 OLS regressions (local; CSV input)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).parent / "results"; D = R / "charts"
F = pd.read_csv(R / "report/forecast_tests_ols.csv", parse_dates=["signal_date"])
WCOL = {"expanding": "#2ca02c", "roll5y": "#1f77b4", "decay3y": "#ff7f0e"}
WLAB = {"expanding": "Expanding (full window, since 2000)", "roll5y": "5-year rolling window", "decay3y": "3-year half-life decay"}
WIN = {"daily": 504, "monthly": 24}; LAGS = {"daily": 5, "monthly": 2}


def nw_t(x, lags):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


out = []
for (freq, w), g in F.groupby(["freq", "window"]):
    g = g.sort_values("signal_date").reset_index(drop=True)
    for stat in ("fm_slope", "ic_rank"):
        vals = g[stat].to_numpy()
        for k in range(WIN[freq] - 1, len(g)):
            out.append(dict(freq=freq, window=w, stat=stat, end=g.signal_date[k], t=nw_t(vals[k - WIN[freq] + 1:k + 1], LAGS[freq]),
                            mean=np.nanmean(vals[k - WIN[freq] + 1:k + 1])))
T = pd.DataFrame(out); T.to_csv(R / "report/rolling_2y_tstats.csv", index=False)

for stat, name, fn in (("fm_slope", "Fama–MacBeth slope of realized on predicted excess return", "rolling_tstat_fm_slope.png"),
                       ("ic_rank", "rank IC (Spearman) between predicted and realized excess return", "rolling_tstat_rank_ic.png")):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, freq in zip(axes, ("daily", "monthly")):
        for w in WCOL:
            q = T[(T.freq == freq) & (T.window == w) & (T.stat == stat)]
            ax.plot(q.end, q.t, color=WCOL[w], lw=1.6, label=WLAB[w])
        for y in (2, -2):
            ax.axhline(y, color="#d62728", ls="--", lw=1)
        ax.axhline(0, color="#999", lw=.8)
        ax.set_title(f"{'Daily fits → next-day' if freq == 'daily' else 'Monthly fits → next-month'} excess return "
                     f"(rolling {WIN[freq]} {'trading days' if freq == 'daily' else 'months'})", fontsize=12, weight="bold", loc="left")
        ax.set_ylabel("Newey–West t-statistic")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left", ncol=3)
    fig.suptitle(f"Rolling 2-year t-statistic: {name}\nOLS regressions, out-of-sample forecasts from 2005; plotted at window end; dashed lines = ±2",
                 fontsize=13, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / fn, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# summary: share of windows significantly positive / negative
S = T.assign(pos=T.t > 2, neg=T.t < -2).groupby(["stat", "freq", "window"]).agg(
    windows=("t", "size"), median_t=("t", "median"), share_t_above_2=("pos", "mean"), share_t_below_minus2=("neg", "mean"),
    mean_stat=("mean", "mean")).round(3)
print(S.to_string())
