"""OLS coefficient charts (standardized) for the 6 regressions, from results/report/fits_ols.csv (local)."""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).parent / "results"; D = R / "charts"
F = pd.read_csv(R / "report/fits_ols.csv", parse_dates=["signal_date"])
WCOL = {"expanding": "#2ca02c", "roll5y": "#1f77b4", "decay3y": "#ff7f0e"}
WLAB = {"expanding": "Expanding (since 2000)", "roll5y": "5-year rolling", "decay3y": "3-year half-life decay"}
SIG = [("barra_momentum", "Barra momentum"), ("barra_reversal", "Barra reversal"), ("ivol", "Idiosyncratic volatility")]
for freq, scale, unit in (("daily", 1e4, "bp of next-day excess return per 1 s.d. of alpha"),
                          ("monthly", 1e2, "% of next-month excess return per 1 s.d. of alpha")):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, (s, lab) in zip(axes, SIG):
        for w in WCOL:
            q = F[(F.freq == freq) & (F.window == w)].sort_values("signal_date")
            ax.plot(q.signal_date, q[f"bz_{s}"] * scale, color=WCOL[w], lw=1.5, label=WLAB[w])
        ax.axhline(0, color="#999", lw=.8)
        ax.set_title(lab, fontsize=13, weight="bold", loc="left")
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
    axes[0].legend(frameon=False, fontsize=10, ncol=3, loc="lower right")
    axes[1].set_ylabel(unit, fontsize=11)
    fig.suptitle(f"{'Daily' if freq == 'daily' else 'Monthly'} OLS regression coefficients (standardized alphas), 2005–2025",
                 fontsize=14, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / f"coefficients_ols_{freq}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("ok")
