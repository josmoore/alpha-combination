"""IR-by-rebalancing-frequency charts from results/report/amrw_walk_forward.csv (local)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).parent / "results"; D = R / "charts"
W = pd.read_csv(R / "report/amrw_walk_forward.csv"); W = W[W.set == "core3"]
FR = [("daily", "Daily"), ("weekly", "Weekly\n(every 5 sessions)"), ("semimonthly", "Twice a month"), ("monthly", "Monthly")]
for split, lab, fn in (("train 2000-2019 / test 2020-2025", "2020–2025 (AMRW η chosen on 2000–2019)", "ir_by_frequency_2020_2025.png"),
                       ("train 2000-2014 / test 2015-2025", "2015–2025 (AMRW η chosen on 2000–2014)", "ir_by_frequency_2015_2025.png")):
    q = W[W.split == split].set_index("freq")
    x = np.arange(len(FR))
    amrw = [q.loc[f, "test_ir_daily"] for f, _ in FR]; eq = [q.loc[f, "eq_test_ir_daily"] for f, _ in FR]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x, eq, marker="o", ms=9, lw=2.2, color="black", label="Equal-Alpha Pooling")
    ax.plot(x, amrw, marker="o", ms=9, lw=2.2, color="#d62728", label="AMRW (V1)")
    for xi, a, e in zip(x, amrw, eq):
        close = abs(a - e) < 0.06
        ax.annotate(f"{a + 0:.2f}".replace("-0.00", "0.00"), (xi, a), textcoords="offset points", xytext=(18 if close else 0, 10 if a >= e else -20),
                    ha="center", color="#d62728", fontsize=11, weight="bold")
        ax.annotate(f"{e + 0:.2f}".replace("-0.00", "0.00"), (xi, e), textcoords="offset points", xytext=(-18 if close else 0, -20 if a >= e else 10),
                    ha="center", color="black", fontsize=11)
    ax.axhline(0, color="#999", lw=.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\nAMRW η = {q.loc[f, 'chosen_eta']:g}" for f, l in FR], fontsize=11)
    ax.set_xlim(-0.4, len(FR) - 0.6); lo, hi = min(amrw + eq), max(amrw + eq); ax.set_ylim(lo - 0.15, hi + 0.15)
    ax.set_xlabel("Rebalancing frequency (not to scale)", fontsize=12); ax.set_ylabel("Information ratio (out of sample)", fontsize=12)
    ax.set_title(f"Out-of-sample information ratio by rebalancing frequency\n{lab}", fontsize=13, weight="bold", loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5"); ax.legend(frameon=False, fontsize=11, loc="lower left")
    fig.text(0.01, -0.08, "Core 3 signals (Barra momentum, Barra reversal, ivol). Gross of costs, 2.5% TE target. IR from daily active returns.",
             fontsize=9, color="#555")
    fig.savefig(D / fn, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
print(W[["freq", "split", "chosen_eta"]].to_string(index=False))
