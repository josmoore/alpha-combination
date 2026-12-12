"""Independent check: recompute the training grid from the raw daily backtest files.

Run on your Mac:  python verify_grid.py
Reads results/grid/grid_*.parquet (one row per day per setting, written by the
Fulton jobs) and results/coefficients.parquet. Uses only pandas.
"""
import glob
import numpy as np
import pandas as pd

g = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("results/grid/grid_*.parquet")))
print("raw rows:", len(g), "| days:", g["execution_date"].nunique(), "| settings:", g.groupby(["half_life", "penalty"]).ngroups)
print("first/last day:", g["execution_date"].min(), g["execution_date"].max())

out = g.groupby(["half_life", "penalty"])["active_return"].agg(
    days="count", annual_return=lambda x: x.mean() * 252,
    realized_te=lambda x: x.std() * np.sqrt(252), ir=lambda x: np.sqrt(252) * x.mean() / x.std())
print("\nRecomputed IR grid (rows = half-life, columns = penalty):")
print(out["ir"].unstack().round(3))

saved = pd.read_csv("results/grid_training_summary.csv").set_index(["half_life", "penalty"])
diff = (out["ir"] - saved["information_ratio"]).abs().max()
print("\nmax difference vs grid_training_summary.csv:", diff)

# Why the penalty barely matters: ridge with a zero prior mostly rescales the
# coefficients. The optimizer ignores scale, so only the DIRECTION matters.
c = pd.read_parquet("results/coefficients.parquet")
cols = ["coef_barra_momentum", "coef_barra_reversal", "coef_ivol"]
c = c[c["execution_date"] <= pd.Timestamp("2014-12-31").date()]
print("\nMean coefficient size and direction vs penalty 0.5, half-life 252:")
h = c[c["half_life"] == 252]
ref = h[h["penalty"] == 0.5].set_index("execution_date")[cols]
for p, x in h.groupby("penalty"):
    x = x.set_index("execution_date")[cols].loc[ref.index]
    cos = (x.values * ref.values).sum(1) / np.linalg.norm(x.values, axis=1) / np.linalg.norm(ref.values, axis=1)
    print(f"  penalty {p:>5}: mean |coef| {np.abs(x.values).mean():.2e}   mean cosine with penalty 0.5: {cos.mean():.4f}")

print("\nIR by year, selected 252/0.5:")
s = g[(g.half_life == 252) & (g.penalty == 0.5)].copy()
s["year"] = pd.to_datetime(s["execution_date"]).dt.year
print(s.groupby("year")["active_return"].apply(lambda x: round(np.sqrt(252) * x.mean() / x.std(), 2)).to_string())
