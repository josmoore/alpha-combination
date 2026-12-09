"""Export daily series for the 5% predicted-TE runs (tasks 143-166) to results/report/te5_series.csv (light)."""
import polars as pl
from config import OUT, STRATEGIES
names = [s["name"] for s in STRATEGIES if s["name"].endswith("_te5")]
keep = ["signal_date", "rebalance", "active_return", "portfolio_return", "benchmark_return", "turnover", "predicted_te"]
out = []
for n in names:
    p = OUT / "strategies" / n / "daily.parquet"
    if not p.exists():
        print("missing", n); continue
    d = pl.read_parquet(p)
    extra = [c for c in d.columns if c.startswith(("c_", "s_", "anchor_")) and not c.startswith("c_prev_") and c not in keep]
    out.append(d.select([c for c in keep if c in d.columns] + extra).with_columns(pl.lit(n).alias("strategy")))
pl.concat(out, how="diagonal_relaxed").sort("strategy", "signal_date").write_csv(OUT / "report" / "te5_series.csv")
print("wrote te5_series.csv", len(out), "strategies")
