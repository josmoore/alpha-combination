"""Readable summary of the pilot outputs (runs on the Fulton login node; light)."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from datetime import date
from config import OUT, CORE
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(40)

SKIP = True
print("=== monthly labels / blocks")
b = pl.read_parquet(OUT / "monthly_blocks.parquet")
ml = pl.read_parquet(OUT / "monthly_labels.parquet")
print(ml.group_by("signal_date").agg(pl.len().alias("n"), pl.col("y").mean().alias("y_mean"), pl.col("y").std().alias("y_sd"), pl.col("R_i").mean().alias("R_mean")).sort("signal_date").head(4))

print("=== prediction metrics preview (all dates from 2005)")
m = pl.read_parquet(OUT / "prediction_daily_metrics.parquet")
print(m.group_by("freq", "window", "method").agg(pl.len().alias("dates"), pl.col("ic_rank").mean().alias("rank_ic"), pl.col("ic").mean().alias("ic"),
      (1 - pl.col("sse").sum() / pl.col("sum_y2").sum()).alias("oos_r2_zero"),
      (1 - pl.col("sse_cs").sum() / pl.col("sum_yc2").sum()).alias("oos_r2_cs"), pl.col("hit").mean().alias("hit")).sort("freq", "window", "method"))

print("=== pilot backtests")
for d in sorted((OUT / "pilot").iterdir()):
    print("\n---", d.name, json.loads((d / "run.json").read_text())["status"])
    x = pl.read_parquet(d / "daily.parquet")
    cols = [c for c in x.columns if c.startswith("c_") and not c.startswith("c_prev")]
    print("rows", x.height, "rebalances", x["rebalance"].sum(), "first", x["signal_date"].min(), "last", x["signal_date"].max())
    print("predicted_te max", x["predicted_te"].max(), "mean active (bp/day)", round(x["active_return"].mean() * 1e4, 3),
          "turnover sum", x["turnover"].sum())
    show = ["signal_date", "rebalance", *cols, "predicted_te", "turnover", "active_return"]
    show += [c for c in ("fit_date", "score_index", "score_available_used") if c in x.columns]
    show += [c for c in x.columns if c.startswith("g_") and not c.startswith("g_used")][:5]
    print(x.filter(pl.col("rebalance")).select([c for c in show if c in x.columns]).head(8))
    if "score_index" in x.columns:
        r = x.filter(pl.col("rebalance")).with_row_index("k").filter(pl.col("score_index").is_not_null())
        print("score lag (decisions):", (r["k"].cast(pl.Int64) - r["score_index"].cast(pl.Int64)).value_counts())
    if (d / "events.csv").exists():
        print("events:", pl.read_csv(d / "events.csv").group_by("kind").len())
