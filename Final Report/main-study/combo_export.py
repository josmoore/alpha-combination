"""Export daily series of the core-3 strategies (Equal-Alpha, 12 regression variants, AMRW at each eta) to one CSV
for the signal-combination report (Fulton login node; light)."""
import polars as pl
from config import OUT, ETAS, CORE
names = [f"eq_core3_{f}" for f in ("daily", "monthly")]
names += [f"reg_{f}_{m}_{w}" for f in ("daily", "monthly") for m in ("ols", "ridge") for w in ("roll5y", "decay3y", "expanding")]
names += [f"amrw_core3_{f}_eta{e:g}" for f in ("daily", "monthly") for e in ETAS]
keep = ["signal_date", "rebalance", "active_return", "portfolio_return", "benchmark_return", "turnover", "predicted_te",
        *[f"c_{s}" for s in CORE]]
out = []
for n in names:
    d = pl.read_parquet(OUT / "strategies" / n / "daily.parquet")
    d = d.select([c for c in keep if c in d.columns]).with_columns(pl.lit(n).alias("strategy"))
    out.append(d)
pl.concat(out, how="diagonal_relaxed").sort("strategy", "signal_date").write_csv(OUT / "report" / "combo_series_core3.csv")
f = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok"))
f.select("freq", "window", "method", "signal_date", *[f"b_{s}" for s in CORE], *[f"bz_{s}" for s in CORE]).write_csv(OUT / "report" / "fits_all.csv")
print("written", sum(x.height for x in out), "rows;", f.height, "fits")
