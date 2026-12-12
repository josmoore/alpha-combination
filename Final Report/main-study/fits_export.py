"""Export OLS fit coefficients to CSV for local charting (Fulton login node)."""
import polars as pl
from config import OUT, CORE, PORT_START_REG
f = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok") & (pl.col("method") == "ols") & (pl.col("signal_date") >= PORT_START_REG))
f.select("freq", "window", "signal_date", "intercept", *[f"b_{s}" for s in CORE], *[f"bz_{s}" for s in CORE]).write_csv(OUT / "report" / "fits_ols.csv")
print("written", f.height)
