"""Per-date out-of-sample forecast tests for the 6 OLS regressions (Fulton login node).
For each decision date t and regression r: forecast yhat_i = a_rt + alpha_i' b_rt (coefficients fitted only on
labels realized by t), realized y_i = next-day / next-month excess return. Cross-sectional OLS of y on yhat gives the
Fama-MacBeth slope lambda_t; also Pearson and Spearman (rank) ICs. Writes results/report/forecast_tests_ols.csv."""
import numpy as np
import polars as pl
from config import OUT, CORE, PORT_START_REG, WINDOWS
from run import daily_labels, CORE_COLS
import regress as R

_, obs = daily_labels()
mlab = pl.read_parquet(OUT / "monthly_labels.parquet").select("signal_date", "barrid", *CORE_COLS, "y")
fits = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok") & (pl.col("method") == "ols"))
rows = []
for freq, data in (("daily", obs), ("monthly", mlab)):
    data = data.filter(pl.col("signal_date") >= PORT_START_REG)
    var = {w: {r["signal_date"]: r for r in fits.filter((pl.col("freq") == freq) & (pl.col("window") == w)).to_dicts()}
           for w in WINDOWS[freq]}
    for g in data.partition_by("signal_date"):
        d = g["signal_date"][0]
        x = g.select(CORE_COLS).to_numpy(); y = g["y"].to_numpy()
        if len(y) < 100:
            continue
        for w, fr in var.items():
            r = fr.get(d)
            if r is None:
                continue
            yh = r["intercept"] + x @ np.array([r[f"b_{s}"] for s in CORE])
            v = yh.var()
            lam = float(((yh - yh.mean()) * (y - y.mean())).mean() / v) if v > 0 else float("nan")
            rows.append(dict(freq=freq, window=w, signal_date=d, n=len(y), fm_slope=lam,
                             ic=float(np.corrcoef(yh, y)[0, 1]), ic_rank=R.spearman(yh, y)))
    print(freq, "done", flush=True)
pl.DataFrame(rows).sort("freq", "window", "signal_date").write_csv(OUT / "report" / "forecast_tests_ols.csv")
print("written", len(rows))
