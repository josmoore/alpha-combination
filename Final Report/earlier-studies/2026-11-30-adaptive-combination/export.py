"""Export daily active return + turnover for the five selected strategies to one CSV (for slide charts)."""
import json
from pathlib import Path
import polars as pl
from config import OUT, SIGNALS
from compare import CODEX, frame

sel = json.loads((OUT / "selection.json").read_text())
kp = sorted((CODEX / "test_kappa_1").glob("daily_1_*.parquet"))
tr1 = sorted((CODEX / "train").glob("daily_1_*.parquet"))
S = {
    "Equal-Alpha Pooling": pl.read_parquet(OUT / "strategies" / "constant" / "daily.parquet"),
    "Ridge Regression (no TC adjustment)": pl.read_parquet(CODEX / "selected_adaptive_daily.parquet"),
    "Ridge Regression (TC adjustment)": pl.concat([pl.read_parquet(p) for p in tr1 + kp], how="vertical_relaxed"),
    "AMRW": pl.read_parquet(OUT / "strategies" / sel["selected_v1"] / "daily.parquet"),
}
def fr(d, n):
    f = frame(d, n)
    cs = [f"c_{x}" for x in SIGNALS if f"c_{x}" in d.columns]
    if cs:
        f = f.join(d.select(["execution_date", *cs]).unique("execution_date", keep="last"), on="execution_date", how="left")
    return f
out = pl.concat([fr(d, n).unique("execution_date", keep="last") for n, d in S.items()], how="vertical_relaxed")
dest = OUT / "slides"; dest.mkdir(parents=True, exist_ok=True)
out.write_csv(dest / "daily_all.csv")
print(out.group_by("strategy").agg(pl.len().alias("n"), pl.col("date").min().alias("first"), pl.col("date").max().alias("last")))
