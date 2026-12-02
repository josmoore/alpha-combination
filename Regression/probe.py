"""Probe: available sf-quant signal names, alpha coverage by year, prepared-panel years."""
import inspect, os
from datetime import date
from pathlib import Path
import polars as pl
import sf_quant.data as sfd
sfd.env(root=str(Path.home()), database="production")
PREP = Path.home() / "q-bot/five-signal-split-20261118/black-litterman/prepared"
print("sf_quant.data:", [n for n in dir(sfd) if not n.startswith("_")])
print("load_alphas", inspect.signature(sfd.load_alphas))
for fn in [n for n in dir(sfd) if "signal" in n.lower() or "alpha" in n.lower()]:
    print("  fn", fn)
a = None
for kw in ({}, {"names": None}):
    try:
        a = sfd.load_alphas(date(2010, 1, 4), date(2010, 1, 8), **kw); break
    except Exception as e:
        print("load_alphas", kw, "->", type(e).__name__, str(e)[:300])
if a is not None:
    print("columns", a.columns)
    print("SIGNALS 2010:", sorted(a["signal_name"].unique().to_list()))
names = sorted(a["signal_name"].unique().to_list()) if a is not None else []
cand = [n for n in names if any(k in n.lower() for k in ("mom", "rev"))]
print("momentum/reversal candidates:", cand)
for y in (2000, 2001, 2004):
    try:
        b = sfd.load_alphas(date(y, 1, 3), date(y, 1, 31), names=cand + ["barra_momentum", "barra_reversal", "ivol"])
        print(y, b.group_by("signal_name").agg(pl.len(), pl.col("date").min()).sort("signal_name"))
    except Exception as e:
        print(y, "error", str(e)[:300])
print("panel years", sorted(int(p.stem.split("_")[-1]) for p in PREP.glob("panel_*.parquet")))
print("assets years", sorted(int(p.stem.split("_")[-1]) for p in PREP.glob("assets_*.parquet")))
p = pl.read_parquet(PREP / "panel_2000.parquet") if (PREP / "panel_2000.parquet").exists() else None
if p is not None: print(p.columns, p.height, p["signal_date"].min())
a2 = pl.read_parquet(sorted(PREP.glob("assets_*.parquet"))[0]); print(a2.columns)
dr = Path.home() / "q-bot/adaptive-tc-20261130/results/daily_regression.parquet"
if dr.exists():
    d = pl.read_parquet(dr); print("daily_regression", d.columns[:12], d.height, d[d.columns[0]].min())
