"""Export daily series for the junk-signal test (core 3 + one junk signal) and the core-3 baselines to one CSV
(Fulton login node; light). Output: results/report/junk_series.csv."""
import polars as pl
from config import OUT, CORE, JUNK
names = [f"eq_core3_{f}" for f in ("daily", "monthly")] + [f"amrw_core3_{f}_eta300" for f in ("daily", "monthly")]
names += [f"{k}_core3_{j}_{f}{'_eta300' if k == 'amrw' else ''}" for j in JUNK for f in ("daily", "monthly")
          for k in ("eq", "amrw")]
names += [f"amrwneg_{s}_{f}_eta300" for s in ("core3", "core3_junk_x050") for f in ("daily", "monthly")]
names += [f"eq_plus_mom_{f}" for f in ("daily", "monthly")] + [f"amrw_plus_mom_{f}_eta300" for f in ("daily", "monthly")]
names += [f"eq_plus_mom_junk_x050_{f}" for f in ("daily", "monthly")] + [f"amrw_plus_mom_junk_x050_{f}_eta300" for f in ("daily", "monthly")]
from config import RIDGE_SETS
names += [f"{v}_{s}_{f}" for v in ("amrwrp", "amrwhy") for s in RIDGE_SETS for f in ("daily", "monthly")]
names += [f"{v}_{s}_{f}" for v in ("amrwhy2", "amrwcap") for s in RIDGE_SETS for f in ("daily", "monthly")]
names += ["fixed_core3_bab001_daily", "fixed_core3_bab1_daily"]
from config import ALL_SIGS
names += [f"ls_{s}_daily" for s in ALL_SIGS]
names += [f"{m}_allsig_{f}{suf}" for f in ("daily", "monthly") for m, suf in
          (("eq", ""), ("amrw", "_eta300"), ("amrwneg", "_eta300"), ("amrwrp", ""), ("amrwhy2", ""), ("amrwcap", ""))]
names += [f"{t}_{s}_{f}" for t in ("amrwmir", "amrwmve", "amrwanc") for s in ("core3", "core3_junk_x050", "allsig")
          for f in ("daily", "monthly")]
names += [f"{t}_plus_mom_{f}" for t in ("amrwmve", "amrwanc") for f in ("daily", "monthly")]
names += [f"amrwavg{k}_{s}_monthly" for k in (3, 6, 12) for s in ("core3", "plus_mom", "allsig", "core3_junk_x050")]
keep = ["signal_date", "rebalance", "active_return", "portfolio_return", "benchmark_return", "turnover", "predicted_te",
        *[f"c_{s}" for s in CORE + JUNK]]
out = []
for n in names:
    p = OUT / "strategies" / n / "daily.parquet"
    if not p.exists():
        print("missing", n); continue
    d = pl.read_parquet(p)
    extra = [c for c in d.columns if (c.startswith(("c_", "s_", "cap_", "t_", "anchor_")) and not c.startswith("c_prev_")) and c not in keep]
    out.append(d.select([c for c in keep if c in d.columns] + extra).with_columns(pl.lit(n).alias("strategy")))
pl.concat(out, how="diagonal_relaxed").sort("strategy", "signal_date").write_csv(OUT / "report" / "junk_series.csv")
print("written", len(out), "strategies", sum(x.height for x in out), "rows")
