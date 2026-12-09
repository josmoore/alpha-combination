"""Train/test statistics for core-3 Equal-Alpha and AMRW backtests (Fulton login node; light)."""
from datetime import date
import polars as pl
from config import OUT, ETAS, FREQS, END
from report import perf, load
rows = []
for f in FREQS:
    for name in [f"eq_core3_{f}"] + [f"amrw_core3_{f}_eta{e:g}" for e in ETAS]:
        d = load(name)
        if d is None:
            continue
        for split in (2010, 2015, 2020):
            for part, lo, hi in (("train", date(2000, 1, 1), date(split - 1, 12, 31)), ("test", date(split, 1, 1), END)):
                p = perf(d, lo, hi)
                rows.append(dict(strategy=name, freq=f, split=split, part=part, **p))
pl.DataFrame(rows).write_csv(OUT / "report" / "train_test_stats_core3.csv")
print("written", len(rows))
