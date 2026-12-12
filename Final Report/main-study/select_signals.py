"""Screen survivors (7 Dec 2026): each candidate signal's long-short backtest (zero beta, 1% TE, daily, 2000-2019).
A signal survives if its 2000-2019 IR of daily active returns is > 0 and it traded on at least 500 days.
Writes results/survivors.json and results/report/screen_results.csv."""
import json
import math

import numpy as np
import polars as pl

from config import ALL_SIGS, OUT, SCREEN_END


def main():
    rows, surv = [], []
    for s in ALL_SIGS:
        p = OUT / "strategies" / f"ls_{s}_daily" / "daily.parquet"
        r = dict(signal=s, ir=None, active=None, te=None, days_traded=0, first_traded=None, turnover=None)
        if p.exists():
            d = pl.read_parquet(p).filter(pl.col("signal_date") <= SCREEN_END).sort("signal_date")
            traded = d.filter(pl.col("predicted_te").fill_null(0) > 1e-6)
            r["days_traded"] = traded.height
            r["first_traded"] = str(traded["signal_date"].min()) if traded.height else None
            a = d["active_return"].drop_nulls().to_numpy()
            if len(a) > 40 and a.std() > 0:
                r.update(ir=float(math.sqrt(252) * a.mean() / a.std(ddof=1)), active=float(252 * a.mean()),
                         te=float(math.sqrt(252) * a.std(ddof=1)),
                         turnover=float(d["turnover"].fill_null(0).sum() / (len(a) / 252)))
        if r["ir"] is not None and r["ir"] > 0 and r["days_traded"] >= 500:
            surv.append(s)
        rows.append(r)
        print(r, flush=True)
    (OUT / "report").mkdir(exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(OUT / "report" / "screen_results.csv")
    (OUT / "survivors.json").write_text(json.dumps(dict(survivors=surv, screen=rows), indent=2))
    print("SURVIVORS", surv, flush=True)
