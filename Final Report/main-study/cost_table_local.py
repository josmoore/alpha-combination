"""Turnover, break-even cost and net IR for the 24 report strategies (2.5% predicted TE, 2000 to July 2025).
Reads results/report/junk_series.csv, or final/report_series.csv.gz if that is absent; writes final/costs.csv.
Cost model: net daily active return = gross active return - one-way turnover x linear cost per unit traded.
Run from this folder:  python3 cost_table_local.py   (needs only numpy and pandas)
"""
import math
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "results/report/junk_series.csv"
if not SRC.exists():
    SRC = HERE / "final/report_series.csv.gz"
S = pd.read_csv(SRC, usecols=["signal_date", "strategy", "active_return", "turnover"], parse_dates=["signal_date"])
S = S[S.signal_date <= "2025-07-03"]
NAME = {"eq": "EA", "amrw": "AMRW", "amrwmve": "MPM", "amrwanc": "Anchor"}


def ir(x):
    return math.sqrt(252) * x.mean() / x.std(ddof=1)


rows = []
for name, d in S.groupby("strategy"):
    d = d.set_index("signal_date").sort_index()
    a, t = d.active_return, d.turnover.fillna(0)
    ok = a.notna()
    a, t = a[ok], t[ok]
    parts = name.replace("_eta300", "").split("_")
    method, freq, sset = parts[0], parts[-1], "_".join(parts[1:-1])
    r = dict(set=sset, freq=freq, method=NAME.get(method, method), turnover_pct_per_day=100 * t.mean(),
             breakeven_bps=1e4 * a.mean() / t.mean())
    for c in (5, 10):
        net = a - t * c / 1e4
        r[f"net_ir_{c}bps"] = ir(net)
        r[f"net_ir_{c}bps_2020_25"] = ir(net["2020-01-01":])
    rows.append(r)
out = pd.DataFrame(rows).sort_values(["freq", "set", "method"])
out.to_csv(HERE / "final/costs.csv", index=False, float_format="%.4f")
print(out.round(2).to_string(index=False))
