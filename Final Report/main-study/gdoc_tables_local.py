"""Tables in the 9 Dec 2026 draft report (2.5% predicted TE): performance (Table 1, Appendices B-D) and weight-share
statistics (Appendix F). Reads results/report/junk_series.csv, or final/report_series.csv.gz if that is absent; writes final/gdoc_perf_check.csv and
final/gdoc_weights_check.csv (same layout as final/gdoc_perf.csv and final/gdoc_weights.csv).
Run from this folder:  python3 gdoc_tables_local.py   (needs only numpy and pandas)
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
END = "2025-07-03"
SETS = ("core3", "plus_mom", "allsig")
SIG = {"core3": ["barra_momentum", "barra_reversal", "ivol"],
       "plus_mom": ["barra_momentum", "barra_reversal", "ivol", "momentum"],
       "allsig": ["reversal", "barra_reversal", "bma_rev", "ivol", "bab", "qmj", "momentum", "barra_momentum", "path_area"]}
MN = {"amrw": "AMRW", "mve": "MPM", "anc": "Anchor"}


def nm(m, s, f):
    return {"eq": f"eq_{s}_{f}", "amrw": f"amrw_{s}_{f}_eta300", "mve": f"amrwmve_{s}_{f}", "anc": f"amrwanc_{s}_{f}"}[m]


def nw_t(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


want = {nm(m, s, f) for m in ("eq", *MN) for s in SETS for f in ("daily", "monthly")}
cols = ["signal_date", "strategy", "rebalance", "active_return", "turnover"] + [f"c_{x}" for x in SIG["allsig"]]
SRC = HERE / "results/report/junk_series.csv"          # full export from Fulton (`./fulton.sh junkx`)
if not SRC.exists():
    SRC = HERE / "final/report_series.csv.gz"           # committed copy: the 24 strategies in the report
S = pd.read_csv(SRC, usecols=lambda c: c in cols, parse_dates=["signal_date"],
                low_memory=False)
S = S[S.strategy.isin(want)]
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}


def ir(a):
    return math.sqrt(252) * a.mean() / a.std(ddof=1)


rows = {}
for f in ("daily", "monthly"):
    for s in SETS:
        for m in ("eq", *MN):
            n = nm(m, s, f)
            if n not in G:
                continue
            a = G[n].active_return.dropna()
            r = dict(ir19=ir(a[:"2019-12-31"]), ir20=ir(a["2020-01-01":]), ir=ir(a), act=252 * a.mean(),
                     te=math.sqrt(252) * a.std(ddof=1), te19=math.sqrt(252) * a[:"2019-12-31"].std(ddof=1),
                     te20=math.sqrt(252) * a["2020-01-01":].std(ddof=1),
                     to=G[n].turnover.fillna(0).sum() / (len(a) / 252))
            if m != "eq":
                j = pd.concat([a, G[nm("eq", s, f)].active_return], axis=1, join="inner").dropna()
                d = j.iloc[:, 0] - j.iloc[:, 1]
                r.update(veq=252 * d.mean(), veqt=nw_t(d), veq20=252 * d["2020-01-01":].mean(), veq20t=nw_t(d["2020-01-01":]))
            rows[f"{f}|{s}|{m}"] = r
pd.DataFrame(rows).T.to_csv(HERE / "final/gdoc_perf_check.csv")

w = []
for s in SETS:
    for f in ("daily", "monthly"):
        for m, ml in MN.items():
            n = nm(m, s, f)
            if n not in G:
                continue
            d = G[n]
            if f == "monthly":
                d = d[d.rebalance.astype(str).str.lower().isin(["true", "1", "1.0"])]
            C = d[[f"c_{x}" for x in SIG[s]]].abs()
            W = C.div(C.sum(axis=1), axis=0).dropna()
            for x in SIG[s]:
                v = W[f"c_{x}"]
                w.append(dict(set=s, freq=f, method=ml, signal=x, n=len(v), mean=v.mean(), median=v.median(),
                              p5=v.quantile(0.05), p95=v.quantile(0.95), min=v.min(), max=v.max(), zero=(v < 0.01).mean()))
pd.DataFrame(w).to_csv(HERE / "final/gdoc_weights_check.csv", index=False)
print("wrote final/gdoc_perf_check.csv, final/gdoc_weights_check.csv")
