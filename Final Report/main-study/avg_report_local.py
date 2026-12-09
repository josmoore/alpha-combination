"""Monthly AMRW stepping on the average of the last K monthly marginal scores (K = 3, 6, 12) vs plain monthly AMRW
(K = 1) and EA. 2.5% predicted TE. Reads results/report/junk_series.csv; writes avg/avg_results.csv, avg/avg_weights.csv.
Run from research-20261201:  python3 avg_report_local.py
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "avg"; OUT.mkdir(exist_ok=True)
END = "2025-07-03"
SETS = ("core3", "plus_mom", "allsig", "core3_junk_x050")
PER = {"2000-19": ("2000-01-01", "2019-12-31"), "2020-25": ("2020-01-01", END), "2000-25": ("2000-01-01", END)}


def nm(k, s):
    if k == "EA":
        return f"eq_{s}_monthly"
    return f"amrw_{s}_monthly_eta300" if k == 1 else f"amrwavg{k}_{s}_monthly"


def nw_t(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return x.mean() / math.sqrt(v / n)


want = {nm(k, s) for k in ("EA", 1, 3, 6, 12) for s in SETS}
S = pd.read_csv(HERE / "results/report/junk_series.csv", parse_dates=["signal_date"], low_memory=False)
S = S[S.strategy.isin(want)]
G = {k: v.set_index("signal_date").sort_index().loc[:END] for k, v in S.groupby("strategy")}
print("missing", sorted(want - set(G)))
rows, wrows = [], []
for s in SETS:
    for k in ("EA", 1, 3, 6, 12):
        n = nm(k, s)
        if n not in G:
            continue
        d = G[n]
        for p, (lo, hi) in PER.items():
            a = d.loc[lo:hi].active_return.dropna()
            r = dict(set=s, K=k, period=p, ir=math.sqrt(252) * a.mean() / a.std(ddof=1), active=252 * a.mean(),
                     te=math.sqrt(252) * a.std(ddof=1), turnover=d.loc[lo:hi].turnover.fillna(0).sum() / (len(a) / 252))
            for ref in ("EA", 1):
                if k != ref and nm(ref, s) in G:
                    j = pd.concat([a, G[nm(ref, s)].loc[lo:hi].active_return], axis=1, join="inner").dropna()
                    dd = j.iloc[:, 0] - j.iloc[:, 1]
                    r[f"vs_{ref}"], r[f"vs_{ref}_t"] = 252 * dd.mean(), nw_t(dd)
            rows.append(r)
        if k != "EA":
            rb = d[d.rebalance.astype(str).str.lower().isin(["true", "1", "1.0"])]
            cc = [c for c in rb.columns if c.startswith("c_") and not c.startswith("c_prev_") and rb[c].notna().any()]
            W = rb[cc].abs().div(rb[cc].abs().sum(axis=1), axis=0).dropna()
            ch = W.diff().abs().sum(axis=1).mean() / 2       # mean monthly change in the weight mix (0-1)
            r2 = dict(set=s, K=k, mean_monthly_mix_change=ch)
            for c in cc:
                r2[f"share_{c[2:]}"] = W[c].mean()
                if "junk" in c:
                    r2["junk_share_2015_25"] = W.loc["2015-07-01":, c].mean()
                    r2["junk_share_max"] = W[c].max()
            wrows.append(r2)
R = pd.DataFrame(rows); R.to_csv(OUT / "avg_results.csv", index=False)
W = pd.DataFrame(wrows); W.to_csv(OUT / "avg_weights.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.pivot_table(index=["set", "K"], columns="period", values="ir", sort=False).round(2).to_string())
print(R[R.period == "2000-25"][["set", "K", "active", "te", "turnover", "vs_EA", "vs_EA_t", "vs_1", "vs_1_t"]].round(3).to_string(index=False))
print(R[R.period == "2020-25"][["set", "K", "vs_EA", "vs_EA_t", "vs_1", "vs_1_t"]].round(3).to_string(index=False))
print(W.round(3).to_string(index=False))
