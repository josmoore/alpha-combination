"""Build extra signals for the all-signals study (7 Dec 2026), from the BYU Silver Fund research repos / Slack decks.

Each signal is written to results/sig/<name>/<name>_<year>.parquet with columns signal_date, barrid, alpha_<name>,
using the production alpha recipe: cross-sectional z-score per date x 0.05 x (Barra specific risk / 100).
Timing: a value dated t uses data through the close of t (the backtest trades at t+1 and earns t+1 -> t+2).

  bma_rev    BMA reversal (sf-research-bayesian-reversal, experiment 1a): 5/10/20-day price reversal z-scores
             (price > $5), each horizon's equal-weighted daily factor return compounded monthly; every month a
             Bayesian model average (BIC weights over the 7 non-empty regressor subsets, 12-month window) forecasts
             each horizon's next-month factor return; signal = sum_h z_h * forecast_h, forecasts made at the end of
             month m applied to month m+1.
  path_area  Path-area momentum, "smooth winners" (Gavin Harris, Slack deck 30 Nov 2026): at each month-end, the
             6-month (126-session) log specific-return path; path area = sum over the six 21-session blocks of
             |path - block chord|, divided by |6-month specific return|. Signal = 1 if in the smoothest 20% (lowest
             area) and the top 20% of those by 6-month specific return, else 0. Held until the next month-end.
  delev      De-leveraging (sf-research-deleveraging, experiment 3a): Merton distance to default from market equity
             (summed over a gvkey), 60-day equity vol and quarterly debt (dlcq + 0.5 dlttq, point-in-time via rdq);
             signal = 120-session change in DD, 1/99% winsorized, z-scored, Barra-neutralized (excluding
             financials/REITs). Uses the development fundamentals table; if it is missing the signal is skipped.
  qmj        Quality (sf-research-bayesian-quality qmj): (Barra EARNQLTY + PROFIT) / 2, lagged 2 sessions.
  illiq      Amihud illiquidity (sf-research-liquidity, experiment 2a): log1p(1e7 * 22-day mean of
             |return| / dollar volume), lagged 2 sessions; long illiquid stocks.
"""
import json
import math
import sys
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl
import sf_quant.data as sfd

from config import END, SIG_DIR

START = date(2000, 1, 1)
IC = 0.05


def env():
    sfd.env(root=str(Path.home()), database="production")


def write(name, df, col):
    """df: signal_date/date, barrid, raw signal `col`, specific_risk (percent). z-score per date -> alpha."""
    out = SIG_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    if "date" in df.columns:
        df = df.rename({"date": "signal_date"})
    df = (df.filter(pl.col(col).is_finite() & pl.col("specific_risk").is_finite() & (pl.col("specific_risk") > 0)
                    & (pl.col("signal_date") >= START) & (pl.col("signal_date") <= END))
          .with_columns(((pl.col(col) - pl.col(col).mean().over("signal_date"))
                         / pl.col(col).std().over("signal_date")).alias("z"))
          .filter(pl.col("z").is_finite())
          .select("signal_date", "barrid", (IC * pl.col("specific_risk") / 100.0 * pl.col("z")).alias(f"alpha_{name}")))
    years = sorted(set(d.year for d in df["signal_date"].unique().to_list()))
    for y in years:
        df.filter(pl.col("signal_date").dt.year() == y).sort("signal_date", "barrid").write_parquet(out / f"{name}_{y}.parquet")
    meta = dict(name=name, rows=df.height, first=str(df["signal_date"].min()), last=str(df["signal_date"].max()),
                mean_names_per_day=float(df.group_by("signal_date").len()["len"].mean()),
                sd_alpha_over_sr=None)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("written", meta, flush=True)


def assets(cols, start):
    a = sfd.load_assets(start=start, end=END, columns=["date", "barrid", *cols], in_universe=True)
    return a.sort("barrid", "date")


# ----------------------------------------------------------------------------------------------------- BMA reversal
def bma_rev():
    facs = ["rev_5d", "rev_10d", "rev_20d"]
    a = assets(["price", "return", "specific_risk"], date(1998, 6, 1))
    d = a.with_columns(
        *[(pl.col("price") / pl.col("price").shift(k).over("barrid") - 1).alias(f) for k, f in zip((5, 10, 20), facs)],
        pl.col("price").shift(1).over("barrid").alias("prev_price"))
    d = d.filter(pl.col("prev_price") > 5).drop_nulls(facs)
    d = d.with_columns(*[((pl.col(f) - pl.col(f).mean().over("date")) / pl.col(f).std().over("date") * -1).alias(f)
                         for f in facs])
    d = d.sort("barrid", "date").with_columns(*[pl.col(f).shift(1).over("barrid").alias(f"{f}_lag") for f in facs])
    fr = (d.drop_nulls([f"{f}_lag" for f in facs])
          .group_by("date").agg(*[(pl.col(f"{f}_lag") * pl.col("return") / 100).mean().alias(f) for f in facs])
          .sort("date"))
    m = (fr.with_columns(pl.col("date").dt.month_start().alias("month"))
         .group_by("month").agg(*[(((pl.col(f) + 1).product() - 1) * 100).alias(f) for f in facs]).sort("month"))
    X = m.select(facs).to_numpy(); months = m["month"].to_list()
    combos = [c for k in range(1, 4) for c in combinations(range(3), k)]
    rows = []
    for i in range(12, len(months)):
        tr = X[i - 12:i]; y_all = X[i - 11:i + 1]          # target = following month's factor return
        n = len(tr); fc = {}
        for t in range(3):
            y = y_all[:, t]; bics, preds = [], []
            for c in combos:
                Z = np.column_stack([np.ones(n), tr[:, list(c)]])
                beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
                ssr = max(float(((y - Z @ beta) ** 2).sum()), 1e-10)
                bics.append(math.log(n) * Z.shape[1] + n * math.log(ssr / n))
                preds.append(beta[0] + X[i, list(c)] @ beta[1:])
            b = np.array(bics); p = np.exp(-0.5 * (b - b.min())); p /= p.sum()
            fc[facs[t] + "_w"] = float(p @ np.array(preds))
        # forecast made with month i's realized factor returns -> applied in month i+1
        nxt = (months[i].replace(day=28) + timedelta(days=4)).replace(day=1)
        rows.append(dict(month=nxt, **fc))
    W = pl.DataFrame(rows)
    sig = (d.with_columns(pl.col("date").dt.month_start().alias("month")).join(W, on="month", how="inner")
           .with_columns(pl.sum_horizontal(*[pl.col(f) * pl.col(f + "_w") for f in facs]).alias("bma_rev")))
    write("bma_rev", sig.select("date", "barrid", "bma_rev", "specific_risk"), "bma_rev")


# --------------------------------------------------------------------------------------------- path-area momentum
def path_area():
    a = assets(["specific_return", "specific_risk"], date(1999, 1, 1))
    wide = a.select("date", "barrid", (pl.col("specific_return") / 100).log1p().alias("lr")).pivot(
        on="barrid", index="date", values="lr").sort("date")
    dates = wide["date"].to_list(); ids = [c for c in wide.columns if c != "date"]
    R = wide.select(ids).to_numpy()
    valid = np.isfinite(R)
    P = np.cumsum(np.nan_to_num(R), axis=0)
    V = np.cumsum(valid, axis=0)
    me = [i for i in range(len(dates) - 1) if dates[i + 1].month != dates[i].month] + [len(dates) - 1]
    j = np.arange(22)[:, None] / 21.0
    rows = []
    for e in me:
        if e < 126:
            continue
        q = P[e - 126:e + 1] - P[e - 126]                       # 127 points, q[0] = 0
        nvalid = V[e] - V[e - 126]
        area = np.zeros(len(ids))
        for b in range(6):
            seg = q[21 * b:21 * b + 22]
            chord = seg[0] + j * (seg[-1] - seg[0])
            area += np.abs(seg - chord).sum(axis=0)
        pret = q[-1]
        ok = (nvalid >= 100) & (np.abs(pret) > 1e-8)
        if ok.sum() < 100:
            continue
        na = np.where(ok, area / np.abs(pret), np.nan)
        thr = np.nanquantile(na, 0.2)
        smooth = ok & (na <= thr)
        top = np.nanquantile(np.where(smooth, pret, np.nan), 0.8)
        s = np.where(ok, (smooth & (pret >= top)).astype(float), np.nan)
        rows.append(pl.DataFrame(dict(me_date=[dates[e]] * len(ids), barrid=ids, path_area=s)).drop_nulls())
    S = pl.concat(rows).sort("me_date")
    daily = a.select("date", "barrid", "specific_risk").sort("date")
    sig = daily.join_asof(S.sort("me_date"), left_on="date", right_on="me_date", by="barrid", strategy="backward",
                          tolerance="40d")
    write("path_area", sig.select("date", "barrid", "path_area", "specific_risk"), "path_area")


# --------------------------------------------------------------------------------------------------- de-leveraging
FIN_REIT = ["USSLOWL_BANKS", "USSLOWL_DIVFIN", "USSLOWL_INSURNCE", "USSLOWL_LIFEINS", "USSLOWL_REALEST"]


def _ncdf(x):
    from scipy.special import ndtr
    return ndtr(x)


def merton(E, sE, D, r, T=1.0, iters=60):
    """Vectorized KMV-style solve: given s, Newton on V for the call equation; then s = sE * E / (V N(d1))."""
    Dd = D * np.exp(-r * T)
    V = E + Dd
    s = np.maximum(sE * E / V, 1e-4)
    for _ in range(iters):
        for _ in range(3):
            d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
            d2 = d1 - s * math.sqrt(T)
            f = V * _ncdf(d1) - Dd * _ncdf(d2) - E
            V = np.maximum(V - f / np.maximum(_ncdf(d1), 1e-6), E * 0.5)
        d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
        s_new = np.clip(sE * E / (V * np.maximum(_ncdf(d1), 1e-6)), 1e-4, 5.0)
        if np.nanmax(np.abs(s_new - s)) < 1e-8:
            s = s_new
            break
        s = s_new
    d1 = (np.log(V / D) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
    resid = np.abs(V * _ncdf(d1) - Dd * _ncdf(d1 - s) - E) / E
    return V, s, resid < 1e-5


def delev():
    root = Path.home()
    scope_file = root / "groups" / "grp_quant" / "database" / "development" / "fundamentals_scope.json"
    if not scope_file.exists():
        (SIG_DIR / "delev").mkdir(parents=True, exist_ok=True)
        (SIG_DIR / "delev" / "meta.json").write_text(json.dumps(dict(name="delev", skipped=f"missing {scope_file}")))
        print("delev skipped: no fundamentals scope", flush=True)
        return
    active = Path(json.loads(scope_file.read_text())["active_scope"])
    rel = active.relative_to("/grphome") if str(active).startswith("/grphome") else active
    files = sorted((root / "groups" / rel / "fundamentals_quarterly").rglob("*.parquet"))
    if not files:
        files = sorted((active / "fundamentals_quarterly").rglob("*.parquet"))
    q = (pl.scan_parquet([str(p) for p in files])
         .filter((pl.col("currency") == "USD") & pl.col("atq").is_not_null())
         .with_columns(
             pl.when(pl.col("rdq").is_not_null() & (pl.col("rdq") >= pl.col("datadate"))).then(pl.col("rdq").dt.offset_by("5d"))
             .when(pl.col("fqtr") == 4).then(pl.col("datadate").dt.offset_by("90d"))
             .otherwise(pl.col("datadate").dt.offset_by("60d")).alias("eff_date"),
             (pl.col("dlcq").fill_null(0.0).clip(lower_bound=0.0) + 0.5 * pl.col("dlttq").fill_null(0.0).clip(lower_bound=0.0)).alias("D"))
         .collect().sort(["barrid", "eff_date", "datadate", "fyearq", "fqtr"])
         .unique(subset=["barrid", "eff_date"], keep="last").select("barrid", "gvkey", "eff_date", "D"))
    print("fundamentals rows", q.height, "eff_date range", q["eff_date"].min(), q["eff_date"].max(), flush=True)
    ff = sfd.load_fama_french(date(1999, 1, 1), END).select("date", "rf")
    if ff["rf"].mean() > 0.01:
        ff = ff.with_columns(pl.col("rf") / 100)
    ff = ff.select("date", (252.0 * (1.0 + pl.col("rf")).log()).alias("r")).sort("date")
    a = assets(["price", "market_cap", "return", "specific_risk"], date(1999, 2, 1))
    base = (a.with_columns((pl.col("market_cap") / 1e6).alias("E_m"), pl.col("price").shift(1).over("barrid").alias("prev_price"),
                           ((pl.col("return") / 100).rolling_std(window_size=60, min_samples=60).over("barrid") * math.sqrt(252)).alias("sigma_E"))
            .join(ff, on="date", how="left").sort("date").with_columns(pl.col("r").forward_fill()).sort(["barrid", "date"])
            .join_asof(q.sort(["barrid", "eff_date"]), left_on="date", right_on="eff_date", by="barrid", strategy="backward", tolerance="180d")
            .with_columns(pl.when(pl.col("gvkey").is_not_null()).then(pl.col("E_m").sum().over(["date", "gvkey"]))
                          .otherwise(pl.col("E_m")).alias("firm_E_m"))
            .filter((pl.col("prev_price") > 5) & pl.col("D").is_not_null() & pl.col("sigma_E").is_not_null()
                    & (pl.col("sigma_E") >= 0.02) & pl.col("r").is_not_null() & (pl.col("firm_E_m") > 0)))
    E = base["firm_E_m"].to_numpy(); sE = base["sigma_E"].to_numpy(); D = base["D"].to_numpy(); r = base["r"].to_numpy()
    tiny = D <= 1e-6
    Vs, ss, conv = merton(E, sE, np.where(tiny, 1.0, D), r)
    Vs = np.where(tiny, E, Vs); ss = np.where(tiny, sE, ss); conv = conv | tiny
    DD = np.where(~tiny, (np.log(Vs / np.where(tiny, 1.0, D)) + (r - 0.5 * ss ** 2)) / ss, np.nan)
    base = base.with_columns(pl.Series("DD", DD), pl.Series("conv", conv)).filter(pl.col("conv")).sort(["barrid", "date"])
    gap = (pl.col("date") - pl.col("date").shift(120).over("barrid")).dt.total_days()
    panel = base.with_columns(pl.when(gap <= 210).then(pl.col("DD") - pl.col("DD").shift(120).over("barrid")).otherwise(None).alias("raw"))
    panel = panel.filter(pl.col("raw").is_finite() & (pl.col("date") >= START)).select("date", "barrid", "raw", "specific_risk")
    print("delev panel rows", panel.height, "first date", panel["date"].min(), flush=True)
    exp_cols = [c for c in sfd.load_exposures_by_date(date(2015, 6, 1)).columns if c.startswith("USSLOWL_")]
    neut = [c for c in exp_cols if c not in FIN_REIT]
    out = []
    for y in range(START.year, END.year + 1):
        p = panel.filter(pl.col("date").dt.year() == y)
        if p.height == 0:
            continue
        ex = sfd.load_exposures(start=date(y, 1, 1), end=min(date(y, 12, 31), END), in_universe=True,
                                columns=["date", "barrid", *exp_cols])
        p = (p.join(ex, on=["date", "barrid"], how="inner")
             .with_columns(pl.sum_horizontal(*[pl.col(c).fill_null(0.0) for c in FIN_REIT]).alias("fin"))
             .filter(pl.col("fin") < 0.5))
        lo = pl.col("raw").quantile(0.01).over("date"); hi = pl.col("raw").quantile(0.99).over("date")
        p = p.with_columns(pl.col("raw").clip(lo, hi).alias("c"))
        p = p.with_columns(((pl.col("c") - pl.col("c").mean().over("date")) / pl.col("c").std().over("date")).alias("zz"))
        for g in p.partition_by("date"):
            X = np.column_stack([np.ones(g.height), g.select(neut).fill_null(0.0).to_numpy()])
            yv = g["zz"].to_numpy().astype(float); ok = np.isfinite(yv)
            if ok.sum() <= X.shape[1] + 10:
                continue
            beta, *_ = np.linalg.lstsq(X[ok], yv[ok], rcond=None)
            res = yv[ok] - X[ok] @ beta
            out.append(pl.DataFrame(dict(date=g["date"].filter(pl.Series(ok)), barrid=g["barrid"].filter(pl.Series(ok)),
                                         delev=(res - res.mean()) / res.std(ddof=1),
                                         specific_risk=g["specific_risk"].filter(pl.Series(ok)))))
        print("delev year", y, flush=True)
    write("delev", pl.concat(out), "delev")


# ------------------------------------------------------------------------------------------------------- quality
def qmj():
    out = []
    for y in range(START.year, END.year + 1):
        ex = sfd.load_exposures(start=date(y - 1, 12, 1), end=min(date(y, 12, 31), END), in_universe=True,
                                columns=["date", "barrid", "USSLOWL_EARNQLTY", "USSLOWL_PROFIT"]).sort("barrid", "date")
        ex = ex.with_columns(((pl.col("USSLOWL_EARNQLTY") + pl.col("USSLOWL_PROFIT")) / 2).shift(2).over("barrid").alias("qmj"))
        out.append(ex.filter(pl.col("date").dt.year() == y).select("date", "barrid", "qmj"))
    q = pl.concat(out)
    sr = assets(["specific_risk"], START).select("date", "barrid", "specific_risk")
    write("qmj", q.join(sr, on=["date", "barrid"], how="inner"), "qmj")


# ----------------------------------------------------------------------------------------------------- liquidity
def illiq():
    a = assets(["price", "daily_volume", "return", "specific_risk"], date(1999, 10, 1))
    a = a.with_columns(((pl.col("return") / 100).abs() / (pl.col("daily_volume") * pl.col("price"))).alias("amihud"))
    a = a.with_columns(pl.when(pl.col("amihud").is_finite()).then(pl.col("amihud")).otherwise(None).alias("amihud"))
    a = a.with_columns((pl.col("amihud").rolling_mean(window_size=22, min_samples=22) * 1e7).log1p().shift(2)
                       .over("barrid").alias("illiq"))
    write("illiq", a.select("date", "barrid", "illiq", "specific_risk"), "illiq")


BUILDERS = {"bma_rev": bma_rev, "path_area": path_area, "delev": delev, "qmj": qmj, "illiq": illiq}

if __name__ == "__main__":
    env()
    BUILDERS[sys.argv[1]]()
