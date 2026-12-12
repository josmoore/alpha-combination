"""Junk (pure-noise) signals, 2 Dec 2026.

For each x in JUNK_X, every stock carries a stored value:
  * first day the stock appears: u ~ U(0,1), standardized with U(0,1)'s own moments, (u - 1/2) / sqrt(1/12),
    so newcomers land in the same distribution as everyone else (no systematic tilt toward new listings);
  * every later day: value += U(0, x), then the stored values of that day's stocks are re-z-scored
    cross-sectionally (the stored value is replaced by its z-score, so the signal moves at a constant rate);
  * alpha = JUNK_IC x (specific_risk / 100) x z  (production recipe; the panel stores specific risk in percent, the
    real sf-quant alphas use it as a decimal: their sd(alpha / specific_risk) is ~0.0005 = 0.05 / 100).
All three x use one generator seed and identical draws, so they differ only in x. A stock that leaves the panel
keeps its stored value and resumes from it if it returns.

Writes results/junk/junk_{year}.parquet (signal_date, barrid, alpha_junk_x...) and results/junk/diagnostics.csv:
daily rank IC of each junk z-score with the next holding-period return, day-to-day rank autocorrelation, the
junk-vs-core rank correlation, and the cross-sectional sd of alpha / specific_risk for the core alphas and junk
(the junk value is 0.0005 by construction; the core values show whether the scale matches production).
"""
import math

import numpy as np
import polars as pl

from config import ALPHA_DIR, CORE, DATA_START, END, JUNK, JUNK_DIR, JUNK_IC, JUNK_SEED, JUNK_X, PREP
from data import panel_years

U_MEAN, U_SD = 0.5, math.sqrt(1 / 12)


def ranks(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="mergesort")] = np.arange(len(a))
    return r


def rcorr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 30:
        return float("nan")
    return float(np.corrcoef(ranks(a[m]), ranks(b[m]))[0, 1])


def stage_junk():
    JUNK_DIR.mkdir(parents=True, exist_ok=True)
    rng = {x: np.random.default_rng(JUNK_SEED) for x in JUNK_X}
    state = {x: {} for x in JUNK_X}
    prev_z = {x: {} for x in JUNK_X}
    diag = []
    for year in panel_years():
        if year < DATA_START.year or year > END.year:
            continue
        p = pl.read_parquet(PREP / f"panel_{year}.parquet",
                            columns=["signal_date", "barrid", "specific_risk", "holding_return"])
        a = pl.read_parquet(ALPHA_DIR / f"alphas_{year}.parquet").rename({"date": "signal_date"})
        p = p.join(a.select("signal_date", "barrid", *[f"alpha_{s}" for s in CORE]), on=["signal_date", "barrid"],
                   how="left", validate="1:1").filter(
            pl.col("specific_risk").is_finite() & (pl.col("specific_risk") > 0)).sort("signal_date", "barrid")
        out = []
        for g in p.partition_by("signal_date", maintain_order=True):
            sd = g["signal_date"][0]
            if sd < DATA_START or sd > END or g.height < 30:
                continue
            ids = g["barrid"].to_list()
            n = len(ids)
            sr = g["specific_risk"].to_numpy()
            ret = g["holding_return"].to_numpy().astype(float)
            row = dict(signal_date=sd, n=n)
            cols = {}
            for x, name in zip(JUNK_X, JUNK):
                u = rng[x].random(n)            # same draws for every x (same seed, same n each day)
                e = rng[x].random(n)
                st = state[x]
                v = np.array([st[i] + x * e[k] if i in st else (u[k] - U_MEAN) / U_SD for k, i in enumerate(ids)])
                z = (v - v.mean()) / v.std()
                for i, zi in zip(ids, z):
                    st[i] = zi
                cols[f"alpha_{name}"] = JUNK_IC * (sr / 100.0) * z
                old = prev_z[x]
                both = [k for k, i in enumerate(ids) if i in old]
                row[f"autocorr_{name}"] = rcorr(z[both], np.array([old[ids[k]] for k in both])) if both else None
                prev_z[x] = dict(zip(ids, z))
                row[f"ic_{name}"] = rcorr(z, ret)
                for s in CORE:
                    row[f"corr_{name}_{s}"] = rcorr(z, g[f"alpha_{s}"].to_numpy().astype(float))
            for s in CORE:
                q = g[f"alpha_{s}"].to_numpy().astype(float) / sr
                row[f"scale_{s}"] = float(np.nanstd(q))
                row[f"ic_{s}"] = rcorr(g[f"alpha_{s}"].to_numpy().astype(float), ret)
            row["scale_junk"] = float(np.std(cols[f"alpha_{JUNK[0]}"] / sr))
            diag.append(row)
            out.append(pl.DataFrame(dict(signal_date=[sd] * n, barrid=ids, **cols)))
        pl.concat(out).write_parquet(JUNK_DIR / f"junk_{year}.parquet")
        print("junk", year, len(out), "days", flush=True)
    d = pl.DataFrame(diag, infer_schema_length=None)
    d.write_csv(JUNK_DIR / "diagnostics.csv")
    summ = {}
    for c in d.columns:
        if c.startswith(("ic_", "autocorr_", "corr_", "scale_")):
            v = d[c].drop_nulls().drop_nans().to_numpy()
            summ[c] = (round(float(v.mean()), 4), round(float(v.mean() / v.std(ddof=1) * math.sqrt(len(v))), 2))
    for k, v in summ.items():
        print(f"{k:40s} mean {v[0]:>8}  t {v[1]:>7}", flush=True)
