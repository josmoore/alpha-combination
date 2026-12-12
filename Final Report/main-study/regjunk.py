"""Ridge (and OLS) regressions of beta-adjusted excess return on four signal sets (3 Dec 2026, extended 7 Dec 2026):
core3, core3 + junk x=0.5, core3 + standard momentum (plus_mom), core3 + momentum + junk (plus_mom_junk_x050).

Same machinery as stage_regress (pooled panel, per-period moments, windows roll5y / decay3y / expanding, daily and
monthly, labels realized by the decision date only). Each set uses its own complete rows (momentum has slightly
lower coverage; core3 and core3+junk share rows). Ridge penalty chosen per set and frequency on 2000-2004 data so
||beta_z|| = 50% of OLS (same rule as before).
Writes results/junkreg_fits.parquet (read by the ridge-driven AMRW variants), results/report/junkreg_fits.csv,
results/report/junkreg_forecast.csv (per-date out-of-sample Fama-MacBeth slope, Pearson IC, rank IC from 2005)
and results/junkreg_setup.json.
"""
import json
import numpy as np
import polars as pl

from config import (BAB_DIR, CORE, EXTRA_SIGS, JUNK_DIR, LAMBDA_FIT_END, MIN_OBS, OBS_DIR, OUT, PORT_START_REG,
                    RIDGE_SETS, SETS, SIG_DIR, SHRINK_TARGET, STD_MOM, STD_REV, WINDOWS)
from run import CORE_COLS, daily_labels, month_end_flags, monthly_labels
import regress as R

JCOL = "alpha_junk_x050"
MCOL = f"alpha_{STD_MOM}"


def extras():
    """Every non-core alpha keyed by (signal_date, barrid): junk x=0.5, standard momentum and reversal (from the obs
    files), BAB, and the sigbuild signals that exist."""
    out = [pl.concat([pl.read_parquet(p, columns=["signal_date", "barrid", JCOL]) for p in sorted(JUNK_DIR.glob("junk_*.parquet"))]),
           pl.concat([pl.read_parquet(p, columns=["signal_date", "barrid", MCOL, f"alpha_{STD_REV}"])
                      for p in sorted(OBS_DIR.glob("obs_*.parquet"))])]
    if any(BAB_DIR.glob("bab_*.parquet")):
        out.append(pl.concat([pl.read_parquet(p) for p in sorted(BAB_DIR.glob("bab_*.parquet"))]))
    for name in EXTRA_SIGS:
        fs = sorted((SIG_DIR / name).glob(f"{name}_*.parquet"))
        if fs:
            out.append(pl.concat([pl.read_parquet(p) for p in fs]))
    return out


def main(sets=None):
    sets = sets or RIDGE_SETS
    tag = "" if tuple(sets) == tuple(RIDGE_SETS) else "_" + "_".join(sets)
    b, obs = daily_labels()
    blocks, mlab = monthly_labels(b)
    ext = extras()
    def add(df):
        df = df.select("signal_date", "barrid", *CORE_COLS, "y")
        for e in ext:
            df = df.join(e, on=["signal_date", "barrid"], how="left")
        return df
    obs, mlab = add(obs), add(mlab)
    print("rows daily", obs.height, "monthly", mlab.height, flush=True)
    setup, fits, tests = {}, [], []
    for freq in ("daily", "monthly"):
        if freq == "daily":
            per = b.select("signal_date", pl.col("date").alias("available")).sort("signal_date")
            data_all, decisions = obs, b["signal_date"].to_list()
        else:
            per = blocks.select("signal_date", "available").sort("signal_date")
            data_all = mlab
            sds = b["signal_date"].to_list()
            decisions = [d for d, f in zip(sds, month_end_flags(sds)) if f]
        dec = np.array(decisions, dtype="datetime64[D]")
        for sname in sets:
            names = [x for x in SETS[sname] if f"alpha_{x}" in data_all.columns]
            cols = [f"alpha_{x}" for x in names]; k = len(cols)
            data = data_all.drop_nulls(cols + ["y"]).filter(pl.all_horizontal(pl.col(cols + ["y"]).is_finite()))
            groups = {g["signal_date"][0]: g for g in data.partition_by("signal_date")}
            mom_ = {d: R.moments(g.select(cols).to_numpy(), g["y"].to_numpy()) for d, g in groups.items()}
            p = per.filter(pl.col("signal_date").is_in(list(mom_)))
            psd = p["signal_date"].to_list(); pav = np.array(p["available"].to_list(), dtype="datetime64[D]")
            M = np.array([mom_[d] for d in psd])
            elig = np.searchsorted(pav, dec, side="right")
            e04 = int(np.searchsorted(pav, np.datetime64(LAMBDA_FIT_END), side="right"))
            S04 = R.window_sums(M, [e04], "expanding", None)[0]
            lam = R.choose_lambda(S04, k, SHRINK_TARGET)
            setup[f"{freq}_{sname}"] = dict(lambda_=lam, rows=data.height, signals=names,
                                            ols_bz_2000_04=R.fit(S04, k, 0.0)[2].tolist(),
                                            ridge_bz_2000_04=R.fit(S04, k, lam)[2].tolist())
            for wname, size in WINDOWS[freq].items():
                kind = {"roll5y": "roll", "decay3y": "decay", "expanding": "expanding"}[wname]
                S = R.window_sums(M, elig, kind, size)
                for method, lm in (("ols", 0.0), ("ridge", lam)):
                    for t, d in enumerate(decisions):
                        if elig[t] == 0 or S[t][0] < MIN_OBS:
                            continue
                        bb, a, bz = R.fit(S[t], k, lm)
                        fits.append(dict(freq=freq, set=sname, window=wname, method=method, signal_date=d, intercept=a,
                                         **{f"b_{n}": float(v) for n, v in zip(names, bb)},
                                         **{f"bz_{n}": float(v) for n, v in zip(names, bz)}))
                        if d < PORT_START_REG or d not in groups:
                            continue
                        g = groups[d]; y = g["y"].to_numpy()
                        if len(y) < 100:
                            continue
                        yh = a + g.select(cols).to_numpy() @ bb
                        v = yh.var()
                        tests.append(dict(freq=freq, set=sname, window=wname, method=method, signal_date=d, n=len(y),
                                          fm_slope=float(((yh - yh.mean()) * (y - y.mean())).mean() / v) if v > 0 else None,
                                          ic=float(np.corrcoef(yh, y)[0, 1]), ic_rank=R.spearman(yh, y)))
            print(freq, sname, "lambda", round(lam, 4), "rows", data.height, flush=True)
    (OUT / "report").mkdir(exist_ok=True)
    F = pl.DataFrame(fits, infer_schema_length=None)
    F.write_parquet(OUT / f"junkreg_fits{tag}.parquet")
    F.write_csv(OUT / "report" / f"junkreg_fits{tag}.csv")
    pl.DataFrame(tests, infer_schema_length=None).write_csv(OUT / "report" / f"junkreg_forecast{tag}.csv")
    (OUT / f"junkreg_setup{tag}.json").write_text(json.dumps(setup, indent=2))
    print("written", F.height, "fits", len(tests), "tests", flush=True)


if __name__ == "__main__":
    main()
