"""1 Dec 2026 research round. Stages (Slurm via run.sbatch):
  alphas          load sf-quant predicted alphas 2000-2025 for all five signals
  obs YEAR        per-signal-date stock observations: alphas, lagged beta, daily return, excess return
  regress         monthly labels, period moments, ridge penalties, all fits, prediction diagnostics
  junk            build the three random-walk junk signals (results/junk)
  port N          backtest strategy N of config.STRATEGIES (regression / equal-alpha / AMRW V1)
  pilot N         same as port N but only the first 70 sessions (for checks)
  checks          formula, timing and constraint checks on the stored outputs
  report          tables and charts

Timing for a daily decision on signal date sd (consecutive NYSE sessions):
  alphas, beta, risk observed at close sd -> trade at close ex = sd+1 -> earn return to close rd = ex+1.
  A daily label (excess return over ex..rd) is usable from the decision whose signal date is >= rd.
Monthly: decisions on the last signal date of each month; the label is the compounded excess return
over the holding block (all sessions until the next month-end decision); usable once the block's last
return is realized. Holdings drift between monthly rebalances.
"""
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

import adaptive as A
import regress as R
from config import (ALPHA_COLS, ALPHA_DIR, CORE, DATA_START, END, ETAS, HERE, LAMBDA_FIT_END, MIN_OBS,
                    OBS_DIR, OUT, PORT_START_REG, PREP, SETS, SHRINK_TARGET, SIGNALS, SPLITS, STRATEGIES,
                    TE, WINDOWS, WORKERS)
from data import Days, Risk, calendar, panel_years, read_panel, valid_session
from optimizer import Problem

CORE_COLS = [f"alpha_{s}" for s in CORE]


# =================================================================== alphas
def stage_alphas():
    import sf_quant.data as sfd
    sfd.env(root=str(Path.home()), database="production")
    ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    cover = []
    for y in [y for y in panel_years() if DATA_START.year <= y <= END.year]:
        a = sfd.load_alphas(date(y, 1, 1), date(y, 12, 31), names=list(SIGNALS))
        value = [c for c in a.columns if c not in ("date", "barrid", "signal_name") and a.schema[c].is_numeric()]
        assert len(value) == 1, a.columns
        assert not a.select("date", "barrid", "signal_name").is_duplicated().any(), y
        a = a.pivot(on="signal_name", index=["date", "barrid"], values=value[0])
        for s in SIGNALS:
            if s not in a.columns:
                a = a.with_columns(pl.lit(None, dtype=pl.Float64).alias(s))
        a = a.select("date", "barrid", *[pl.col(s).cast(pl.Float64).alias(f"alpha_{s}") for s in SIGNALS])
        a.write_parquet(ALPHA_DIR / f"alphas_{y}.parquet")
        cover.append(dict(year=y, rows=a.height, **{f"alpha_{s}": float(a[f"alpha_{s}"].is_not_null().mean()) for s in SIGNALS}))
        print("alphas", y, a.height, flush=True)
    pl.DataFrame(cover).write_csv(OUT / "alpha_coverage.csv")


# =================================================================== observations
def stage_obs(year):
    """One file per signal year: candidate-stock rows + all-stock returns + benchmark return."""
    OBS_DIR.mkdir(parents=True, exist_ok=True)
    days, cal = Days(), calendar()
    rows, rets, bench, skips = [], [], [], []
    for lag in read_panel(year).partition_by("signal_date", maintain_order=True):
        sd, ex, rd = (lag[c][0] for c in ("signal_date", "execution_date", "label_available_date"))
        if ex is None or rd is None or sd < DATA_START or rd > END:
            continue
        if not valid_session(sd, ex, rd, cal):
            skips.append(dict(signal_date=sd, reason="nonconsecutive sessions")); continue
        try:
            d = days.build(lag)
        except (KeyError, ValueError) as exc:
            skips.append(dict(signal_date=sd, reason=str(exc))); continue
        rb = float(d["b"] @ d["r"])
        c = d["candidates"]
        r_c = d["r"][d["ii"]]
        rows.append(c.select("barrid", *ALPHA_COLS, pl.col("predicted_beta").alias("beta")).with_columns(
            pl.lit(sd).alias("signal_date"), pl.Series("r", r_c),
            pl.Series("y", r_c - c["predicted_beta"].to_numpy() * rb)))
        # all-stock returns for drifting holdings (universe returns already include CRSP repairs)
        full = days.assets_year(rd.year)[rd].select("barrid", pl.col("return").alias("r_all"))
        uni = pl.DataFrame(dict(barrid=d["ids"], r_uni=d["r"]))
        full = full.join(uni, on="barrid", how="full", coalesce=True).with_columns(
            pl.coalesce("r_uni", "r_all").fill_nan(None).fill_null(0.0).alias("r")).select("barrid", "r")
        rets.append(full.with_columns(pl.lit(sd).alias("signal_date")))
        bench.append(dict(signal_date=sd, execution_date=ex, date=rd, benchmark_return=rb,
                          n_universe=len(d["ids"]), n_candidates=len(d["ii"]), unresolved=d["unresolved"]))
    pl.concat(rows).write_parquet(OBS_DIR / f"obs_{year}.parquet")
    pl.concat(rets).write_parquet(OBS_DIR / f"ret_{year}.parquet")
    pl.DataFrame(bench).write_parquet(OBS_DIR / f"bench_{year}.parquet")
    if skips:
        pl.DataFrame(skips).write_csv(OBS_DIR / f"skips_{year}.csv")
    print("obs", year, len(bench), "days", flush=True)


def load_bench():
    return pl.concat([pl.read_parquet(p) for p in sorted(OBS_DIR.glob("bench_*.parquet"))]).sort("signal_date")


def month_end_flags(sds):
    """Decision dates for monthly rebalancing: last available signal date of each calendar month.
    The final month of data counts only if it is complete (next NYSE session is in a new month)."""
    cal = sorted(calendar()); pos = {d: i for i, d in enumerate(cal)}
    out = []
    for i, d in enumerate(sds):
        if i + 1 < len(sds):
            out.append((sds[i + 1].year, sds[i + 1].month) != (d.year, d.month))
        else:
            nxt = cal[pos[d] + 1]
            out.append((nxt.year, nxt.month) != (d.year, d.month))
    return out


# =================================================================== regressions
def daily_labels():
    """Daily periods: signal date, label-available date, complete core rows (x, y)."""
    b = load_bench()
    obs = pl.concat([pl.read_parquet(p, columns=["signal_date", "barrid", *CORE_COLS, "y"])
                     for p in sorted(OBS_DIR.glob("obs_*.parquet"))])
    obs = obs.drop_nulls([*CORE_COLS, "y"]).filter(pl.all_horizontal(pl.col([*CORE_COLS, "y"]).is_finite()))
    return b, obs


def monthly_labels(b):
    """Month-end decisions: stocks with complete core alphas at the month-end signal date; label =
    compounded return over the holding block minus beta * compounded benchmark return."""
    sds = b["signal_date"].to_list()
    flags = month_end_flags(sds)
    me_idx = [i for i, f in enumerate(flags) if f]
    block = np.full(len(sds), -1)
    for m, i in enumerate(me_idx):
        j = me_idx[m + 1] if m + 1 < len(me_idx) else None
        if j is None:
            break                                  # last month-end has no complete holding block
        block[i:j] = m
    bb = b.with_columns(pl.Series("block", block))
    blocks = bb.filter(pl.col("block") >= 0).group_by("block").agg(
        pl.col("signal_date").min().alias("start"), pl.col("date").max().alias("available"),
        ((pl.col("benchmark_return") + 1).log().sum().exp() - 1).alias("R_b"), pl.len().alias("sessions"))
    me = pl.DataFrame(dict(block=list(range(len(me_idx))), signal_date=[sds[i] for i in me_idx]))
    blocks = blocks.join(me, on="block").sort("block")
    obs_me = pl.concat([pl.read_parquet(p, columns=["signal_date", "barrid", *CORE_COLS, "beta"])
                        for p in sorted(OBS_DIR.glob("obs_*.parquet"))]).join(
        me, on="signal_date", how="inner")
    blk_of = bb.select("signal_date", "block")
    rets = pl.concat([pl.read_parquet(p) for p in sorted(OBS_DIR.glob("ret_*.parquet"))]).join(
        blk_of, on="signal_date").filter(pl.col("block") >= 0)
    R_i = rets.group_by("block", "barrid").agg(((pl.col("r") + 1).log().sum().exp() - 1).alias("R_i"))
    lab = obs_me.join(blocks.select("block", "R_b", "available", "sessions"), on="block", how="inner").join(
        R_i, on=["block", "barrid"], how="left").with_columns(pl.col("R_i").fill_null(0.0))
    lab = lab.with_columns((pl.col("R_i") - pl.col("beta") * pl.col("R_b")).alias("y"))
    lab = lab.drop_nulls([*CORE_COLS, "y"]).filter(pl.all_horizontal(pl.col([*CORE_COLS, "y"]).is_finite()))
    return blocks, lab


def period_moments(obs, key):
    k = len(CORE_COLS)
    out = {}
    for g in obs.partition_by(key, maintain_order=False):
        out[g[key][0]] = R.moments(g.select(CORE_COLS).to_numpy(), g["y"].to_numpy())
    return out, k


def stage_regress():
    b, obs = daily_labels()
    blocks, mlab = monthly_labels(b)
    mlab.write_parquet(OUT / "monthly_labels.parquet")
    blocks.write_parquet(OUT / "monthly_blocks.parquet")
    summary = {}
    fits_all = []
    for freq in ("daily", "monthly"):
        if freq == "daily":
            per = b.select("signal_date", pl.col("date").alias("available")).sort("signal_date")
            data = obs
            decisions = b["signal_date"].to_list()
        else:
            per = blocks.select("signal_date", "available").sort("signal_date")
            data = mlab.select("signal_date", "barrid", *CORE_COLS, "y")
            decisions = blocks["signal_date"].to_list()
            # the final month-end (no complete block) is still a decision date
            sds = b["signal_date"].to_list()
            decisions = [d for d, f in zip(sds, month_end_flags(sds)) if f]
        mom, k = period_moments(data, "signal_date")
        per = per.filter(pl.col("signal_date").is_in(list(mom)))
        psd = per["signal_date"].to_list(); pav = np.array(per["available"].to_list(), dtype="datetime64[D]")
        M = np.array([mom[d] for d in psd])
        dec = np.array(decisions, dtype="datetime64[D]")
        eligible = np.searchsorted(pav, dec, side="right")       # periods with label available <= decision date
        assert np.all(np.diff(pav).astype(int) >= 0), "label availability not monotone"
        # ridge penalty from labels available by 31 Dec 2004 (expanding = all 2000-2004 data)
        e04 = int(np.searchsorted(pav, np.datetime64(LAMBDA_FIT_END), side="right"))
        S04 = R.window_sums(M, [e04], "expanding", None)[0]
        lam = R.choose_lambda(S04, k, SHRINK_TARGET)
        ols04, ridge04 = R.fit(S04, k, 0.0), R.fit(S04, k, lam)
        summary[freq] = dict(lambda_=lam, periods_used=e04, stock_periods_used=float(S04[0]),
                             ols_beta_z_2000_2004=ols04[2].tolist(), ridge_beta_z_2000_2004=ridge04[2].tolist(),
                             ols_raw_2000_2004=ols04[0].tolist(), ridge_raw_2000_2004=ridge04[0].tolist(),
                             norm_ratio=float(np.linalg.norm(ridge04[2]) / np.linalg.norm(ols04[2])))
        for wname, size in WINDOWS[freq].items():
            kind = {"roll5y": "roll", "decay3y": "decay", "expanding": "expanding"}[wname]
            S = R.window_sums(M, eligible, kind, size)
            for method, lm in (("ols", 0.0), ("ridge", lam)):
                for t, d in enumerate(decisions):
                    row = dict(freq=freq, window=wname, method=method, signal_date=d,
                               eligible_periods=int(eligible[t]), stock_periods=float(S[t][0]),
                               newest_label=str(pav[eligible[t] - 1]) if eligible[t] else None)
                    if eligible[t] == 0 or S[t][0] < MIN_OBS:
                        row.update(ok=False)
                    else:
                        bb_, a_, bz = R.fit(S[t], k, lm)
                        row.update(ok=True, intercept=a_, **{f"b_{s}": v for s, v in zip(CORE, bb_)},
                                   **{f"bz_{s}": v for s, v in zip(CORE, bz)})
                    fits_all.append(row)
        print("fits", freq, "lambda", lam, flush=True)
    fits = pl.DataFrame(fits_all, infer_schema_length=None)
    fits.write_parquet(OUT / "fits.parquet")
    (OUT / "regression_setup.json").write_text(json.dumps(summary, indent=2, default=str))
    prediction_diagnostics(fits, obs, mlab)


def prediction_diagnostics(fits, obs, mlab):
    """Out-of-sample fit quality at each decision date from 2005: prediction yhat = a + x'b from the
    fit as of that date, compared with the label realized afterwards (next session / next month)."""
    rows = []
    for freq, data in (("daily", obs), ("monthly", mlab.select("signal_date", "barrid", *CORE_COLS, "y"))):
        data = data.filter(pl.col("signal_date") >= PORT_START_REG)
        f = fits.filter((pl.col("freq") == freq) & pl.col("ok"))
        groups = {g["signal_date"][0]: g for g in data.partition_by("signal_date")}
        variants = {(w, m): {r["signal_date"]: r for r in f.filter((pl.col("window") == w) & (pl.col("method") == m)).to_dicts()}
                    for w in WINDOWS[freq] for m in ("ols", "ridge")}
        for d in sorted(groups):
            g = groups[d]
            x = g.select(CORE_COLS).to_numpy(); y = g["y"].to_numpy()
            if len(y) < 100:
                continue
            base = dict(freq=freq, signal_date=d, n=len(y), sum_y2=float(y @ y),
                        sum_yc2=float(((y - y.mean()) ** 2).sum()))
            # equal-alpha reference: rank IC of the plain sum of the three alphas
            rows.append(dict(base, window="equal_alpha", method="sum", ic_rank=R.spearman(x.sum(1), y),
                             ic=float(np.corrcoef(x.sum(1), y)[0, 1])))
            for (w, m), fr in variants.items():
                r = fr.get(d)
                if r is None:
                    continue
                bvec = np.array([r[f"b_{s}"] for s in CORE]); yh = r["intercept"] + x @ bvec
                yhc = yh - yh.mean(); yc = y - y.mean()
                rows.append(dict(base, window=w, method=m, ic_rank=R.spearman(yh, y), ic=float(np.corrcoef(yh, y)[0, 1]),
                                 sse=float(((y - yh) ** 2).sum()), sse_cs=float(((yc - yhc) ** 2).sum()),
                                 hit=float(np.mean(np.sign(yh) == np.sign(y))),
                                 hit_cs=float(np.mean(np.sign(yhc) == np.sign(yc))),
                                 mean_yhat=float(yh.mean()), mean_y=float(y.mean())))
        print("diagnostics", freq, flush=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / "prediction_daily_metrics.parquet")


# =================================================================== backtests
class Holdings:
    """Total portfolio weights on a fixed (sorted) id list, drifting with realized returns."""

    def __init__(self, ids, w):
        ids = np.asarray(ids, dtype=object)
        order = np.argsort(ids)
        self.ids, self.w = ids[order], np.asarray(w, dtype=float)[order]
        self.log_growth = 0.0

    def step(self, r):
        ret = float(self.w @ r)
        self.w = self.w * (1 + r) / (1 + ret)
        self.log_growth += math.log1p(ret)
        return ret


def align(ids_sorted, day_ids, day_r):
    """Returns for ids_sorted from a day's sorted all-stock return table; absent -> 0."""
    idx = np.minimum(np.searchsorted(day_ids, ids_sorted), len(day_ids) - 1)
    return np.where(day_ids[idx] == ids_sorted, day_r[idx], 0.0)


def turnover(prev, ids, total):
    """One-way turnover of new total weights vs drifted pre-trade holdings (None before the first trade)."""
    if prev is None:
        return None
    new = dict(zip(ids, total))
    old = dict(zip(prev.ids, prev.w))
    return float(0.5 * sum(abs(new.get(i, 0.0) - old.get(i, 0.0)) for i in set(new) | set(old)))


def iter_days(start, need_risk, end=END):
    """Valid sessions from start to END: (day inputs, sorted all-stock returns). Risk inputs are loaded
    only when need_risk(signal_date); if they are missing the day is held, not rebalanced."""
    days, risk, cal = Days(), Risk(), calendar()
    for year in panel_years():
        if year < start.year or year > END.year:
            continue
        retf = OBS_DIR / f"ret_{year}.parquet"
        if not retf.exists():
            continue
        rets = {g["signal_date"][0]: g.sort("barrid") for g in pl.read_parquet(retf).partition_by("signal_date")}
        for lag in read_panel(year).partition_by("signal_date", maintain_order=True):
            sd, ex, rd = (lag[c][0] for c in ("signal_date", "execution_date", "label_available_date"))
            if ex is None or rd is None or sd < start or rd > end or sd not in rets:
                continue
            if not valid_session(sd, ex, rd, cal):
                continue
            try:
                d = days.build(lag)
            except (KeyError, ValueError):
                continue
            d["rebalance_ready"] = False
            if need_risk(sd) and len(d["ii"]):
                try:
                    d["risk"] = risk.day(sd, d["candidates"])
                    d["rebalance_ready"] = True
                except (KeyError, ValueError) as exc:
                    d["risk_error"] = str(exc)
            d["alphas"] = np.nan_to_num(d["alphas"], nan=0.0, posinf=0.0, neginf=0.0)
            g = rets[sd]
            yield d, (np.asarray(g["barrid"].to_list(), dtype=object), g["r"].to_numpy())


def solve(d, alpha, te=TE, long_only=True):
    if not np.any(alpha):
        return np.zeros(len(d["ii"])), 0.0
    e, f, s = d["risk"]
    w, risk, _ = Problem(e, f, s, d["b"][d["ii"]], d["beta"], long_only=long_only, cap=te).solve(alpha)
    return w, risk


def run_strategy(idx, max_days=None, out=None):
    st = STRATEGIES[idx]
    out = out or OUT / "strategies" / st["name"]
    out.mkdir(parents=True, exist_ok=True)
    names = list(SETS[st["set"]])
    cols = [ALPHA_COLS.index(f"alpha_{s}") for s in names]
    K = len(cols)
    freq = st["freq"]
    periodic = freq != "daily"           # holds between rebalances; score from the realized part of the last block
    cal_days = sorted(calendar())
    cal_pos = {d: i for i, d in enumerate(cal_days)}
    anchor = cal_pos[min(d for d in cal_days if d >= st["start"])]

    def is_month_end(sd):
        nxt = cal_days[cal_pos[sd] + 1]
        return (nxt.year, nxt.month) != (sd.year, sd.month)

    def is_decision(sd):
        """Scheduled decision (signal) dates; the trade is at the next session's close."""
        if freq == "monthly":
            return is_month_end(sd)
        if freq == "semimonthly":
            nxt = cal_days[cal_pos[sd] + 1]
            return is_month_end(sd) or (sd.day <= 15 < nxt.day)
        if freq == "weekly":
            return (cal_pos[sd] - anchor) % 5 == 0
        return True

    if st["kind"] == "reg":
        f = pl.read_parquet(OUT / "fits.parquet").filter(
            (pl.col("freq") == st["freq"]) & (pl.col("window") == st["window"]) & (pl.col("method") == st["method"])
            & pl.col("ok")).sort("signal_date")
        fit_dates = np.array(f["signal_date"].to_list(), dtype="datetime64[D]")
        fit_b = f.select([f"b_{s}" for s in CORE]).to_numpy()

    variant = st.get("variant")
    hist_g, ew = [], dict(m=np.zeros(K), s2=np.zeros(K), w=0.0)     # score history (mir / mve variants, 9 Dec)
    if variant in ("ridgepull", "hybrid", "ridgecap", "anchor"):    # ridge fits of this set/frequency
        from config import RP_K, RP_HALF_LIFE, KAPPA_MAX, CAP_MULT
        from config import RIDGE_SETS
        fits_file = OUT / ("junkreg_fits.parquet" if st["set"] in RIDGE_SETS else f"junkreg_fits_{st['set']}.parquet")
        rf = pl.read_parquet(fits_file).filter(
            (pl.col("freq") == freq) & (pl.col("set") == st["set"]) & (pl.col("window") == "expanding")
            & (pl.col("method") == "ridge")).sort("signal_date")
        assert rf.height > 0, f"no ridge fits for {st['set']} {freq}"
        rfit_dates = np.array(rf["signal_date"].to_list(), dtype="datetime64[D]")
        rfit_bz = rf.select([f"bz_{s_}" for s_ in names]).to_numpy()
        kappa0 = A.kappa_from_half_life(RP_HALF_LIFE[freq])
    min_total = float(K) if st.get("min_tilt") else 0.0

    state = dict(pending=True)            # periodic: a rebalance is due (start, or a scheduled date reached)

    def need_risk(sd):
        return (not periodic) or state["pending"] or is_decision(sd)

    tick = time.perf_counter()
    c = np.full(K, float(st.get("c0", 1.0)))
    queue, records, events = A.ScoreQueue(), [], []
    jobs_h, base_h, meta, n_reb = None, None, None, 0
    block_days = []
    pool = ThreadPoolExecutor(max_workers=max(WORKERS, 1))
    try:
        for t, (d, (day_ids, day_r)) in enumerate(iter_days(st["start"], need_risk, st.get("end", END))):
            if max_days and t >= max_days:
                break
            sd = d["signal_date"]
            if periodic and is_decision(sd):
                state["pending"] = True
            rebalance = d["rebalance_ready"] and ((not periodic) or state["pending"])
            row = dict(t=t, signal_date=sd, execution_date=d["execution_date"], date=d["date"], rebalance=rebalance)
            if "risk_error" in d:
                events.append(dict(signal_date=sd, kind="risk_missing_hold", job="", detail=d["risk_error"]))
            if rebalance:
                # 1. close the previous holding block -> AMRW marginal score.
                #    Daily: the whole one-session block (realized after this decision -> used two decisions later).
                #    Monthly: the block's sessions already realized by this decision's signal date (all but the
                #    last session), so the score is usable now: one decision back, no lookahead.
                if st["kind"] == "amrw" and meta is not None:
                    use = [x for x in block_days if x[0] <= sd] if periodic else block_days
                    g = np.zeros(K)
                    if use:
                        bench_g = math.expm1(sum(x[2] for x in use))
                        act = {key: math.expm1(sum(x[1][key] for x in use)) - bench_g for key in jobs_h}
                        for j in range(K):
                            rp, rm, r0 = act.get(("plus", j)), act.get(("minus", j)), act.get(("base", -1))
                            if meta["delta"] == 0 or rp is None or (not meta["forward"][j] and rm is None):
                                continue
                            g[j] = A.score(rp, rm, r0, meta["delta"], meta["forward"][j])
                        if not np.isfinite(g).all():
                            raise FloatingPointError(f"nonfinite score {sd}")
                        avail = max(x[0] for x in use)
                        queue.add(meta["n"], avail, g)
                        records[meta["row"]].update(
                            score_available=avail, score_sessions=len(use), block_sessions=len(block_days),
                            block_active_base=act[("base", -1)],
                            **{f"g_{s}": float(v) for s, v in zip(names, g)},
                            **{f"blockact_plus_{s}": act.get(("plus", j)) for j, s in enumerate(names)},
                            **{f"blockact_minus_{s}": act.get(("minus", j)) for j, s in enumerate(names)})
                # 2. coefficients for this decision
                if st["kind"] == "eq":
                    c = np.ones(K)
                elif st["kind"] == "fixed":
                    c = np.array(st["c"], dtype=float)
                elif st["kind"] == "reg":
                    i = int(np.searchsorted(fit_dates, np.datetime64(sd), side="right")) - 1
                    c = fit_b[i].copy() if i >= 0 else np.zeros(K)
                    row["fit_date"] = fit_dates[i].astype(object) if i >= 0 else None
                elif n_reb > 0:
                    got = queue.take(sd)
                    c_prev = c.copy()
                    g_used = got[2] if got else np.zeros(K)
                    eta_v, kappa_v, prior = st["eta"], 0.0, 1.0
                    if variant == "avg":
                        # 9 Dec (friend's idea): step on the mean of the last avg_k realized scores, not just the latest
                        if got:
                            hist_g.append(g_used.copy())
                        g_used = np.mean(hist_g[-st["avg_k"]:], axis=0) if hist_g else np.zeros(K)
                    if variant in ("mir", "mve"):
                        # 9 Dec: weights from the history of realized marginal-tilt scores instead of a gradient step.
                        from config import MIR_HL, MIR_Z0, MVE_WIN, MVE_SHRINK, EVID_WARM
                        lam = 2.0 ** (-1.0 / MIR_HL[freq])
                        if got:
                            hist_g.append(g_used.copy())
                            ew["m"] = lam * ew["m"] + (1 - lam) * g_used
                            ew["s2"] = lam * ew["s2"] + (1 - lam) * g_used ** 2
                            ew["w"] = lam * ew["w"] + (1 - lam)
                        c_new = np.ones(K)
                        if len(hist_g) >= EVID_WARM[freq]:
                            if variant == "mir":       # marginal-IR (t-stat) weighting
                                m_ = ew["m"] / ew["w"]
                                v_ = np.maximum(ew["s2"] / ew["w"] - m_ ** 2, 1e-30)
                                neff = min(len(hist_g), (1 + lam) / (1 - lam))
                                tst = m_ / np.sqrt(v_ / neff)
                                c_new = np.maximum(0.0, tst - MIR_Z0)
                                row.update(**{f"t_{x}": float(v) for x, v in zip(names, tst)})
                            else:                      # shrunk mean-variance on the tilt-return history
                                G = np.array(hist_g[-MVE_WIN[freq]:])
                                mu = G.mean(0)
                                S = np.atleast_2d(np.cov(G, rowvar=False))
                                S = (1 - MVE_SHRINK) * S + MVE_SHRINK * np.diag(np.diag(S))
                                wv = np.linalg.solve(S + 1e-10 * np.trace(S) / K * np.eye(K), mu)
                                c_new = np.maximum(wv, 0.0)
                            if not np.isfinite(c_new).all() or c_new.sum() <= 0:
                                c_new = np.ones(K)
                        c = c_new * K / c_new.sum()
                    if variant in ("ridgepull", "hybrid", "anchor"):
                        i = int(np.searchsorted(rfit_dates, np.datetime64(sd), side="right")) - 1
                        s_str = A.ridge_strength(rfit_bz[i]) if i >= 0 else np.ones(K)
                        if variant == "ridgepull":
                            kappa_v, prior = np.minimum(KAPPA_MAX, kappa0 * np.exp(-RP_K * s_str)), 0.0
                        elif variant == "hybrid":
                            eta_v = st["eta"] * np.abs(s_str)
                        elif variant == "anchor":             # 9 Dec: pull toward the ridge-implied mix
                            pos = np.maximum(rfit_bz[i], 0.0) if i >= 0 else np.ones(K)
                            prior = K * pos / pos.sum() if pos.sum() > 0 else np.ones(K)
                            kappa_v = kappa0
                            row.update(**{f"anchor_{x}": float(v) for x, v in zip(names, prior)})
                        row.update(ridge_fit_date=rfit_dates[i].astype(object) if i >= 0 else None,
                                   **{f"s_{x}": float(v) for x, v in zip(names, s_str)},
                                   **{f"eta_{x}": float(v) for x, v in zip(names, np.broadcast_to(eta_v, (K,)))},
                                   **{f"kappa_{x}": float(v) for x, v in zip(names, np.broadcast_to(kappa_v, (K,)))})
                    if variant not in ("mir", "mve"):
                        c, raw, floored = A.update(c_prev, g_used, eta_v, kappa_v, floor=st.get("floor", True), prior=prior)
                    if st.get("renorm") and np.abs(c).sum() > 0:
                        c = c * K / np.abs(c).sum()
                    row.update(score_index=got[0] if got else None, score_available_used=got[1] if got else None,
                               **{f"c_prev_{s}": float(v) for s, v in zip(names, c_prev)},
                               **{f"g_used_{s}": float(v) for s, v in zip(names, g_used)})
                if variant == "ridgecap":                     # cap shares at the ridge |bz| shares (also at the start)
                    i = int(np.searchsorted(rfit_dates, np.datetime64(sd), side="right")) - 1
                    if i >= 0:
                        bzr = np.abs(rfit_bz[i])
                        share = bzr / bzr.sum() if bzr.sum() > 0 else np.full(K, 1.0 / K)
                        capv = np.minimum(1.0, CAP_MULT * share)          # 2x the ridge share (user, 7 Dec)
                        c = A.cap_project(c, capv)
                        row.update(**{f"cap_{x}": float(v) for x, v in zip(names, capv)})
                row.update(**{f"c_{s}": float(v) for s, v in zip(names, c)})
                # 3. portfolios: actual (+ AMRW perturbations around today's coefficients)
                A_ = d["alphas"][:, cols]
                jobs = [("base", -1, c)]
                delta, forward = 0.0, [False] * K
                if st["kind"] == "amrw" and (np.any(c) or min_total > 0):
                    delta, pert = A.perturbations(c, floor=st.get("floor", True), min_total=min_total)
                    for j, plus, minus in pert:
                        jobs.append(("plus", j, plus))
                        if minus is None:
                            forward[j] = True
                        else:
                            jobs.append(("minus", j, minus))

                def work(job):
                    kind, j, cc = job
                    try:
                        return kind, j, solve(d, A_ @ cc, st.get("te", TE), st.get("long_only", True)), None
                    except (ValueError, AssertionError) as exc:
                        return kind, j, None, str(exc)

                results = list(pool.map(work, jobs))
                ids = np.asarray(d["ids"], dtype=object)
                new_h = {}
                for kind, j, r_, e_ in results:
                    if e_:
                        events.append(dict(signal_date=sd, kind="solver_failure", job=f"{kind}{j}", detail=e_))
                        if kind != "base":
                            continue
                        r_ = (np.zeros(len(d["ii"])), 0.0)            # base failure -> hold benchmark
                    total = d["b"].copy(); total[d["ii"]] += r_[0]
                    new_h[(kind, j)] = Holdings(ids, total)
                    if kind == "base":
                        row.update(predicted_te=r_[1], turnover=turnover(base_h, ids, total),
                                   base_failed=e_ is not None)
                jobs_h, base_h = new_h, new_h[("base", -1)]
                meta = dict(delta=delta, forward=forward, row=len(records), n=n_reb)
                n_reb += 1
                block_days = []
                state["pending"] = False
            elif base_h is not None:
                row["turnover"] = 0.0
            if base_h is None:
                continue                                      # not invested until the first rebalance
            # 4. realize today's holding-period return for every live portfolio, drift weights
            rb = float(d["b"] @ d["r"])
            r_al = align(base_h.ids, day_ids, day_r)
            rp, logs = None, {}
            for key, h in jobs_h.items():
                v = h.step(r_al)
                logs[key] = math.log1p(v)
                if key == ("base", -1):
                    rp = v
            row.update(portfolio_return=rp, benchmark_return=rb, active_return=rp - rb)
            block_days.append((d["date"], logs, math.log1p(rb)))     # (return realized at close of, ...)
            records.append(row)
            if len(records) % 500 == 1:
                print(st["name"], sd, "c", np.round(c, 4), round(time.perf_counter() - tick), "s", flush=True)
        status = "complete"
    except FloatingPointError as exc:
        status = f"stopped: {exc}"
    finally:
        pool.shutdown()
    pl.DataFrame(records, infer_schema_length=None).write_parquet(out / "daily.parquet")
    if events:
        pl.DataFrame(events, infer_schema_length=None).write_csv(out / "events.csv")
    (out / "run.json").write_text(json.dumps(dict(strategy=st, status=status, days=len(records), rebalances=n_reb,
                                                  runtime_seconds=time.perf_counter() - tick), indent=2, default=str))
    print("COMPLETE", st["name"], status, len(records), "days", n_reb, "rebalances",
          round(time.perf_counter() - tick), "s", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "alphas":
        stage_alphas()
    elif stage == "obs":
        stage_obs(2000 + int(sys.argv[2]))          # array task 0..25 -> signal year 2000..2025
    elif stage == "junk":
        import junk
        junk.stage_junk()
    elif stage == "bab":
        import bab
        bab.stage_bab()
    elif stage == "export":
        import junk_export  # noqa: F401  (writes results/report/junk_series.csv on import)
    elif stage == "export_te5":
        import te5_export  # noqa: F401  (writes results/report/te5_series.csv on import)
    elif stage == "regjunk":
        import regjunk
        regjunk.main(tuple(sys.argv[2:]) or None)
    elif stage == "sigbuild":
        from config import EXTRA_SIGS
        import sigbuild
        sigbuild.env()
        sigbuild.BUILDERS[EXTRA_SIGS[int(sys.argv[2])]]()
    elif stage == "select":
        import select_signals
        select_signals.main()
    elif stage == "regress":
        stage_regress()
    elif stage == "port":
        run_strategy(int(sys.argv[2]))
    elif stage == "pilot":
        run_strategy(int(sys.argv[2]), max_days=70 if STRATEGIES[int(sys.argv[2])]["freq"] in ("daily", "weekly") else 150, out=OUT / "pilot" / STRATEGIES[int(sys.argv[2])]["name"])
    elif stage in ("checks", "report"):
        import report
        getattr(report, stage)()
    else:
        raise SystemExit(f"unknown stage {stage}")
