"""Adaptive signal combination by realized marginal portfolio performance.

Stages (Slurm via run.sbatch; read BYU_ORC_AGENTS.md first):
  prep        load sf-quant predicted alphas, audit data quality, fix the last reliable date
  pilot       first 40 decision dates of one Version-2 strategy and the constant strategy + checks
  strategy N  run strategy N of config.STRATEGIES from the first 2005 date to the endpoint
  checks      verify formulas, timing, no reuse, constraints, benchmark-strategy conventions
  report      selection table, heatmap, charts, test-period statistics

Timeline for decision t (consecutive NYSE sessions):
  signal date sd_t (alphas, beta, risk observed at close)
  -> formation/execution date ex_t = sd_t + 1 session (trade at close)
  -> holding period ex_t close .. rd_t close, rd_t = ex_t + 1 session
  -> outcome available at close rd_t
  -> first decision that can use it: the one whose signal date is rd_t, i.e. decision t+2.
The update applied at decision t therefore uses the score from portfolios formed at
decision t-2 (the most recent completed score), and each score is used at most once.

Every portfolio (actual, baseline, perturbed, constant) solves the same problem:
zero active investment, zero active beta, benchmark + active >= 0, predicted TE <= 2.5% (changed from 5% at user request).
Results are gross: the existing backtest conventions have no transaction-cost model.
"""
import hashlib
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
from config import (ALPHA_COLS, ALPHA_DIR, ETAS, FIRST_EXECUTION, HALF_LIVES, HERE, LARGE_GRADIENT_MULTIPLE,
                    OUT, PREP, SELECTION_END, SIGNALS, STRATEGIES, TE, TEST_START, WORKERS)
from data import Days, Risk, calendar, panel_years, read_panel, valid_session
from optimizer import Problem

K = len(SIGNALS)


# =================================================================== prep and data audit
def prep():
    import sf_quant.data as sfd
    from sf_quant.data import _tables
    sfd.env(root=str(Path.home()), database="production")
    ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    years = [y for y in panel_years() if y >= 2004]
    for y in years:
        a = sfd.load_alphas(date(y, 1, 1), date(y, 12, 31), names=list(SIGNALS))
        assert not a.select("date", "barrid", "signal_name").is_duplicated().any(), f"duplicate alphas {y}"
        # The installed sf-quant may name the value column alpha_value or alpha; use the one numeric column.
        value = [c for c in a.columns if c not in ("date", "barrid", "signal_name") and a.schema[c].is_numeric()]
        assert len(value) == 1, f"unexpected load_alphas columns: {a.columns}"
        if y == years[0]:
            print("load_alphas columns:", a.columns, "-> using", value[0], flush=True)
        a = a.pivot(on="signal_name", index=["date", "barrid"], values=value[0])
        for s in SIGNALS:
            if s not in a.columns:
                a = a.with_columns(pl.lit(None, dtype=pl.Float64).alias(s))
        a.select("date", "barrid", *[pl.col(s).alias(f"alpha_{s}") for s in SIGNALS]).write_parquet(ALPHA_DIR / f"alphas_{y}.parquet")
        print("alphas", y, a.height, flush=True)

    # Session-level data audit.
    cal = sorted(d for d in calendar() if date(2004, 12, 1) <= d <= date.today())
    rows = []
    for y in years:
        assets = pl.read_parquet(PREP / f"assets_{y}.parquet").filter(pl.col("in_universe"))
        uni = assets.group_by("date").agg(pl.len().alias("universe_n"),
                                          pl.col("return").is_finite().fill_null(False).mean().alias("finite_return_share"))
        panel = read_panel(y)
        cov = panel.group_by("signal_date").agg(
            *[pl.col(c).is_finite().fill_null(False).mean().alias(f"coverage_{s}") for c, s in zip(ALPHA_COLS, SIGNALS)]
        ).rename({"signal_date": "date"})
        exp_dates = set(_tables.exposures_table.scan(y).select("date").unique().collect()["date"].to_list())
        cov_dates = set(_tables.covariances_table.scan(y).select("date").unique().collect()["date"].to_list())
        frame = uni.join(cov, on="date", how="full", coalesce=True)
        for r in frame.iter_rows(named=True):
            r["has_exposures"] = r["date"] in exp_dates
            r["has_covariance"] = r["date"] in cov_dates
            rows.append(r)
    found = {r["date"]: r for r in rows}
    audit = []
    for d in cal:
        r = found.get(d, {"date": d})
        ok = (r.get("universe_n") or 0) > 1000 and (r.get("finite_return_share") or 0) >= 0.98 \
            and r.get("has_exposures", False) and r.get("has_covariance", False) \
            and all((r.get(f"coverage_{s}") or 0) >= 0.7 for s in SIGNALS)
        audit.append({**{k: r.get(k) for k in ["universe_n", "finite_return_share", *[f"coverage_{s}" for s in SIGNALS],
                                               "has_exposures", "has_covariance"]}, "date": d, "complete": ok})
    audit = pl.DataFrame(audit, infer_schema_length=None).sort("date")
    flags = audit["complete"].to_list()
    dates = audit["date"].to_list()
    start = next(i for i, d in enumerate(dates) if d >= date(2005, 1, 3))
    # Systematic problems begin at the first incomplete session after which at least 5 of the
    # next 20 sessions are also incomplete; isolated incomplete sessions are listed (missing alphas = 0).
    stop = next((i for i in range(start, len(dates)) if not flags[i] and sum(not f for f in flags[i:i + 20]) >= 5), len(dates))
    endpoint = max(d for d, f in zip(dates[:stop], flags[:stop]) if f)
    isolated = [str(d) for d, f in zip(dates[start:stop], flags[start:stop]) if not f]
    audit.write_csv(OUT / "data_audit_sessions.csv")
    evidence = audit.filter(pl.col("date") >= date(2025, 1, 1)).filter(~pl.col("complete")).head(25)
    (OUT / "endpoint.json").write_text(json.dumps(dict(
        last_reliable_date=str(endpoint), first_systematic_problem=str(dates[stop]) if stop < len(dates) else None,
        isolated_incomplete_sessions_traded_with_missing_alpha_as_zero=isolated,
        rule="Session complete if universe>1000, finite returns>=98%, Barra exposures and covariance present, "
             "alpha coverage>=70% for each signal. Endpoint = last complete session before the first incomplete "
             "session followed by >=5 incomplete sessions in the next 20.",
        first_incomplete_sessions_after_2025=evidence.to_dicts()), indent=2, default=str))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob("*.py"))}
    (OUT / "config.json").write_text(json.dumps(dict(
        signals=SIGNALS, te_cap=TE, strategies=STRATEGIES, etas=ETAS, half_lives=HALF_LIVES,
        selection=f"{FIRST_EXECUTION}..{SELECTION_END}", test=f"{TEST_START}..endpoint",
        costs="gross: existing backtest conventions have no transaction-cost model; turnover reported",
        code_sha256=code, prep=str(PREP)), indent=2, default=str))
    print("ENDPOINT", endpoint, "isolated incomplete sessions:", len(isolated), flush=True)


def endpoint():
    return date.fromisoformat(json.loads((OUT / "endpoint.json").read_text())["last_reliable_date"])


# =================================================================== daily inputs
def iter_days(end, skips):
    days, risk, cal = Days(), Risk(), calendar()
    for year in panel_years():
        if year < FIRST_EXECUTION.year - 1 or year > end.year:
            continue
        for lag in read_panel(year).partition_by("signal_date", maintain_order=True):
            sd, ex, rd = (lag[c][0] for c in ("signal_date", "execution_date", "label_available_date"))
            if ex is None or rd is None or ex < FIRST_EXECUTION or rd > end:
                continue
            if not valid_session(sd, ex, rd, cal):
                skips.append(dict(signal_date=sd, reason="nonconsecutive sessions")); continue
            try:
                d = days.build(lag)
                if len(d["ii"]) == 0:
                    raise ValueError("no stocks with lagged beta and risk")
                d["risk"] = risk.day(sd, d["candidates"])
            except (KeyError, ValueError) as exc:
                skips.append(dict(signal_date=sd, reason=str(exc))); continue
            d["alphas"] = np.nan_to_num(d["alphas"], nan=0.0, posinf=0.0, neginf=0.0)
            yield d


def solve(d, c):
    """Optimize the long-only total portfolio for coefficients c. Returns (active weights, risk)."""
    alpha = d["alphas"] @ c
    if not np.any(alpha):
        return np.zeros(len(d["ii"])), 0.0
    e, f, s = d["risk"]
    w, risk, _ = Problem(e, f, s, d["b"][d["ii"]], d["beta"], long_only=True, cap=TE).solve(alpha)
    return w, risk


def turnover(d, w, prev):
    """One-way turnover of total weights vs drifted pre-trade holdings (None at a segment start)."""
    if prev is None or prev[1] != d["execution_date"]:
        return None
    held = prev[0]
    total = d["b"].copy(); total[d["ii"]] += w
    pv = np.array([held.get(i, 0.0) for i in d["ids"]])
    gone = sum(abs(v) for v in held.values()) - np.abs(pv).sum()
    return float(0.5 * (np.abs(total - pv).sum() + max(gone, 0.0)))


# =================================================================== one strategy
def run_strategy(idx, out_dir=None, max_days=None):
    st = STRATEGIES[idx]
    out = out_dir or OUT / "strategies" / st["name"]
    out.mkdir(parents=True, exist_ok=True)
    kappa = A.kappa_from_half_life(st["half_life"]) if st["version"] != "constant" else 0.0
    adaptive = st["version"] != "constant"
    tick = time.perf_counter()
    end = endpoint()
    c = np.ones(K)
    queue, ex_of, records, events, skips = A.ScoreQueue(), {}, [], [], []
    holdings, holding_year, prev, abs_g = [], None, None, []
    pool = ThreadPoolExecutor(max_workers=WORKERS)

    def flush_holdings():
        if holdings:
            pl.concat(holdings).write_parquet(out / f"holdings_{holding_year}.parquet")

    try:
        for t, d in enumerate(iter_days(end, skips)):
            if max_days and t >= max_days:
                break
            ex, sd = d["execution_date"], d["signal_date"]
            ex_of[t] = ex
            row = dict(t=t, signal_date=sd, execution_date=ex, date=d["date"], n_active=len(d["ii"]),
                       unresolved_returns=d["unresolved"])
            # ---- 1. coefficient update from the newest completed, unused score
            if adaptive and t > 0:
                got = queue.take(sd)
                c_prev = c.copy()
                if got is None:
                    g_used = np.zeros(K)
                    row.update(score_index=None, score_execution_date=None, score_available_date=None)
                else:
                    s, avail, g_used = got
                    row.update(score_index=s, score_execution_date=ex_of[s], score_available_date=avail)
                c, raw, floored = A.update(c_prev, g_used, st["eta"], kappa)
                if not (np.isfinite(c).all() and np.isfinite(raw).all()):
                    raise FloatingPointError(f"nonfinite coefficient update at {ex}: {raw}")
                for j in np.flatnonzero(floored):
                    events.append(dict(execution_date=ex, kind="zero_floor", signal=SIGNALS[j], value=float(raw[j])))
                row.update(**{f"c_prev_{s_}": v for s_, v in zip(SIGNALS, c_prev)},
                           **{f"g_used_{s_}": v for s_, v in zip(SIGNALS, g_used)},
                           **{f"raw_{s_}": v for s_, v in zip(SIGNALS, raw)})
            row.update(**{f"c_{s_}": v for s_, v in zip(SIGNALS, c)})
            # ---- 2. actual portfolio and (adaptive only) perturbations around today's coefficients
            jobs = [("base", -1, c)]
            delta, forward = 0.0, [False] * K
            if adaptive and np.any(c):
                delta, pert = A.perturbations(c)
                for j, plus, minus in pert:
                    jobs.append(("plus", j, plus))
                    if minus is None:
                        forward[j] = True
                        events.append(dict(execution_date=ex, kind="forward_difference", signal=SIGNALS[j], value=float(c[j])))
                    else:
                        jobs.append(("minus", j, minus))

            def work(job):
                kind, j, cc = job
                try:
                    return kind, j, solve(d, cc), None
                except (ValueError, AssertionError) as exc:
                    return kind, j, None, str(exc)

            results = {(k, j): (res, err) for k, j, res, err in pool.map(work, jobs)}
            bench = float(d["b"] @ d["r"])
            r_ii = d["r"][d["ii"]]
            ret = {}
            for (k, j), (res, err) in results.items():
                if err:
                    events.append(dict(execution_date=ex, kind="solver_failure", signal=SIGNALS[j] if j >= 0 else "base", value=None, detail=err))
                    ret[(k, j)] = None
                else:
                    ret[(k, j)] = float(res[0] @ r_ii)
            base_res, base_err = results[("base", -1)]
            w = base_res[0] if base_res else np.zeros(len(d["ii"]))      # base failure -> hold benchmark
            row.update(active_return=float(w @ r_ii), benchmark_return=bench, portfolio_return=bench + float(w @ r_ii),
                       predicted_te=base_res[1] if base_res else 0.0, base_failed=base_err is not None,
                       turnover=turnover(d, w, prev), delta=delta)
            # ---- 3. new marginal scores (realized at close of d["date"]; usable from decision t+2)
            if adaptive:
                g = np.zeros(K)
                for j in range(K):
                    rp, rm, r0 = ret.get(("plus", j)), ret.get(("minus", j)), ret.get(("base", -1))
                    row.update(**{f"plus_{SIGNALS[j]}": rp, f"minus_{SIGNALS[j]}": rm, f"forward_{SIGNALS[j]}": forward[j]})
                    if delta == 0:
                        continue
                    if rp is None or (forward[j] and r0 is None) or (not forward[j] and rm is None):
                        events.append(dict(execution_date=ex, kind="score_zero_failed_perturbation", signal=SIGNALS[j], value=None))
                        continue
                    g[j] = A.score(rp, rm, r0, delta, forward[j])
                    if not math.isfinite(g[j]):
                        raise FloatingPointError(f"nonfinite score at {ex}")
                    if len(abs_g) >= 50 and abs(g[j]) > LARGE_GRADIENT_MULTIPLE * np.median(abs_g):
                        events.append(dict(execution_date=ex, kind="large_gradient", signal=SIGNALS[j], value=float(g[j])))
                    abs_g.append(abs(g[j]))
                row.update(base_active_return=ret.get(("base", -1)), **{f"g_{s_}": v for s_, v in zip(SIGNALS, g)},
                           score_outcome_available=d["date"])
                queue.add(t, d["date"], g)
                # counterfactual turnover from the same pre-trade holdings (costs are zero, so net = gross)
                for (k, j), (res, err) in results.items():
                    if k != "base" and res is not None:
                        row[f"turnover_{k}_{SIGNALS[j]}"] = turnover(d, res[0], prev)
            # ---- 4. carry actual holdings forward
            total = d["b"].copy(); total[d["ii"]] += w
            prev = (dict(zip(d["ids"], total * (1 + d["r"]) / (1 + row["portfolio_return"]))), d["date"])
            if holding_year != ex.year:
                flush_holdings(); holdings, holding_year = [], ex.year
            holdings.append(pl.DataFrame(dict(execution_date=[ex] * len(d["ii"]),
                                              barrid=d["candidates"]["barrid"], active_weight=w.astype(np.float32))))
            records.append(row)
            if t % 250 == 0:
                print(st["name"], ex, "c", np.round(c, 4), round(time.perf_counter() - tick), "s", flush=True)
        status = "complete"
    except FloatingPointError as exc:
        status = f"stopped: {exc}"
        print("STOPPED", st["name"], exc, flush=True)
    finally:
        pool.shutdown()
    flush_holdings()
    pl.DataFrame(records, infer_schema_length=None).write_parquet(out / "daily.parquet")
    if events:
        pl.DataFrame(events, infer_schema_length=None).write_csv(out / "events.csv")
    if skips:
        pl.DataFrame(skips).write_csv(out / "skipped_dates.csv")
    (out / "run.json").write_text(json.dumps(dict(strategy=st, kappa=kappa, status=status, days=len(records),
                                                  runtime_seconds=time.perf_counter() - tick, endpoint=str(end)),
                                             indent=2, default=str))
    print("COMPLETE", st["name"], status, len(records), "days", round(time.perf_counter() - tick), "s", flush=True)


# =================================================================== checks
def check_strategy(out, st, const=None):
    d = pl.read_parquet(out / "daily.parquet").sort("t")
    res = dict(strategy=st["name"], days=d.height)
    assert d["predicted_te"].max() <= TE + 1e-6
    if st["version"] == "constant":
        assert all((d[f"c_{s}"] == 1).all() for s in SIGNALS)
        return res
    kappa = A.kappa_from_half_life(st["half_life"])
    rows = d.to_dicts()
    by_t = {r["t"]: r for r in rows}
    used = []
    for r in rows:
        # score denominators: recompute each new score from the stored portfolio returns
        for s in SIGNALS:
            g = r[f"g_{s}"]
            if r["delta"] and r[f"plus_{s}"] is not None and (r[f"minus_{s}"] is not None or r[f"forward_{s}"]):
                expect = A.score(r[f"plus_{s}"], r[f"minus_{s}"], r["base_active_return"], r["delta"], r[f"forward_{s}"])
                assert abs(g - expect) <= 1e-12 * max(1, abs(expect)), (r["execution_date"], s)
        if r["t"] == 0:
            assert all(r[f"c_{s}"] == 1 for s in SIGNALS)
            continue
        cp = np.array([r[f"c_prev_{s}"] for s in SIGNALS]); gu = np.array([r[f"g_used_{s}"] for s in SIGNALS])
        cn = np.array([r[f"c_{s}"] for s in SIGNALS])
        prev = by_t.get(r["t"] - 1)
        if prev:
            assert np.array_equal(cp, np.array([prev[f"c_{s}"] for s in SIGNALS])), "coefficient state not carried"
        np.testing.assert_allclose(cn, np.maximum(0, cp + st["eta"] * gu - kappa * (cp - 1)), rtol=0, atol=1e-15)
        if r["score_index"] is not None:
            src = by_t[r["score_index"]]
            assert np.array_equal(gu, np.array([src[f"g_{s}"] for s in SIGNALS])), "used score differs from stored"
            assert r["score_available_date"] == src["date"] <= r["signal_date"] < r["execution_date"], "future outcome used"
            used.append(r["score_index"])
        else:
            assert not gu.any()
    assert all(a < b for a, b in zip(used, used[1:])), "a score was reused"
    lags = [r["t"] - r["score_index"] for r in rows if r["score_index"] is not None]
    res.update(updates_with_score=len(used), score_lag_counts={int(k): lags.count(k) for k in set(lags)})
    if const is not None:
        assert d["execution_date"].to_list() == const["execution_date"].to_list(), "dates differ from constant strategy"
        assert np.array_equal(d["benchmark_return"].to_numpy(), const["benchmark_return"].to_numpy())
    # continuity at the selection/test split: state carried, holdings carried (turnover measured)
    first_test = d.filter(pl.col("execution_date") >= TEST_START).row(0, named=True)
    assert first_test["turnover"] is not None and first_test["t"] > 0
    res["split_first_test_day"] = str(first_test["execution_date"])
    return res


def checks():
    const_dir = OUT / "strategies" / "constant"
    const = pl.read_parquet(const_dir / "daily.parquet").sort("t")
    results = [check_strategy(OUT / "strategies" / st["name"], st, const) for st in STRATEGIES]
    (OUT / "checks.json").write_text(json.dumps(dict(passed=True, strategies=results), indent=2, default=str))
    print(json.dumps(results, indent=1, default=str)); print("ALL CHECKS PASSED", flush=True)


def pilot():
    print("endpoint", endpoint(), flush=True)
    pdir = OUT / "pilot"
    v2 = next(i for i, s in enumerate(STRATEGIES) if s["name"] == "v2_eta100_H21")
    for idx in (0, v2):
        t0 = time.perf_counter()
        run_strategy(idx, pdir / STRATEGIES[idx]["name"], max_days=40)
        print(STRATEGIES[idx]["name"], "seconds per day", round((time.perf_counter() - t0) / 40, 2), flush=True)
    st = STRATEGIES[v2]
    d = pl.read_parquet(pdir / st["name"] / "daily.parquet")
    kappa = A.kappa_from_half_life(st["half_life"])
    rows = d.sort("t").to_dicts()
    for r in rows[1:]:
        cp = np.array([r[f"c_prev_{s}"] for s in SIGNALS]); gu = np.array([r[f"g_used_{s}"] for s in SIGNALS])
        np.testing.assert_allclose([r[f"c_{s}"] for s in SIGNALS], np.maximum(0, cp + st["eta"] * gu - kappa * (cp - 1)), atol=1e-15)
    print(d.select("execution_date", "score_index", "delta", *[f"g_{s}" for s in SIGNALS], *[f"c_{s}" for s in SIGNALS]).head(8))
    print("score lags:", sorted({r["t"] - r["score_index"] for r in rows if r.get("score_index") is not None}))
    print("PILOT PASSED", flush=True)


# =================================================================== report
def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(annual_active_return=float(x.mean() * 252), realized_te=float(x.std(ddof=1) * np.sqrt(252)),
                information_ratio=float(np.sqrt(252) * x.mean() / x.std(ddof=1)))


def nw_t(x, lags=5):
    """Newey-West t-statistic of the mean (Bartlett weights)."""
    x = np.asarray(x, dtype=float); n = len(x); m = x.mean(); z = x - m
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return float(m / np.sqrt(v / n)) if v > 0 else float("nan")


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = OUT / "figures"; figs.mkdir(exist_ok=True)
    end = endpoint()
    data, table = {}, []
    for st in STRATEGIES:
        p = OUT / "strategies" / st["name"]
        d = pl.read_parquet(p / "daily.parquet").sort("execution_date")
        data[st["name"]] = d
        ev = pl.read_csv(p / "events.csv") if (p / "events.csv").exists() else pl.DataFrame({"kind": []}, schema={"kind": pl.Utf8})
        sel = d.filter(pl.col("execution_date") <= SELECTION_END)
        C = sel.select([f"c_{s}" for s in SIGNALS]).to_numpy()
        dc = np.abs(np.diff(C, axis=0)).max() if len(C) > 1 else 0.0
        tv = sel["turnover"].drop_nulls().to_numpy()
        runinfo = json.loads((p / "run.json").read_text())
        table.append(dict(strategy=st["name"], version=st["version"], eta=st["eta"],
                          half_life=("inf" if st["version"] == "v1" else str(st["half_life"])),
                          kappa=A.kappa_from_half_life(st["half_life"]) if st["version"] != "constant" else None,
                          days=sel.height, **stats(sel["active_return"].to_numpy()),
                          mean_daily_turnover=float(tv.mean()), annual_turnover=float(tv.mean() * 252), costs=0.0,
                          max_coefficient=float(C.max()), largest_daily_coef_change=float(dc),
                          solver_failures=int((ev["kind"] == "solver_failure").sum()) if ev.height else 0,
                          zero_floor_events=int((ev["kind"] == "zero_floor").sum()) if ev.height else 0,
                          forward_differences=int((ev["kind"] == "forward_difference").sum()) if ev.height else 0,
                          large_gradients=int((ev["kind"] == "large_gradient").sum()) if ev.height else 0,
                          status=runinfo["status"]))
    tab = pl.DataFrame(table, infer_schema_length=None)
    tab.write_csv(OUT / "selection_period_table.csv")
    ok = tab.filter(pl.col("status") == "complete")
    best = {v: ok.filter(pl.col("version") == v).sort("information_ratio", descending=True).row(0, named=True)
            for v in ("v1", "v2")}
    overall = ok.filter(pl.col("version") != "constant").sort("information_ratio", descending=True).row(0, named=True)
    selection = dict(selected_v1=best["v1"]["strategy"], selected_v2=best["v2"]["strategy"],
                     overall_winner=overall["strategy"], criterion="highest gross active IR, first 2005 date..2015-06-30",
                     boundary=dict(v1_eta_at_edge=best["v1"]["eta"] in (min(ETAS), max(ETAS)),
                                   v2_eta_at_edge=best["v2"]["eta"] in (min(ETAS), max(ETAS)),
                                   v2_half_life_at_edge=best["v2"]["half_life"] in (str(min(HALF_LIVES)), str(max(HALF_LIVES)))))
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2, default=str))
    # Heatmap: rows eta, columns pull half-life (no pull = Version 1).
    cols = ["inf"] + [str(h) for h in HALF_LIVES]
    H = np.array([[tab.filter((pl.col("eta") == e) & (pl.col("half_life") == c))["information_ratio"][0]
                   for c in cols] for e in ETAS])
    const_ir = tab.filter(pl.col("version") == "constant")["information_ratio"][0]
    fig, ax = plt.subplots(figsize=(8, 3.8)); im = ax.imshow(H, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(cols)), ["no pull (V1)"] + [f"H={h}" for h in HALF_LIVES]); ax.set_yticks(range(len(ETAS)), [f"eta={e:g}" for e in ETAS])
    for i in range(len(ETAS)):
        for j in range(len(cols)):
            ax.text(j, i, f"{H[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Selection-period active IR (2005 to 2015-06-30), gross. Constant [1,1,1]: {const_ir:.3f}")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(figs / "selection_ir_heatmap.png", dpi=200); plt.close(fig)
    # Cumulative active performance: sum of log(1 + portfolio) - log(1 + benchmark).
    show = [(best["v1"]["strategy"], "Selected Version 1"), (best["v2"]["strategy"], "Selected Version 2"), ("constant", "Constant [1,1,1]")]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, label in show:
        d = data[name]
        ax.plot(d["date"], np.cumsum(np.log1p(d["portfolio_return"].to_numpy()) - np.log1p(d["benchmark_return"].to_numpy())), lw=1, label=f"{label} ({name})")
    ax.axvline(np.datetime64(TEST_START), color="k", ls="--", lw=.8)
    ax.axvspan(np.datetime64(data["constant"]["date"].min()), np.datetime64(TEST_START), color="grey", alpha=.08)
    ax.text(np.datetime64("2006-01-01"), ax.get_ylim()[1] * .92, "selection period: adaptive results in sample", fontsize=8)
    ax.text(np.datetime64("2015-09-01"), ax.get_ylim()[1] * .92, "test period (parameters frozen)", fontsize=8)
    ax.set(ylabel="Cumulative active log return", title=f"Cumulative active performance, gross, through {end}")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs / "cumulative_active.png", dpi=200); plt.close(fig)
    # Coefficient paths (unnormalized), full and from 2008.
    for name in (best["v1"]["strategy"], best["v2"]["strategy"]):
        d = data[name]
        for suffix, frame in (("", d), ("_from2008", d.filter(pl.col("execution_date") >= date(2008, 1, 1)))):
            fig, ax = plt.subplots(figsize=(11, 4))
            for s in SIGNALS:
                ax.plot(frame["execution_date"], frame[f"c_{s}"], lw=1, label=s)
            ax.axhline(1, color="grey", ls=":", lw=.8); ax.axvline(np.datetime64(TEST_START), color="k", ls="--", lw=.8)
            ax.set(title=f"{name}: unnormalized coefficients", ylabel="Coefficient on sf-quant alpha"); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(figs / f"coefficients_{name}{suffix}.png", dpi=200); plt.close(fig)
    # Test-period statistics.
    test = []
    const_test = data["constant"].filter(pl.col("execution_date") >= TEST_START)
    for name, label in show:
        d = data[name].filter(pl.col("execution_date") >= TEST_START)
        a = d["active_return"].to_numpy(); tv = d["turnover"].drop_nulls().to_numpy()
        rel = np.cumsum(np.log1p(d["portfolio_return"].to_numpy()) - np.log1p(d["benchmark_return"].to_numpy()))
        diff = a - const_test["active_return"].to_numpy()
        test.append(dict(strategy=name, label=label, start=str(d["date"].min()), end=str(d["date"].max()), days=d.height,
                         **stats(a), mean_predicted_te=float(d["predicted_te"].mean()),
                         annual_turnover=float(tv.mean() * 252), max_relative_drawdown=float(np.expm1(rel - np.maximum.accumulate(rel)).min()),
                         diff_vs_constant_annual=float(diff.mean() * 252), diff_vs_constant_nw_t=nw_t(diff) if name != "constant" else None,
                         gross_or_net="gross"))
    pl.DataFrame(test).write_csv(OUT / "test_period_stats.csv")
    print(tab.select("strategy", "information_ratio", "annual_active_return", "annual_turnover", "max_coefficient",
                     "largest_daily_coef_change", "zero_floor_events", "solver_failures"))
    print(json.dumps(selection, indent=1)); print(pl.DataFrame(test)); print("COMPLETE report", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "strategy":
        run_strategy(int(sys.argv[2]))
    else:
        if stage == "compare":
            import compare
            compare.main()
        elif stage == "oos":
            import oos
            oos.main()
        else:
            {"prep": prep, "pilot": pilot, "checks": checks, "report": report}[stage]()
