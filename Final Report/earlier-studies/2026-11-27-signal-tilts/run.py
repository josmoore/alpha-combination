"""Train/test signal-combination study with marginal signal tilts.

Stages (run through run.sbatch on Fulton; read BYU_ORC_AGENTS.md first):
  coefs        daily ridge coefficients for all 30 grid settings (2005 onward),
               fitted only on labels known before each execution date (from 2000)
  pilot        data, risk-model, optimizer and solver-noise checks on 3 dates
  grid YEAR    long-short backtest of the 30 ridge settings, training dates only
  select       pick the setting with the best 2005-2014 long-short active IR
  tilts YEAR   base + 3 tilts for equal weight and the selected ridge,
               long-short and long-only, all dates 2005 onward
  report       tables and charts split into training (2005-2014) and test (2015+)

Tilt definition: signal weights m (equal: 1,1,1; ridge: that day's fitted
coefficients). Tilt toward signal j: m_j += 1% * sum_k |m_k|. Re-optimize under
identical constraints. Tilt portfolio = tilted active weights - base active
weights; its daily return is the marginal return of that tilt.

Transfer coefficient (as in the 27 Oct Codex study): for a given alpha,
  TC = (alpha'h_LO / risk_LO) / (alpha'h_LS / risk_LS)
i.e. forecast return per unit of predicted risk that survives the long-only
rule, relative to the long-short portfolio with the same other constraints.
Long-short TC is 1 by construction, so delta-TC is reported for long-only.
"""
import bisect
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import polars as pl

import ridge
from config import (EQUAL_STANDARDIZATION_HALF_LIFE, GRID, OUT, PENALTIES, SIGNALS, TE, TEST_START,
                    TILT, TRAIN_END, TRAIN_START, WORKERS, HALF_LIVES)
from data import Days, Risk, calendar, panel_years, read_panel, valid_session
from optimizer import Problem

assert ridge.TILT_FRACTION == TILT
K = len(SIGNALS)
EQUAL_KEY = (EQUAL_STANDARDIZATION_HALF_LIFE, PENALTIES[0])  # penalty irrelevant for means/scales
ALPHAS = [(m, t) for m in ("equal", "ridge") for t in ("base", *[f"tilt_{s}" for s in SIGNALS])]


def ir(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(252) * x.mean() / x.std(ddof=1)) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


# ---------------------------------------------------------------- coefficients
def coefs():
    """Daily moments of (scores, market-beta residual return), then EW ridge fits."""
    tick = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    cal = calendar()
    cols = ["signal_date", "execution_date", "label_available_date", "barrid", "benchmark_weight",
            "predicted_beta", "holding_return", *SIGNALS]
    pairs = ridge.pairs(K)
    daily = []
    for year in panel_years():
        p = read_panel(year, cols).filter(pl.col("execution_date").is_not_null() & pl.col("label_available_date").is_not_null())
        ok = pl.col("holding_return").is_finite().fill_null(False)
        # Benchmark return over names with an observed return; residual = r - beta * r_bench.
        bench = p.group_by("signal_date").agg(
            ((pl.when(ok).then(pl.col("benchmark_weight") * pl.col("holding_return")).otherwise(0)).sum()
             / pl.when(ok).then(pl.col("benchmark_weight")).otherwise(0).sum()).alias("bench"))
        p = p.join(bench, on="signal_date").with_columns(
            (pl.col("holding_return") - pl.col("predicted_beta") * pl.col("bench")).alias("y"))
        p = p.filter(pl.all_horizontal([pl.col(c).is_finite() for c in (*SIGNALS, "y")]).fill_null(False))
        x = [pl.col(s) for s in SIGNALS]
        agg = p.group_by("signal_date").agg(
            pl.col("execution_date").first(), pl.col("label_available_date").first(), pl.len().cast(pl.Float64).alias("m0"),
            *[c.sum().alias(f"sx{j}") for j, c in enumerate(x)], pl.col("y").sum().alias("sy"),
            *[(x[i] * x[j]).sum().alias(f"xx{i}{j}") for i, j in pairs],
            *[(c * pl.col("y")).sum().alias(f"xy{j}") for j, c in enumerate(x)])
        daily.append(agg)
        print("moments", year, agg.height, flush=True)
    daily = pl.concat(daily).sort("signal_date")
    valid = [valid_session(a, b, c, cal) for a, b, c in
             zip(daily["signal_date"], daily["execution_date"], daily["label_available_date"])]
    daily = daily.filter(pl.Series(valid))
    names = ["m0", *[f"sx{j}" for j in range(K)], "sy", *[f"xx{i}{j}" for i, j in pairs], *[f"xy{j}" for j in range(K)]]
    M = daily.select(names).to_numpy()
    labels = daily["label_available_date"].to_list()
    assert labels == sorted(labels), "label dates must be nondecreasing"
    targets = daily.filter(pl.col("execution_date") >= TRAIN_START)
    rows = []
    for h in HALF_LIVES:
        S = ridge.ew_prefix(M, h)
        for sd, ex in zip(targets["signal_date"], targets["execution_date"]):
            k = bisect.bisect_left(labels, ex)          # labels known strictly before execution
            assert k == 0 or labels[k - 1] < ex
            for pen in PENALTIES:
                c, m, s = ridge.fit(S[k], K, pen)
                rows.append(dict(signal_date=sd, execution_date=ex, half_life=h, penalty=pen, n_days=k,
                                 n_obs=float(S[k][0]), **{f"coef_{n}": v for n, v in zip(SIGNALS, c)},
                                 **{f"mean_{n}": v for n, v in zip(SIGNALS, m)},
                                 **{f"scale_{n}": v for n, v in zip(SIGNALS, s)}))
    pl.DataFrame(rows).write_parquet(OUT / "coefficients.parquet")
    daily.select("signal_date", "execution_date", "label_available_date", "m0").write_parquet(OUT / "training_days.parquet")
    print("COMPLETE coefs", len(rows), "fits", round(time.perf_counter() - tick, 1), "s", flush=True)


def coefficient_table():
    t = pl.read_parquet(OUT / "coefficients.parquet")
    out = {}
    for r in t.iter_rows(named=True):
        out[(r["signal_date"], r["half_life"], r["penalty"])] = (
            np.array([r[f"coef_{s}"] for s in SIGNALS]), np.array([r[f"mean_{s}"] for s in SIGNALS]),
            np.array([r[f"scale_{s}"] for s in SIGNALS]))
    return out


# ---------------------------------------------------------------- day inputs
def day_inputs(year, start, end, table=None):
    """Sequentially build data and risk for valid days with start <= execution <= end."""
    days, risk, cal = Days(), Risk(), calendar()
    built, skipped = [], []
    for lag in read_panel(year).partition_by("signal_date", maintain_order=True):
        sd, ex, rd = (lag[c][0] for c in ("signal_date", "execution_date", "label_available_date"))
        if ex is None or rd is None or not (start <= ex <= end):
            continue
        if not valid_session(sd, ex, rd, cal):
            skipped.append(dict(signal_date=sd, reason="nonconsecutive sessions")); continue
        if table is not None and (sd, *EQUAL_KEY) not in table:
            skipped.append(dict(signal_date=sd, reason="no ridge fit (no labeled returns for this date)")); continue
        try:
            d = days.build(lag)
            if len(d["ii"]) == 0:
                skipped.append(dict(signal_date=sd, reason="no stocks with lagged scores and risk")); continue
            d["risk"] = risk.day(sd, d["candidates"])
        except (KeyError, ValueError) as exc:
            skipped.append(dict(signal_date=sd, reason=str(exc))); continue
        built.append(d)
    print("year", year, "days", len(built), "skipped", len(skipped), flush=True)
    return built, skipped


def returns_of(d, w):
    total = d["b"].copy()
    total[d["ii"]] += w
    port, bench = float(total @ d["r"]), float(d["b"] @ d["r"])
    return port, bench, total


# ---------------------------------------------------------------- grid
def grid(year):
    tick = time.perf_counter()
    table = coefficient_table()
    built, skipped = day_inputs(year, TRAIN_START, TRAIN_END, table)

    def one(d):
        e, f, s = d["risk"]
        prob = Problem(e, f, s, d["b"][d["ii"]], d["beta"], long_only=False, cap=TE)
        out = []
        for h, p in GRID:
            c, m, sc = table[(d["signal_date"], h, p)]
            w, risk, _ = prob.solve(ridge.standardize(d["scores"], m, sc) @ c)
            port, bench, _ = returns_of(d, w)
            out.append(dict(execution_date=d["execution_date"], date=d["date"], half_life=h, penalty=p,
                            active_return=port - bench, predicted_te=risk))
        return out

    rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, r in enumerate(pool.map(one, built), 1):
            rows.extend(r)
            if i % 50 == 0:
                print("grid", year, i, "/", len(built), round(time.perf_counter() - tick), "s", flush=True)
    (OUT / "grid").mkdir(exist_ok=True)
    pl.DataFrame(rows).write_parquet(OUT / "grid" / f"grid_{year}.parquet")
    if skipped:
        pl.DataFrame(skipped).write_csv(OUT / "grid" / f"skipped_{year}.csv")
    print("COMPLETE grid", year, round(time.perf_counter() - tick), "s", flush=True)


def select():
    g = pl.concat([pl.read_parquet(f) for f in sorted((OUT / "grid").glob("grid_*.parquet"))])
    g = g.filter((pl.col("execution_date") >= TRAIN_START) & (pl.col("execution_date") <= TRAIN_END))
    summary = []
    for (h, p), x in g.partition_by("half_life", "penalty", as_dict=True).items():
        a = x["active_return"].to_numpy()
        summary.append(dict(half_life=h, penalty=p, n_days=len(a), annual_active_return=float(a.mean() * 252),
                            realized_te=float(a.std(ddof=1) * np.sqrt(252)), information_ratio=ir(a)))
    summary = pl.DataFrame(summary).sort("information_ratio", descending=True)
    counts = summary["n_days"].unique()
    assert len(counts) == 1, "every grid setting must cover identical days"
    best = summary.row(0, named=True)
    summary.write_csv(OUT / "grid_training_summary.csv")
    (OUT / "selection.json").write_text(json.dumps(dict(
        half_life=best["half_life"], penalty=best["penalty"], training_long_short_ir=best["information_ratio"],
        rule="Highest long-short active IR over execution dates 2005-01-01..2014-12-31; fixed for the test period",
        n_days=best["n_days"]), indent=2))
    print(summary.head(10), flush=True)
    print("SELECTED", best, flush=True)


# ---------------------------------------------------------------- tilts
def signal_weights(d, table, sel):
    """Return {method: (z, base weights)} for equal weight and the selected ridge."""
    _, m_eq, s_eq = table[(d["signal_date"], *EQUAL_KEY)]
    c, m_r, s_r = table[(d["signal_date"], sel["half_life"], sel["penalty"])]
    return {"equal": (ridge.standardize(d["scores"], m_eq, s_eq), np.ones(K)),
            "ridge": (ridge.standardize(d["scores"], m_r, s_r), c)}


def evaluate_tilts(d, table, sel):
    e, f, s = d["risk"]
    bi = d["b"][d["ii"]]
    alphas, weights_used = {}, []
    for method, (z, base) in signal_weights(d, table, sel).items():
        size, tilts = ridge.tilted_weights(base)
        alphas[(method, "base")] = z @ base
        weights_used.append(dict(execution_date=d["execution_date"], method=method, tilt="base", tilt_size=size,
                                 **{f"w_{n}": v for n, v in zip(SIGNALS, base)}))
        for name, w in zip(SIGNALS, tilts):
            alphas[(method, f"tilt_{name}")] = z @ w
            weights_used.append(dict(execution_date=d["execution_date"], method=method, tilt=f"tilt_{name}",
                                     tilt_size=size, **{f"w_{n}": v for n, v in zip(SIGNALS, w)}))
    solved = {}
    for lo in (False, True):
        prob = Problem(e, f, s, bi, d["beta"], long_only=lo, cap=TE)
        for key in ALPHAS:
            solved[(*key, lo)] = prob.solve(alphas[key]) + (prob,)
    rows, base_totals = [], {}
    for (method, tilt) in ALPHAS:
        for lo in (False, True):
            w, risk, fa, prob = solved[(method, tilt, lo)]
            w_ls, risk_ls, fa_ls, _ = solved[(method, tilt, False)]
            port, bench, total = returns_of(d, w)
            mandate = "long_only" if lo else "long_short"
            row = dict(execution_date=d["execution_date"], date=d["date"], method=method, tilt=tilt, mandate=mandate,
                       active_return=port - bench, portfolio_return=port, benchmark_return=bench, predicted_te=risk,
                       tc=(fa / risk) / (fa_ls / risk_ls), unresolved_returns=d["unresolved"])
            if tilt == "base":
                base_totals[(method, mandate)] = (d["ids"], total, port)
            else:
                wb = solved[(method, "base", lo)][0]
                dw = w - wb
                row.update(tilt_gross=float(np.abs(dw).sum()), tilt_risk=prob.risk(dw))
            rows.append(row)
    return rows, base_totals, weights_used


def tilts(year):
    tick = time.perf_counter()
    table = coefficient_table()
    sel = json.loads((OUT / "selection.json").read_text())
    built, skipped = day_inputs(year, TRAIN_START, date(2100, 1, 1), table)
    rows, used, prev = [], [], {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (d, (r, totals, w)) in enumerate(zip(built, pool.map(lambda d: evaluate_tilts(d, table, sel), built)), 1):
            # One-way turnover of base portfolios vs drifted prior holdings (first day of a year task: unknown).
            for key, (ids, total, port) in totals.items():
                new = dict(zip(ids, total))
                old = prev.get(key)
                t = (0.5 * sum(abs(new.get(n, 0) - old[0].get(n, 0)) for n in new.keys() | old[0].keys())
                     if old and old[1] == d["execution_date"] else None)
                prev[key] = (dict(zip(ids, total * (1 + d["r"]) / (1 + port))), d["date"])
                for row in r:
                    if row["tilt"] == "base" and (row["method"], row["mandate"]) == key:
                        row["turnover"] = t
            rows.extend(r); used.extend(w)
            if i % 50 == 0:
                print("tilts", year, i, "/", len(built), round(time.perf_counter() - tick), "s", flush=True)
    (OUT / "tilts").mkdir(exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(OUT / "tilts" / f"tilts_{year}.parquet")
    pl.DataFrame(used).write_parquet(OUT / "tilts" / f"signal_weights_{year}.parquet")
    if skipped:
        pl.DataFrame(skipped).write_csv(OUT / "tilts" / f"skipped_{year}.csv")
    print("COMPLETE tilts", year, round(time.perf_counter() - tick), "s", flush=True)


# ---------------------------------------------------------------- pilot
def pilot():
    """Checks before the full run. Uses grid-free inputs (the 252/0.5 ridge as a stand-in)."""
    import sf_quant.data as sfd
    from sf_quant.optimizer import active_mve_optimizer, ZeroInvestment, ZeroBeta, LongOnly
    print("panel years", panel_years(), flush=True)
    table = coefficient_table()
    sel = dict(half_life=252, penalty=0.5)
    for year, start in ((2005, TRAIN_START), (2015, TEST_START), (panel_years()[-1], date(panel_years()[-1], 1, 1))):
        built, skipped = day_inputs(year, start, date(2100, 1, 1))
        d = built[0]
        print("PILOT day", d["execution_date"], "stocks", len(d["ids"]), "active", len(d["ii"]),
              "unresolved returns", d["unresolved"], "skipped in year", len(skipped), flush=True)
        e, f, s = d["risk"]
        ee, ff, ss = sfd.construct_factor_model_components(d["signal_date"], d["candidates"]["barrid"].to_list())
        for a, b in ((e, ee), (f, ff), (s, ss)):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        print("  PASS risk inputs match sf-quant", flush=True)
        t0 = time.perf_counter()
        rows, _, _ = evaluate_tilts(d, table, sel)
        print("  16 solves in", round(time.perf_counter() - t0, 2), "s", flush=True)
        z, base = signal_weights(d, table, sel)["equal"]
        alpha = z @ base
        bi = d["b"][d["ii"]]
        warm = Problem(e, f, s, bi, d["beta"], long_only=True, cap=TE)
        _, tilts = ridge.tilted_weights(base)
        w_tilt = warm.solve(z @ tilts[0])[0]
        w_warm = warm.solve(alpha)[0]                       # same solver after another solve
        w_cold = Problem(e, f, s, bi, d["beta"], long_only=True, cap=TE).solve(alpha)[0]
        noise, signal = np.abs(w_warm - w_cold).sum(), np.abs(w_tilt - w_warm).sum()
        print(f"  tilt |dh|_1={signal:.3e}  solver noise |dh|_1={noise:.3e}  ratio={noise / signal:.2e}", flush=True)
        assert noise < 0.01 * signal, "solver noise too large relative to the tilt"
        ref = active_mve_optimizer(ids=d["candidates"]["barrid"].to_list(), alphas=alpha / np.abs(alpha).max(),
                                   factor_exposures=e, factor_covariance=f, specific_risk=s,
                                   constraints=[ZeroInvestment(), ZeroBeta(), LongOnly()], benchmark_weights=bi,
                                   target_active_risk=TE, betas=d["beta"])["active_weight"].to_numpy()
        a = alpha / np.abs(alpha).max()
        gap = abs(float((ref - w_cold) @ a)) / abs(float(w_cold @ a))
        print(f"  sf-quant optimizer objective gap {gap:.2e}", flush=True)
        assert gap < 1e-3
        for r in rows:
            if r["mandate"] == "long_only":
                print("   ", r["method"], r["tilt"], "TC", round(r["tc"], 4), "tilt gross", r.get("tilt_gross"), flush=True)
    print("PILOT PASSED", flush=True)


# ---------------------------------------------------------------- report
def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = pl.concat([pl.read_parquet(f) for f in sorted((OUT / "tilts").glob("tilts_*.parquet"))], how="diagonal")
    t = t.with_columns(pl.when(pl.col("execution_date") <= TRAIN_END).then(pl.lit("train_2005_2014"))
                       .otherwise(pl.lit("test_2015_on")).alias("period"))
    assert not t.select("execution_date", "method", "tilt", "mandate").is_duplicated().any()
    sel = json.loads((OUT / "selection.json").read_text())
    base_rows, tilt_rows = [], []
    for period in ("train_2005_2014", "test_2015_on"):
        for method in ("equal", "ridge"):
            for mandate in ("long_short", "long_only"):
                x = t.filter((pl.col("period") == period) & (pl.col("method") == method) & (pl.col("mandate") == mandate))
                base = x.filter(pl.col("tilt") == "base").sort("execution_date")
                a = base["active_return"].to_numpy()
                tv = base["turnover"].drop_nulls().to_numpy()
                base_rows.append(dict(period=period, method=method, mandate=mandate, n_days=len(a),
                                      start=str(base["date"].min()), end=str(base["date"].max()),
                                      annual_active_return=float(a.mean() * 252),
                                      realized_te=float(a.std(ddof=1) * np.sqrt(252)), information_ratio=ir(a),
                                      mean_predicted_te=float(base["predicted_te"].mean()),
                                      mean_tc=float(base["tc"].mean()), mean_daily_turnover=float(tv.mean()),
                                      annual_turnover=float(tv.mean() * 252)))
                for sig in SIGNALS:
                    tl = x.filter(pl.col("tilt") == f"tilt_{sig}").sort("execution_date")
                    assert tl["execution_date"].to_list() == base["execution_date"].to_list()
                    b, at = a, tl["active_return"].to_numpy()
                    dlt = at - b
                    tilt_rows.append(dict(
                        period=period, method=method, mandate=mandate, signal=sig, n_days=len(dlt),
                        tilt_annual_return_bp=float(dlt.mean() * 252 * 1e4),
                        tilt_annual_vol_bp=float(dlt.std(ddof=1) * np.sqrt(252) * 1e4),
                        tilt_ir=ir(dlt), tilt_t_stat=ir(dlt) * np.sqrt(len(dlt) / 252),
                        corr_with_base=float(np.corrcoef(dlt, b)[0, 1]),
                        base_ir=ir(b), tilted_ir=ir(at), delta_ir=ir(at) - ir(b),
                        mean_delta_tc=float((tl["tc"].to_numpy() - base["tc"].to_numpy()).mean()),
                        mean_tilt_gross=float(tl["tilt_gross"].mean()),
                        mean_tilt_predicted_risk_bp=float(tl["tilt_risk"].mean() * 1e4)))
    base_df, tilt_df = pl.DataFrame(base_rows), pl.DataFrame(tilt_rows)
    base_df.write_csv(OUT / "base_portfolios.csv")
    tilt_df.write_csv(OUT / "marginal_tilts.csv")
    # Constraint effect: same tilt, long-short vs long-only.
    ls = tilt_df.filter(pl.col("mandate") == "long_short").select("period", "method", "signal",
         pl.col("delta_ir").alias("delta_ir_long_short"), pl.col("tilt_annual_return_bp").alias("tilt_bp_long_short"))
    lo = tilt_df.filter(pl.col("mandate") == "long_only").select("period", "method", "signal",
         pl.col("delta_ir").alias("delta_ir_long_only"), pl.col("tilt_annual_return_bp").alias("tilt_bp_long_only"),
         pl.col("mean_delta_tc").alias("delta_tc_long_only"))
    constraint = ls.join(lo, on=["period", "method", "signal"]).with_columns(
        (pl.col("delta_ir_long_only") - pl.col("delta_ir_long_short")).alias("long_only_minus_long_short_delta_ir"),
        (pl.col("tilt_bp_long_only") / pl.col("tilt_bp_long_short")).alias("share_of_tilt_return_kept_long_only"))
    constraint.write_csv(OUT / "constraint_effect.csv")
    t.write_parquet(OUT / "daily_results.parquet")

    figs = OUT / "figures"; figs.mkdir(exist_ok=True)
    split = np.datetime64(TEST_START)
    # 1. Training grid IR heatmap.
    g = pl.read_csv(OUT / "grid_training_summary.csv")
    H = np.array([[g.filter((pl.col("half_life") == h) & (pl.col("penalty") == p))["information_ratio"][0]
                   for p in PENALTIES] for h in HALF_LIVES])
    fig, ax = plt.subplots(figsize=(7, 4)); im = ax.imshow(H, cmap="viridis")
    ax.set_xticks(range(len(PENALTIES)), [str(p) for p in PENALTIES]); ax.set_yticks(range(len(HALF_LIVES)), HALF_LIVES)
    for i in range(len(HALF_LIVES)):
        for j in range(len(PENALTIES)):
            ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set(xlabel="Ridge penalty", ylabel="Half-life (sessions)",
           title=f"Training long-short IR, 2005-2014 (selected {sel['half_life']}/{sel['penalty']})")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(figs / "grid_training_ir.png", dpi=200); plt.close(fig)
    # 2. Selected ridge coefficients, as shares of sum |coef|.
    c = pl.read_parquet(OUT / "coefficients.parquet").filter(
        (pl.col("half_life") == sel["half_life"]) & (pl.col("penalty") == sel["penalty"])).sort("execution_date")
    C = c.select([f"coef_{s}" for s in SIGNALS]).to_numpy()
    fig, ax = plt.subplots(figsize=(10, 4))
    for j, s in enumerate(SIGNALS):
        ax.plot(c["execution_date"], C[:, j] / np.abs(C).sum(axis=1), label=s, lw=1)
    ax.axhline(1 / 3, color="grey", ls=":", lw=.8, label="equal weight (1/3)")
    ax.axvline(split, color="k", ls="--", lw=.8)
    ax.set(title=f"Ridge {sel['half_life']}/{sel['penalty']} signal weights (share of sum |coef|)", ylabel="Share")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figs / "ridge_signal_weights.png", dpi=200); plt.close(fig)
    # 3. Base portfolios: cumulative active log return.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, mandate in zip(axes, ("long_short", "long_only")):
        for method in ("equal", "ridge"):
            b = t.filter((pl.col("tilt") == "base") & (pl.col("method") == method) & (pl.col("mandate") == mandate)).sort("date")
            path = np.cumsum(np.log1p(b["portfolio_return"].to_numpy()) - np.log1p(b["benchmark_return"].to_numpy()))
            ax.plot(b["date"], path, lw=1, label=method)
        ax.axvline(split, color="k", ls="--", lw=.8); ax.set(title=mandate.replace("_", "-"), ylabel="Cumulative active log return")
        ax.legend()
    fig.suptitle("Base portfolios (dashed line: start of test period)"); fig.tight_layout()
    fig.savefig(figs / "base_cumulative_active.png", dpi=200); plt.close(fig)
    # 4. Marginal delta-IR of each tilt.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey="row")
    for row, method in enumerate(("equal", "ridge")):
        for col, period in enumerate(("train_2005_2014", "test_2015_on")):
            ax = axes[row, col]; x = np.arange(K)
            for k, mandate in enumerate(("long_short", "long_only")):
                v = [tilt_df.filter((pl.col("method") == method) & (pl.col("period") == period) & (pl.col("mandate") == mandate)
                                    & (pl.col("signal") == s))["delta_ir"][0] for s in SIGNALS]
                ax.bar(x + (k - .5) * .38, v, .38, label=mandate.replace("_", "-"))
            ax.axhline(0, color="k", lw=.6); ax.set_xticks(x, SIGNALS)
            ax.set_title(f"{method}, {period}"); ax.set_ylabel("Change in IR from 1% tilt"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "tilt_delta_ir.png", dpi=200); plt.close(fig)
    # 5. Cumulative tilt returns.
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for row, method in enumerate(("equal", "ridge")):
        for col, mandate in enumerate(("long_short", "long_only")):
            ax = axes[row, col]
            x = t.filter((pl.col("method") == method) & (pl.col("mandate") == mandate))
            b = x.filter(pl.col("tilt") == "base").sort("execution_date")["active_return"].to_numpy()
            for s in SIGNALS:
                tl = x.filter(pl.col("tilt") == f"tilt_{s}").sort("execution_date")
                ax.plot(tl["date"], np.cumsum(tl["active_return"].to_numpy() - b) * 1e4, lw=1, label=s)
            ax.axvline(split, color="k", ls="--", lw=.8); ax.axhline(0, color="k", lw=.5)
            ax.set(title=f"{method}, {mandate.replace('_', '-')}", ylabel="Cumulative tilt return (bp)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "tilt_cumulative.png", dpi=200); plt.close(fig)
    # 6. Delta-TC (long-only).
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(K); combos = [(m, p) for m in ("equal", "ridge") for p in ("train_2005_2014", "test_2015_on")]
    for k, (m, p) in enumerate(combos):
        v = [tilt_df.filter((pl.col("method") == m) & (pl.col("period") == p) & (pl.col("mandate") == "long_only")
                            & (pl.col("signal") == s))["mean_delta_tc"][0] for s in SIGNALS]
        ax.bar(x + (k - 1.5) * .2, v, .2, label=f"{m}, {p}")
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(x, SIGNALS)
    ax.set(title="Change in long-only transfer coefficient from 1% tilt", ylabel="Mean delta TC"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "tilt_delta_tc.png", dpi=200); plt.close(fig)
    (OUT / "metadata.json").write_text(json.dumps(dict(
        signals=SIGNALS, te_cap=TE, tilt_fraction=TILT, selection=sel, grid=GRID,
        equal_standardization_half_life=EQUAL_STANDARDIZATION_HALF_LIFE,
        periods=dict(warmup="labels from 2000", train="executions 2005-2014", test="executions 2015 onward"),
        target="next-day market-beta residual return (r - beta * benchmark return)",
        constraints="zero active investment, zero active beta, predicted TE <= 2.5%; long-only adds benchmark+active >= 0",
        costs="none", missing_returns="CRSP recovery, else 0%", gaps="days without consecutive sessions or risk data skipped"),
        indent=2, default=str))
    print(base_df); print(tilt_df.select("period", "method", "mandate", "signal", "tilt_annual_return_bp", "delta_ir", "mean_delta_tc"))
    print("COMPLETE report", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("grid", "tilts"):
        {"grid": grid, "tilts": tilts}[stage](int(sys.argv[2]))
    else:
        {"coefs": coefs, "pilot": pilot, "select": select, "report": report}[stage]()
