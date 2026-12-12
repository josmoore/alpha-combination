"""Checks and summary tables/charts for the 1 Dec 2026 research round (runs on Fulton)."""
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

import adaptive as A
from config import CORE, END, ETAS, FREQS, OUT, PORT_START_REG, BASE_SETS, SETS, SPLITS, STRATEGIES, TE

PERIODS = [("2005-2025", date(2005, 1, 1), END), ("2010-2025", date(2010, 1, 1), END),
           ("2015-2025", date(2015, 1, 1), END), ("2020-2025", date(2020, 1, 1), END),
           ("2005-2009", date(2005, 1, 1), date(2009, 12, 31)), ("2010-2014", date(2010, 1, 1), date(2014, 12, 31)),
           ("2015-2019", date(2015, 1, 1), date(2019, 12, 31)), ("2000-2025", date(2000, 1, 1), END)]


def nw_t(x, lags=5):
    x = np.asarray(x, float); n = len(x)
    if n < 10:
        return float("nan")
    z = x - x.mean()
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return float(x.mean() / math.sqrt(v / n)) if v > 0 else float("nan")


def load(name):
    p = OUT / "strategies" / name / "daily.parquet"
    return pl.read_parquet(p).sort("signal_date") if p.exists() else None


def perf(d, lo, hi):
    d = d.filter((pl.col("signal_date") >= lo) & (pl.col("signal_date") <= hi))
    if d.height < 40:
        return None
    a = d["active_return"].to_numpy()
    rel = np.cumsum(np.log1p(d["portfolio_return"].to_numpy()) - np.log1p(d["benchmark_return"].to_numpy()))
    m = d.with_columns(pl.col("signal_date").dt.strftime("%Y-%m").alias("ym")).group_by("ym").agg(
        ((pl.col("portfolio_return") + 1).log().sum().exp() - (pl.col("benchmark_return") + 1).log().sum().exp()).alias("am"))
    am = m["am"].to_numpy()
    tv = d["turnover"].drop_nulls().to_numpy()
    years = d.height / 252
    return dict(days=d.height, annual_active_return=float(a.mean() * 252), realized_te=float(a.std(ddof=1) * math.sqrt(252)),
                ir_daily=float(math.sqrt(252) * a.mean() / a.std(ddof=1)),
                ir_monthly=float(math.sqrt(12) * am.mean() / am.std(ddof=1)) if len(am) > 3 else None,
                annual_turnover=float(tv.sum() / years), max_rel_drawdown=float(np.expm1(rel - np.maximum.accumulate(rel)).min()),
                mean_predicted_te=float(d["predicted_te"].drop_nulls().mean()))


# =================================================================== checks
def checks():
    res = {}
    fits = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok"))
    late = fits.filter(pl.col("newest_label").str.to_date() > pl.col("signal_date"))
    assert late.height == 0, f"{late.height} fits use labels realized after their decision date"
    res["fits_no_lookahead"] = fits.height
    setup = json.loads((OUT / "regression_setup.json").read_text())
    res["ridge_norm_ratio"] = {k: v["norm_ratio"] for k, v in setup.items()}
    for i, st in enumerate(STRATEGIES):
        d = load(st["name"])
        if d is None:
            res[st["name"]] = "missing"; continue
        r = {"days": d.height}
        reb = d.filter(pl.col("rebalance"))
        assert reb["predicted_te"].max() <= TE + 1e-6
        r["rebalances"] = reb.height
        names = list(SETS[st["set"]])
        if st["freq"] == "monthly":
            # rebalances only on month-end sessions (or the next available session)
            months = reb.with_columns(pl.col("signal_date").dt.strftime("%Y-%m").alias("ym"))["ym"]
            r["max_rebalances_in_a_month"] = int(months.value_counts()["count"].max())
        if st["kind"] == "eq":
            assert all((reb[f"c_{s}"] == 1).all() for s in names)
        if st["kind"] == "reg":
            f = fits.filter((pl.col("freq") == st["freq"]) & (pl.col("window") == st["window"]) & (pl.col("method") == st["method"]))
            j = reb.join(f.select(pl.col("signal_date").alias("fit_date"), *[pl.col(f"b_{s}").alias(f"fb_{s}") for s in CORE]),
                         on="fit_date", how="left")
            for s in CORE:
                assert np.allclose(j[f"c_{s}"].to_numpy(), j[f"fb_{s}"].to_numpy()), "coefficients differ from fits"
            assert (j["fit_date"] <= j["signal_date"]).all()
        if st["kind"] == "amrw":
            rows = reb.to_dicts()
            for k, row in enumerate(rows):
                if k == 0:
                    continue
                cp = np.array([row[f"c_prev_{s}"] for s in names]); gu = np.array([row[f"g_used_{s}"] for s in names])
                cn = np.array([row[f"c_{s}"] for s in names])
                assert np.array_equal(cp, np.array([rows[k - 1][f"c_{s}"] for s in names])), "state not carried"
                np.testing.assert_allclose(cn, np.maximum(0, cp + st["eta"] * gu), atol=1e-14, rtol=0)
                if row["score_available_used"] is not None:
                    assert row["score_available_used"] <= row["signal_date"], "score used before realized"
                    src = rows[row["score_index"]]
                    assert np.array_equal(gu, np.array([src[f"g_{s}"] for s in names])), "used score differs"
            used = [r_["score_index"] for r_ in rows if r_.get("score_index") is not None]
            assert len(used) == len(set(used)), "a score was reused"
            lag = [k - r_["score_index"] for k, r_ in enumerate(rows) if r_.get("score_index") is not None]
            r["score_lag_decisions"] = dict(pl.Series(lag).value_counts().sort("count", descending=True).head(3).iter_rows())
        res[st["name"]] = r
    # equal-alpha daily core3 vs the 30 Nov constant run (independent code path)
    old = Path.home() / "q-bot/adaptive-combination-20261130/results/strategies/constant/daily.parquet"
    new = load("eq_core3_daily")
    if old.exists() and new is not None:
        o = pl.read_parquet(old).select("signal_date", pl.col("active_return").alias("old"))
        j = new.select("signal_date", "active_return").join(o, on="signal_date")
        res["eq_core3_daily_vs_30nov_constant"] = dict(shared_days=j.height,
                                                       corr=float(np.corrcoef(j["active_return"], j["old"])[0, 1]),
                                                       annual_new=float(j["active_return"].mean() * 252),
                                                       annual_old=float(j["old"].mean() * 252))
    (OUT / "checks.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=1, default=str)[:4000])


# =================================================================== report
def report():
    dest = OUT / "report"; dest.mkdir(exist_ok=True)
    # 1. performance of every strategy over standard periods
    rows = []
    for st in STRATEGIES:
        d = load(st["name"])
        if d is None:
            continue
        for pname, lo, hi in PERIODS:
            p = perf(d, lo, hi)
            if p:
                rows.append(dict(strategy=st["name"], kind=st["kind"], freq=st["freq"], set=st["set"],
                                 method=st.get("method"), window=st.get("window"), eta=st.get("eta"), period=pname, **p))
    P = pl.DataFrame(rows, infer_schema_length=None)
    P.write_csv(dest / "performance.csv")

    # 2. regression prediction quality
    m = pl.read_parquet(OUT / "prediction_daily_metrics.parquet")
    pr = []
    for (freq, window, method), g in m.group_by("freq", "window", "method"):
        for pname, lo, hi in PERIODS[:7]:
            h = g.filter((pl.col("signal_date") >= lo) & (pl.col("signal_date") <= hi))
            if h.height < 10:
                continue
            row = dict(freq=freq, window=window, method=method, period=pname, dates=h.height,
                       mean_rank_ic=float(h["ic_rank"].mean()), rank_ic_t_nw=nw_t(h["ic_rank"].to_numpy(), 5 if freq == "daily" else 2),
                       share_rank_ic_positive=float((h["ic_rank"] > 0).mean()), mean_ic=float(h["ic"].mean()))
            if method != "sum":
                row.update(oos_r2_vs_zero=float(1 - h["sse"].sum() / h["sum_y2"].sum()),
                           oos_r2_cross_section=float(1 - h["sse_cs"].sum() / h["sum_yc2"].sum()),
                           hit_rate=float(h["hit"].mean()), hit_rate_cross_section=float(h["hit_cs"].mean()))
            pr.append(row)
    pl.DataFrame(pr, infer_schema_length=None).sort("freq", "period", "window", "method").write_csv(dest / "prediction_quality.csv")

    # 3. coefficient summaries
    f = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok") & (pl.col("signal_date") >= PORT_START_REG))
    cs = []
    for (freq, window, method), g in f.group_by("freq", "window", "method"):
        for pname, lo, hi in PERIODS[:7]:
            h = g.filter((pl.col("signal_date") >= lo) & (pl.col("signal_date") <= hi))
            if h.height:
                cs.append(dict(freq=freq, window=window, method=method, period=pname,
                               **{f"mean_b_{s}": float(h[f"b_{s}"].mean()) for s in CORE},
                               **{f"share_negative_{s}": float((h[f"b_{s}"] < 0).mean()) for s in CORE},
                               **{f"mean_bz_{s}": float(h[f"bz_{s}"].mean()) for s in CORE}))
    pl.DataFrame(cs).sort("freq", "period", "window", "method").write_csv(dest / "coefficients_summary.csv")

    # 4. AMRW walk-forward selection
    sel = []
    for freq in FREQS:
        for s in BASE_SETS:
            eq = load(f"eq_{s}_{freq}")
            for split, label in SPLITS:
                cand = []
                for e in ETAS:
                    d = load(f"amrw_{s}_{freq}_eta{e:g}")
                    if d is None:
                        continue
                    tr = perf(d, date(2000, 1, 1), date(split.year - 1, 12, 31))
                    te = perf(d, split, END)
                    cand.append((e, tr, te))
                if not cand:
                    continue
                best = max(cand, key=lambda x: x[1]["ir_daily"])
                eq_te = perf(eq, split, END) if eq is not None else None
                diff = None
                if eq is not None:
                    a = load(f"amrw_{s}_{freq}_eta{best[0]:g}").filter(pl.col("signal_date") >= split).select("signal_date", "active_return")
                    b = eq.filter(pl.col("signal_date") >= split).select("signal_date", pl.col("active_return").alias("eq"))
                    j = a.join(b, on="signal_date"); x = (j["active_return"] - j["eq"]).to_numpy()
                    diff = dict(diff_annual=float(x.mean() * 252), diff_t_nw=nw_t(x))
                sel.append(dict(freq=freq, set=s, split=label, chosen_eta=best[0], at_grid_edge=best[0] in (min(ETAS), max(ETAS)),
                                **{f"train_ir_eta{e:g}": tr["ir_daily"] for e, tr, _ in cand},
                                **{f"test_ir_eta{e:g}": te["ir_daily"] for e, _, te in cand},
                                **{f"test_{k}": v for k, v in best[2].items()},
                                **({f"eq_test_{k}": v for k, v in eq_te.items()} if eq_te else {}), **(diff or {})))
    pl.DataFrame(sel, infer_schema_length=None).write_csv(dest / "amrw_walk_forward.csv")

    # 5. eta scale check: how far coefficients move per year, daily vs monthly (training years 2000-2009)
    ec = []
    for s in BASE_SETS:
        for e in ETAS:
            for freq in FREQS:
                d = load(f"amrw_{s}_{freq}_eta{e:g}")
                if d is None:
                    continue
                reb = d.filter(pl.col("rebalance") & (pl.col("signal_date") < date(2010, 1, 1)))
                cmat = reb.select([f"c_{x}" for x in SETS[s]]).to_numpy()
                yr = reb["signal_date"].dt.year().to_numpy()
                moves = [np.abs(cmat[yr == y][-1] - cmat[yr == y][0]).sum() for y in np.unique(yr) if (yr == y).sum() > 2]
                path = [np.abs(np.diff(cmat[yr == y], axis=0)).sum() for y in np.unique(yr) if (yr == y).sum() > 2]
                ec.append(dict(set=s, eta=e, freq=freq, mean_abs_net_move_per_year=float(np.mean(moves)),
                               mean_abs_path_per_year=float(np.mean(path)), share_coefs_at_zero=float((cmat == 0).mean())))
    pl.DataFrame(ec).write_csv(dest / "eta_scale_check.csv")
    charts(dest)
    print("report written to", dest, flush=True)


def charts(dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = pl.read_parquet(OUT / "prediction_daily_metrics.parquet")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, freq in zip(axes, ("daily", "monthly")):
        for (w, meth), g in sorted(m.filter(pl.col("freq") == freq).group_by("window", "method"), key=lambda x: str(x[0])):
            g = g.sort("signal_date")
            win = 252 if freq == "daily" else 12
            ax.plot(g["signal_date"], g["ic_rank"].rolling_mean(win), lw=1.2, label=f"{w} {meth}",
                    ls="--" if meth == "ridge" else "-", color="k" if w == "equal_alpha" else None)
        ax.axhline(0, color="#999", lw=.7); ax.set_title(f"Rolling 1-year mean rank IC ({freq} predictions)", loc="left")
        ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(dest / "rolling_rank_ic.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, freq in zip(axes, ("daily", "monthly")):
        for st in STRATEGIES:
            if st["freq"] != freq or st["kind"] == "amrw" or (st["kind"] == "eq" and st["set"] != "core3"):
                continue
            d = load(st["name"])
            if d is None:
                continue
            d = d.filter(pl.col("signal_date") >= PORT_START_REG)
            ax.plot(d["signal_date"], d["active_return"].cum_sum() * 100, lw=1.4 if st["kind"] == "eq" else 1,
                    color="k" if st["kind"] == "eq" else None, ls="--" if st.get("method") == "ridge" else "-",
                    label=st["name"].replace(f"_{freq}", ""))
        ax.axhline(0, color="#999", lw=.7); ax.set_title(f"Cumulative active return, regression portfolios ({freq})", loc="left")
        ax.legend(fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(dest / "regression_cumulative.png", dpi=180); plt.close(fig)
