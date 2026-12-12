"""Side-by-side comparison: marginal-performance method (this folder) vs Codex's ridge/TC method.

Runs on Fulton after both runs finish. Reads:
  results/strategies/*/daily.parquet, results/selection.json            (this run)
  ~/q-bot/adaptive-tc-25-quick-20261130/results/selected_adaptive_daily.parquet,
  constant_daily.parquet, selection_results.csv                          (Codex run)
Writes results/compare/*.csv and *.png. Gross results throughout (no cost model).
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from config import OUT, SIGNALS, TEST_START

CODEX = Path.home() / "q-bot/adaptive-tc-25-quick-20261130/results"
DEST = OUT / "compare"


def nw_t(x, lags=5):
    x = np.asarray(x, dtype=float); n = len(x); m = x.mean(); z = x - m
    v = z @ z / n + 2 * sum((1 - l / (lags + 1)) * (z[l:] @ z[:-l]) / n for l in range(1, lags + 1))
    return float(m / np.sqrt(v / n)) if v > 0 else float("nan")


def frame(d, name):
    cols = d.columns
    bench = pl.col("benchmark_return") if "benchmark_return" in cols else (pl.col("portfolio_return") - pl.col("active_return"))
    keep = [pl.col("execution_date"), pl.col("date"), pl.col("active_return"), pl.col("portfolio_return"),
            bench.alias("benchmark_return")]
    keep.append(pl.col("turnover") if "turnover" in cols else pl.lit(None, dtype=pl.Float64).alias("turnover"))
    return d.select(keep).with_columns(pl.lit(name).alias("strategy")).sort("execution_date")


def stats(d):
    a = d["active_return"].to_numpy(); tv = d["turnover"].drop_nulls().to_numpy()
    rel = np.cumsum(np.log1p(d["portfolio_return"].to_numpy()) - np.log1p(d["benchmark_return"].to_numpy()))
    return dict(days=len(a), start=str(d["date"].min()), end=str(d["date"].max()),
                annual_active_return=float(a.mean() * 252), realized_te=float(a.std(ddof=1) * np.sqrt(252)),
                information_ratio=float(np.sqrt(252) * a.mean() / a.std(ddof=1)),
                annual_turnover=float(tv.mean() * 252) if len(tv) else None,
                max_relative_drawdown=float(np.expm1(rel - np.maximum.accumulate(rel)).min()))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DEST.mkdir(parents=True, exist_ok=True)
    sel = json.loads((OUT / "selection.json").read_text())
    mine = {k: pl.read_parquet(OUT / "strategies" / sel[k] / "daily.parquet") for k in ("selected_v1", "selected_v2")}
    const_mine = pl.read_parquet(OUT / "strategies" / "constant" / "daily.parquet")
    codex_sel = pl.read_parquet(CODEX / "selected_adaptive_daily.parquet")
    codex_const = pl.read_parquet(CODEX / "constant_daily.parquet")
    codex_choice = pl.read_csv(CODEX / "selection_results.csv")
    k = codex_sel["kappa"][0] if "kappa" in codex_sel.columns else None
    nu = codex_sel["nu"][0] if "nu" in codex_sel.columns else None
    # Optional: best kappa>0 candidate (index 1), training history + test continuation.
    kp = sorted((CODEX / "test_kappa_1").glob("daily_1_*.parquet"))
    kappa_pos = None
    if kp:
        train1 = [p for p in sorted((CODEX / "train").glob("daily_1_*.parquet"))]
        kappa_pos = pl.concat([pl.read_parquet(p) for p in train1 + kp], how="vertical_relaxed").sort("execution_date")
    names = {"v1": f"Marginal-performance V1 ({sel['selected_v1']})", "v2": f"Marginal-performance V2 ({sel['selected_v2']})",
             "tc": f"Ridge/TC (kappa={k:g}, nu={nu:g})", "const": "Constant [1,1,1]"}
    S = {"v1": frame(mine["selected_v1"], names["v1"]), "v2": frame(mine["selected_v2"], names["v2"]),
         "tc": frame(codex_sel, names["tc"]), "const": frame(const_mine, names["const"])}
    if kappa_pos is not None:
        names["tcpos"] = "Ridge/TC (kappa=1, nu=0.5; best kappa>0 in training)"
        names["tc"] = names["tc"] + " [kappa=0]"
        S["tcpos"] = frame(kappa_pos, names["tcpos"])

    # 1. Cross-check: the two independently coded constant strategies on shared dates.
    j = frame(const_mine, "mine").join(frame(codex_const, "codex"), on="execution_date", suffix="_codex")
    diff = (j["active_return"] - j["active_return_codex"]).abs()
    check = dict(shared_days=j.height, max_abs_daily_diff=float(diff.max()), mean_abs_daily_diff=float(diff.mean()),
                 correlation=float(np.corrcoef(j["active_return"], j["active_return_codex"])[0, 1]),
                 annual_return_mine=float(j["active_return"].mean() * 252),
                 annual_return_codex=float(j["active_return_codex"].mean() * 252))
    (DEST / "constant_crosscheck.json").write_text(json.dumps(check, indent=2))

    # 2. Test-period statistics on identical dates.
    test = {key: s.filter(pl.col("execution_date") >= TEST_START) for key, s in S.items()}
    dates = set(test["const"]["execution_date"].to_list())
    for key in test:
        dates &= set(test[key]["execution_date"].to_list())
    test = {key: s.filter(pl.col("execution_date").is_in(sorted(dates))) for key, s in test.items()}
    rows = []
    c = test["const"]["active_return"].to_numpy()
    for key, s in test.items():
        a = s["active_return"].to_numpy()
        rows.append(dict(strategy=names[key], **stats(s),
                         diff_vs_constant_annual=float((a - c).mean() * 252),
                         diff_vs_constant_nw_t=nw_t(a - c) if key != "const" else None, results="gross"))
    pl.DataFrame(rows).write_csv(DEST / "test_period_comparison.csv")

    # 3. Cumulative active log return, test period only (all start at 0 on 2015-07-01).
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for key in [k for k in ("v1", "v2", "tc", "tcpos", "const") if k in test]:
        s = test[key]
        ax.plot(s["date"], np.cumsum(np.log1p(s["portfolio_return"].to_numpy()) - np.log1p(s["benchmark_return"].to_numpy())),
                lw=1.4 if key != "const" else 1.1, ls="-" if key != "const" else "--", label=names[key])
    ax.axhline(0, color="k", lw=.5)
    ax.set(title=f"Test period (parameters frozen): cumulative active log return, gross, {min(dates)} to {max(dates)}",
           ylabel="Cumulative active log return")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(DEST / "test_period_cumulative.png", dpi=200); plt.close(fig)

    # 4. Full history from 2010 (common start), selection period shaded as in sample.
    fig, ax = plt.subplots(figsize=(11, 4.8))
    start = date(2010, 1, 1)
    for key in [k for k in ("v1", "v2", "tc", "tcpos", "const") if k in S]:
        s = S[key].filter(pl.col("execution_date") >= start)
        ax.plot(s["date"], np.cumsum(np.log1p(s["portfolio_return"].to_numpy()) - np.log1p(s["benchmark_return"].to_numpy())),
                lw=1.2, ls="-" if key != "const" else "--", label=names[key])
    ax.axvline(np.datetime64(TEST_START), color="k", ls="--", lw=.8)
    ax.axvspan(np.datetime64(start), np.datetime64(TEST_START), color="grey", alpha=.08)
    ax.text(np.datetime64("2010-03-01"), ax.get_ylim()[1] * .9, "in sample (parameter selection)", fontsize=8)
    ax.text(np.datetime64("2015-09-01"), ax.get_ylim()[1] * .9, "test", fontsize=8)
    ax.set(title="Cumulative active log return from 2010, gross", ylabel="Cumulative active log return")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(DEST / "cumulative_from_2010.png", dpi=200); plt.close(fig)

    # 5. Codex selection results (4 candidates) as a bar chart.
    fig, ax = plt.subplots(figsize=(6, 3.6))
    lab = [f"k={a:g}, nu={b:g}" for a, b in zip(codex_choice["kappa"], codex_choice["nu"])]
    ax.bar(lab, codex_choice["information_ratio"]); ax.axhline(0, color="k", lw=.5)
    ax.set(title="Ridge/TC selection IR, 2010 to 2015-06-30 (gross)", ylabel="Active IR")
    fig.tight_layout(); fig.savefig(DEST / "ridge_tc_selection_ir.png", dpi=200); plt.close(fig)

    # 6. Coefficients of the selected strategies (unnormalized), from 2010.
    panels = [("v1", mine["selected_v1"]), ("v2", mine["selected_v2"]), ("tc", codex_sel)]
    if kappa_pos is not None:
        panels.append(("tcpos", kappa_pos))
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.7 * len(panels)), sharex=True)
    for ax, (key, d) in zip(axes, panels):
        d = d.filter(pl.col("execution_date") >= start).sort("execution_date")
        for s in SIGNALS:
            ax.plot(d["execution_date"], d[f"c_{s}"], lw=.9, label=s)
        ax.axvline(np.datetime64(TEST_START), color="k", ls="--", lw=.8); ax.set_title(names[key], fontsize=9)
        ax.legend(fontsize=7)
    axes[1].set_ylabel("Coefficient on sf-quant alpha")
    fig.tight_layout(); fig.savefig(DEST / "selected_coefficients_compared.png", dpi=200); plt.close(fig)
    print(json.dumps(check, indent=1)); print(pl.DataFrame(rows)); print("COMPLETE compare", flush=True)


if __name__ == "__main__":
    main()
