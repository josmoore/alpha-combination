"""Slide-ready charts of the regression fits and prediction quality (Fulton login node; light)."""
from datetime import date
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import OUT, CORE, PORT_START_REG

D = OUT / "charts"; D.mkdir(exist_ok=True)
WCOL = {"roll5y": "#1f77b4", "decay3y": "#ff7f0e", "expanding": "#2ca02c"}
WLAB = {"roll5y": "5-year rolling", "decay3y": "3-year half-life", "expanding": "Expanding (since 2000)"}
SLAB = {"barra_momentum": "Barra momentum", "barra_reversal": "Barra reversal", "ivol": "Idiosyncratic vol"}


def style(ax, title):
    ax.set_title(title, fontsize=13, weight="bold", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")


m = pl.read_parquet(OUT / "prediction_daily_metrics.parquet").sort("signal_date")
f = pl.read_parquet(OUT / "fits.parquet").filter(pl.col("ok") & (pl.col("signal_date") >= PORT_START_REG)).sort("signal_date")

# 1. rolling rank IC, daily and monthly predictions
for freq, win, lab in (("daily", 252, "next-day"), ("monthly", 12, "next-month")):
    fig, ax = plt.subplots(figsize=(12, 5.5))
    g = m.filter(pl.col("freq") == freq)
    e = g.filter(pl.col("window") == "equal_alpha")
    ax.plot(e["signal_date"], e["ic_rank"].rolling_mean(win), color="black", lw=2.2, label="Equal-alpha sum (reference)")
    for w in WCOL:
        for meth, ls in (("ols", "-"), ("ridge", "--")):
            h = g.filter((pl.col("window") == w) & (pl.col("method") == meth))
            ax.plot(h["signal_date"], h["ic_rank"].rolling_mean(win), color=WCOL[w], ls=ls, lw=1.4,
                    label=f"{WLAB[w]}, {'OLS' if meth == 'ols' else 'ridge'}")
    ax.axhline(0, color="#999", lw=.8)
    style(ax, f"Out-of-sample rank IC of regression forecasts vs {lab} excess return (rolling 1-year mean)")
    ax.set_ylabel("Rank IC"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    fig.savefig(D / f"rolling_ic_{freq}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 2. mean rank IC by variant and sub-period
periods = [("2005-09", date(2005, 1, 1), date(2009, 12, 31)), ("2010-14", date(2010, 1, 1), date(2014, 12, 31)),
           ("2015-19", date(2015, 1, 1), date(2019, 12, 31)), ("2020-25", date(2020, 1, 1), date(2025, 12, 31))]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
for ax, freq in zip(axes, ("daily", "monthly")):
    variants = [("equal_alpha", "sum", "Equal-alpha sum", "black", None)] + \
               [(w, mt, f"{WLAB[w]} {'OLS' if mt == 'ols' else 'ridge'}", WCOL[w], "//" if mt == "ridge" else None)
                for w in WCOL for mt in ("ols", "ridge")]
    width = 0.8 / len(variants)
    for k, (w, mt, lab, col, hatch) in enumerate(variants):
        vals = []
        for _, lo, hi in periods:
            h = m.filter((pl.col("freq") == freq) & (pl.col("window") == w) & (pl.col("method") == mt)
                         & (pl.col("signal_date") >= lo) & (pl.col("signal_date") <= hi))
            vals.append(h["ic_rank"].mean())
        ax.bar(np.arange(len(periods)) + k * width, vals, width, color=col, hatch=hatch, edgecolor="white", label=lab)
    ax.set_xticks(np.arange(len(periods)) + 0.4 - width / 2); ax.set_xticklabels([p[0] for p in periods])
    ax.axhline(0, color="#999", lw=.8)
    style(ax, f"Mean rank IC, {freq} forecasts")
axes[0].legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(D / "mean_ic_by_period.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 3. standardized regression coefficients through time
for freq in ("daily", "monthly"):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
    for ax, s in zip(axes, CORE):
        for w in WCOL:
            for meth, ls in (("ols", "-"), ("ridge", "--")):
                h = f.filter((pl.col("freq") == freq) & (pl.col("window") == w) & (pl.col("method") == meth))
                ax.plot(h["signal_date"], h[f"bz_{s}"] * (1e4 if freq == "daily" else 1e2), color=WCOL[w], ls=ls, lw=1.3,
                        label=f"{WLAB[w]}, {'OLS' if meth == 'ols' else 'ridge'}")
        ax.axhline(0, color="#999", lw=.8)
        style(ax, SLAB[s])
    axes[0].legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    axes[1].set_ylabel(("bp of next-day" if freq == "daily" else "% of next-month") + " excess return per 1 s.d. of alpha")
    fig.suptitle(f"Regression coefficients ({freq} fits, standardized alphas)", fontsize=14, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / f"coefficients_{freq}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# 4. table: summary of prediction quality, full 2005-2025
rows = []
for (freq, w, mt), g in m.group_by("freq", "window", "method"):
    r = dict(freq=freq, window=w, method=mt, dates=g.height, mean_rank_ic=g["ic_rank"].mean(),
             share_ic_positive=(g["ic_rank"] > 0).mean(), mean_ic=g["ic"].mean())
    if mt != "sum":
        r.update(oos_r2_vs_zero=1 - g["sse"].sum() / g["sum_y2"].sum(), oos_r2_cross_section=1 - g["sse_cs"].sum() / g["sum_yc2"].sum(),
                 hit_rate=g["hit"].mean())
    rows.append(r)
pl.DataFrame(rows, infer_schema_length=None).sort("freq", "window", "method").write_csv(D / "prediction_summary.csv")
print("charts written:", sorted(p.name for p in D.iterdir()))


# =================================================================== portfolio charts (after the full run)
from config import STRATEGIES, BASE_SETS, SETS, ETAS, SPLITS, END, FREQS
REP = OUT / "report"
SETLAB = {"core3": "Barra mom + Barra rev + ivol", "plus_mom": "+ standard momentum", "plus_mom_rev": "+ standard momentum + reversal"}


def load(name):
    p = OUT / "strategies" / name / "daily.parquet"
    return pl.read_parquet(p).sort("signal_date") if p.exists() else None


def table_png(df, path, title, col_w=None):
    fig, ax = plt.subplots(figsize=(min(2 + 1.25 * len(df.columns), 22), 0.5 + 0.42 * (df.height + 2))); ax.axis("off")
    t = ax.table(cellText=[[("" if v is None else v) for v in r] for r in df.rows()], colLabels=df.columns,
                 loc="center", cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#1f2d3d"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
    ax.set_title(title, fontsize=13, weight="bold", loc="left")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


fmt = lambda x, p=2: None if x is None else f"{x:.{p}f}"
pct = lambda x: None if x is None else f"{100 * x:+.2f}%"

if (REP / "performance.csv").exists():
    P = pl.read_csv(REP / "performance.csv")
    # regression portfolios vs equal-alpha (same frequency), 2005-2025 and sub-periods
    for freq in ("daily", "monthly"):
        rows = []
        for name in [s["name"] for s in STRATEGIES if s["freq"] == freq and (s["kind"] == "reg" or s["name"] == f"eq_core3_{freq}")]:
            q = P.filter(pl.col("strategy") == name)
            get = lambda per, col: (q.filter(pl.col("period") == per)[col].to_list() or [None])[0]
            lab = "Equal-Alpha Pooling" if name.startswith("eq") else \
                f"{WLAB[name.split('_')[3]]}, {'OLS' if name.split('_')[2] == 'ols' else 'ridge'}"
            rows.append({"Method": lab, "IR 2005-25": fmt(get("2005-2025", "ir_daily")),
                         "Active ret / yr": pct(get("2005-2025", "annual_active_return")),
                         "Realized TE": pct(get("2005-2025", "realized_te")).lstrip("+") if get("2005-2025", "realized_te") else None,
                         "Turnover / yr": fmt(get("2005-2025", "annual_turnover"), 0),
                         "IR 2005-09": fmt(get("2005-2009", "ir_daily")), "IR 2010-14": fmt(get("2010-2014", "ir_daily")),
                         "IR 2015-19": fmt(get("2015-2019", "ir_daily")), "IR 2020-25": fmt(get("2020-2025", "ir_daily")),
                         "Monthly-return IR 2005-25": fmt(get("2005-2025", "ir_monthly"))})
        if rows:
            table_png(pl.DataFrame(rows), D / f"table_regression_portfolios_{freq}.png",
                      f"Regression-weighted portfolios, {freq} rebalancing (gross, 2.5% TE target)")
        fig, ax = plt.subplots(figsize=(12, 5.5))
        for s in STRATEGIES:
            if s["freq"] != freq or not (s["kind"] == "reg" or s["name"] == f"eq_core3_{freq}"):
                continue
            d = load(s["name"])
            if d is None:
                continue
            d = d.filter(pl.col("signal_date") >= PORT_START_REG)
            if s["kind"] == "eq":
                ax.plot(d["signal_date"], d["active_return"].cum_sum() * 100, color="black", lw=2.2, label="Equal-Alpha Pooling")
            else:
                ax.plot(d["signal_date"], d["active_return"].cum_sum() * 100, color=WCOL[s["window"]],
                        ls="--" if s["method"] == "ridge" else "-", lw=1.4,
                        label=f"{WLAB[s['window']]}, {'OLS' if s['method'] == 'ols' else 'ridge'}")
        ax.axhline(0, color="#999", lw=.8); style(ax, f"Cumulative active return, regression-weighted portfolios ({freq} rebalancing)")
        ax.set_ylabel("Cumulative active return (%)"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
        fig.savefig(D / f"cumulative_regression_{freq}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

if (REP / "amrw_walk_forward.csv").exists():
    W = pl.read_csv(REP / "amrw_walk_forward.csv")
    rows = []
    for r in W.iter_rows(named=True):
        rows.append({"Rebalance": r["freq"], "Signals": SETLAB[r["set"]], "Split": r["split"].replace("train ", "").replace(" / test ", " → "),
                     "Chosen η": f"{r['chosen_eta']:g}" + (" (edge)" if r["at_grid_edge"] else ""),
                     **{f"Train IR η={e:g}": fmt(r.get(f"train_ir_eta{e:g}")) for e in ETAS},
                     "Test IR": fmt(r["test_ir_daily"]), "Equal-alpha test IR": fmt(r.get("eq_test_ir_daily")),
                     "Diff / yr": pct(r.get("diff_annual")), "t": fmt(r.get("diff_t_nw"))})
    table_png(pl.DataFrame(rows), D / "table_amrw_walk_forward.png", "AMRW V1 walk-forward: η chosen on training IR, then tested")
    # cumulative test-period active return of the chosen eta vs equal alpha, one panel per split
    for freq in FREQS:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        for ax, (split, label) in zip(axes, SPLITS):
            for s, col in zip(SETS, ("#d62728", "#9467bd", "#8c564b")):
                q = W.filter((pl.col("freq") == freq) & (pl.col("set") == s) & (pl.col("split") == label))
                if q.height == 0:
                    continue
                e = q["chosen_eta"][0]
                a = load(f"amrw_{s}_{freq}_eta{e:g}"); b = load(f"eq_{s}_{freq}")
                a = a.filter(pl.col("signal_date") >= split); b = b.filter(pl.col("signal_date") >= split)
                ax.plot(a["signal_date"], a["active_return"].cum_sum() * 100, color=col, lw=1.8, label=f"AMRW η={e:g}, {SETLAB[s]}")
                ax.plot(b["signal_date"], b["active_return"].cum_sum() * 100, color=col, lw=1.0, ls=":", label=f"Equal-alpha, {SETLAB[s]}")
            ax.axhline(0, color="#999", lw=.8); style(ax, label.replace("train ", "Train ").replace(" / test ", ", test "))
        axes[0].set_ylabel("Cumulative active return in test (%)"); axes[0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"AMRW V1 out of sample, {freq} rebalancing (solid) vs Equal-Alpha Pooling (dotted)", fontsize=14,
                     weight="bold", x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(D / f"amrw_walk_forward_{freq}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

if (REP / "eta_scale_check.csv").exists():
    E = pl.read_csv(REP / "eta_scale_check.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, s in zip(axes, BASE_SETS):
        for freq, col in (("daily", "#1f77b4"), ("weekly", "#2ca02c"), ("semimonthly", "#9467bd"), ("monthly", "#ff7f0e")):
            q = E.filter((pl.col("set") == s) & (pl.col("freq") == freq)).sort("eta")
            if q.height == 0:
                continue
            ax.plot(q["eta"], q["mean_abs_net_move_per_year"], marker="o", color=col, label=f"{freq}")
        ax.set_xscale("log"); ax.set_yscale("log"); style(ax, SETLAB[s]); ax.set_xlabel("η")
    axes[0].set_ylabel("Mean |net change in c| per year (sum over signals), 2000-09"); axes[0].legend(frameon=False)
    fig.suptitle("Do daily and monthly AMRW move coefficients equally for the same η?", fontsize=14, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / "eta_scale_check.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("portfolio charts:", sorted(p.name for p in D.iterdir()))

# =================================================================== rebalancing-frequency comparison (core 3)
FLAB = {"daily": "Daily", "weekly": "Weekly (every 5 sessions)", "semimonthly": "Twice a month", "monthly": "Monthly"}
if all((OUT / "strategies" / f"eq_core3_{f}").exists() for f in FREQS):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharey=True)
    for ax, f in zip(axes.flat, FREQS):
        e = load(f"eq_core3_{f}")
        ax.plot(e["signal_date"], e["active_return"].cum_sum() * 100, color="black", lw=2.2, label="Equal-Alpha Pooling")
        for eta, col in zip(ETAS, ("#fcae91", "#fb6a4a", "#de2d26", "#a50f15")):
            a = load(f"amrw_core3_{f}_eta{eta:g}")
            if a is not None:
                ax.plot(a["signal_date"], a["active_return"].cum_sum() * 100, color=col, lw=1.2, label=f"AMRW η={eta:g}")
        for x, _ in SPLITS:
            ax.axvline(x, color="#bbb", ls=":", lw=1)
        ax.axhline(0, color="#999", lw=.8); style(ax, FLAB[f])
    axes[0, 0].legend(frameon=False, fontsize=9); axes[0, 0].set_ylabel("Cumulative active return (%)"); axes[1, 0].set_ylabel("Cumulative active return (%)")
    fig.suptitle("AMRW vs Equal-Alpha Pooling by rebalancing frequency, 2000–2025 (core 3 signals, gross, 2.5% TE target)",
                 fontsize=14, weight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(D / "frequency_comparison.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("frequency comparison written")
