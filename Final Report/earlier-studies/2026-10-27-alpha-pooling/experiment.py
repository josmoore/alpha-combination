"""Run the five-signal alpha-combination experiment in explicit stages.

Run ``python experiment.py --help``.  The only external portfolio engine is
the Slack-shared ``sf_backtester.BacktestDynamicRunner`` and its ``sf_quant``
risk model.  All date alignment and reported metrics are implemented here so
they can be inspected without opening a notebook.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from config import (
    DATA_START, MANDATE, METHOD_NAMES, REFERENCE, RIDGE_FRACTION, RIDGE_PRIOR,
    SIGNALS, TARGET_TE, TEST_END, TEST_START, TRADING_DAYS, TRAIN_END,
)


HERE = Path(__file__).resolve().parent
RUN_NAME = os.environ.get("ALPHA_RUN_NAME")
RUN_ROOT = HERE / "runs" / RUN_NAME if RUN_NAME else HERE
DATA = RUN_ROOT / "data"
INPUTS = RUN_ROOT / "inputs"
WEIGHTS = RUN_ROOT / "weights"
RESULTS = RUN_ROOT / "results"
MODES = {"mandate": MANDATE, "reference": REFERENCE}
BASE_VARIANTS = [f"signal_{s}" for s in SIGNALS] + ["equal_alpha", "ridge"]


def months_to_years() -> range:
    """Years needed for training and the complete test period."""
    return range(DATA_START.year, TEST_END.year + 1)


def test_years() -> range:
    """Calendar years containing out-of-sample trades."""
    return range(TEST_START.year, TEST_END.year + 1)


def require_environment() -> None:
    """Fail before opening data when the sf-quant environment is absent."""
    missing = [key for key in ("ROOT", "DATABASE") if not os.environ.get(key)]
    if missing:
        raise RuntimeError(f"Set {', '.join(missing)} from the cluster .env file")


def check() -> None:
    """Verify package imports and find the five existing alpha names."""
    require_environment()
    import sf_quant.data as sfd
    import sf_backtester

    names = set(sfd.get_alpha_names())
    absent = set(SIGNALS) - names
    if absent:
        raise RuntimeError(f"Existing alpha table lacks {sorted(absent)}")
    print("sf_backtester:", Path(sf_backtester.__file__).resolve())
    print("Five alphas found:", ", ".join(SIGNALS))
    print("ROOT exists:", Path(os.environ["ROOT"]).exists())


def _normal_alpha_column(df: pl.DataFrame) -> pl.DataFrame:
    """Accept the source table's `alpha` name and its older documented alias."""
    if "alpha" in df.columns:
        return df
    if "alpha_value" in df.columns:
        return df.rename({"alpha_value": "alpha"})
    raise ValueError(f"Alpha value column not found: {df.columns}")


def prepare() -> None:
    """Save annual point-in-time inputs and verified next-session returns.

    The source asset `return` is in percent.  A security observation must be
    on the next market date; a later observation never masquerades as lag 0.
    The training and test panels use only date-t alpha and date-t risk fields.
    """
    require_environment()
    import sf_quant.data as sfd

    DATA.mkdir(parents=True, exist_ok=True)
    for year in months_to_years():
        first = max(DATA_START, dt.date(year, 1, 1))
        last = min(TEST_END, dt.date(year, 12, 31))
        future_end = last + dt.timedelta(days=10)
        print("prepare", year, flush=True)
        assets = sfd.load_assets(
            start=first, end=future_end,
            columns=["date", "barrid", "return", "predicted_beta", "in_universe"],
            in_universe=False,
        ).sort(["barrid", "date"])
        if assets.is_empty():
            raise RuntimeError(f"No assets in {year}")

        calendar = (
            assets.select("date").unique().sort("date")
            .with_columns(pl.col("date").shift(-1).alias("next_market_date"))
        )
        forward = (
            assets.with_columns(
                pl.col("date").shift(-1).over("barrid").alias("next_seen_date"),
                (pl.col("return").shift(-1).over("barrid") / 100)
                .alias("forward_return"),
            )
            .join(calendar, on="date", how="left")
            .with_columns(
                pl.when(pl.col("next_seen_date") == pl.col("next_market_date"))
                .then(pl.col("forward_return"))
                .otherwise(None)
                .alias("forward_return")
            )
            .filter(pl.col("date").is_between(first, last))
            .select("date", "barrid", "forward_return")
        )
        forward.write_parquet(DATA / f"returns_{year}.parquet")

        benchmark = sfd.load_benchmark(start=first, end=last).select(
            "date", "barrid", pl.col("weight").alias("benchmark_weight")
        )
        alpha_long = _normal_alpha_column(
            sfd.load_alphas(start=first, end=last, names=list(SIGNALS))
        ).select("date", "barrid", "signal_name", "alpha")
        if alpha_long.is_empty():
            raise RuntimeError(f"No existing signal alphas in {year}")
        if alpha_long.select("date", "barrid", "signal_name").is_duplicated().any():
            raise RuntimeError(f"Duplicate alpha keys in {year}")
        alpha_wide = alpha_long.pivot(
            on="signal_name", index=["date", "barrid"], values="alpha"
        )
        for name in SIGNALS:
            if name not in alpha_wide.columns:
                alpha_wide = alpha_wide.with_columns(pl.lit(None).alias(name))

        current = assets.filter(
            pl.col("date").is_between(first, last) & pl.col("in_universe")
        ).select("date", "barrid", "predicted_beta")
        # The union keeps benchmark names even if the source universe flag is
        # false, so that the benchmark mass is not silently discarded.
        keys = pl.concat([
            current.select("date", "barrid"),
            benchmark.select("date", "barrid"),
        ]).unique()
        beta_all = assets.filter(pl.col("date").is_between(first, last)).select(
            "date", "barrid", "predicted_beta"
        )
        panel = (
            keys.join(beta_all, on=["date", "barrid"], how="left")
            .join(benchmark, on=["date", "barrid"], how="left")
            .join(alpha_wide, on=["date", "barrid"], how="left")
            .join(forward, on=["date", "barrid"], how="left")
            .with_columns(pl.col("benchmark_weight").fill_null(0.0))
            .sort("date", "barrid")
        )
        panel.write_parquet(DATA / f"panel_{year}.parquet")
        mass = panel.group_by("date").agg(pl.col("benchmark_weight").sum())
        if mass.filter((pl.col("benchmark_weight") - 1).abs() > 0.001).height:
            raise RuntimeError(f"Benchmark mass differs from 1 in {year}")
        beta_status = panel.group_by("date").agg(
            (pl.col("predicted_beta").is_null() |
             ~pl.col("predicted_beta").is_finite()).sum().alias("missing"),
            pl.len().alias("total"),
        )
        if beta_status.filter((pl.col("missing") > 0) &
                              (pl.col("missing") < pl.col("total"))).height:
            raise RuntimeError(f"Partly missing predicted beta in {year}")
        # A full-date risk-model outage is recorded and excluded from all
        # portfolio runs. The date remains in the alpha training panel.
        if beta_status.filter(pl.col("missing") == pl.col("total")).height:
            print(f"risk-model gap in {year}:",
                  beta_status.filter(pl.col("missing") == pl.col("total"))["date"].to_list(),
                  flush=True)


def _monthly_sufficient_statistics(df: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Pool daily regressions, omitting each month's final signal date.

    A final-date signal has a next-session label in the following month. That
    label is not available when the following month's first trade is formed.
    Omitting these dates keeps every monthly refit strictly point in time.
    """
    stats: dict[str, list] = {}
    dates = sorted(df["date"].unique().to_list())
    final_dates = {
        day for i, day in enumerate(dates)
        if i == len(dates) - 1 or day.strftime("%Y-%m") != dates[i + 1].strftime("%Y-%m")
    }
    for day in df.partition_by("date", maintain_order=True):
        date_ = day["date"][0]
        if date_ in final_dates:
            continue
        month = date_.strftime("%Y-%m")
        x = day.select(SIGNALS).to_numpy().astype(float)
        y = day["forward_return"].to_numpy().astype(float)
        good = np.isfinite(y) & np.isfinite(x).all(axis=1)
        x, y = x[good], y[good]
        if len(y) < 2:
            continue
        x -= x.mean(axis=0)
        y -= y.mean()
        if month not in stats:
            stats[month] = [np.zeros((len(SIGNALS), len(SIGNALS))),
                            np.zeros(len(SIGNALS)), 0]
        stats[month][0] += x.T @ x
        stats[month][1] += x.T @ y
        stats[month][2] += len(y)
    return {month: (v[0], v[1], v[2]) for month, v in stats.items()}


def fit() -> None:
    """Fit prior-centered ridge monthly on an expanding, earlier-date sample."""
    DATA.mkdir(parents=True, exist_ok=True)
    monthly: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    preparation_seconds = 0.0
    for year in months_to_years():
        tick = time.perf_counter()
        path = DATA / f"panel_{year}.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pl.read_parquet(path).with_columns(
            [pl.col(name).fill_null(0.0) for name in SIGNALS]
        )
        for month, value in _monthly_sufficient_statistics(frame).items():
            monthly[month] = value
        preparation_seconds += time.perf_counter() - tick

    gram = np.zeros((len(SIGNALS), len(SIGNALS)))
    xy = np.zeros(len(SIGNALS))
    count = 0
    rows = []
    for month in sorted(monthly):
        month_start = dt.date.fromisoformat(month + "-01")
        if month_start >= TEST_START and month_start <= TEST_END:
            if count == 0:
                raise RuntimeError("No pre-test observations for initial ridge fit")
            tick = time.perf_counter()
            penalty = RIDGE_FRACTION * float(np.trace(gram)) / len(SIGNALS)
            if penalty <= 0:
                raise RuntimeError("Nonpositive ridge penalty; inspect alpha inputs")
            prior = np.asarray(RIDGE_PRIOR, dtype=float)
            coefficient = np.linalg.solve(
                gram + penalty * np.eye(len(SIGNALS)), xy + penalty * prior
            )
            elapsed = time.perf_counter() - tick
            rows.append({
                "month": month, "n_training_rows": count,
                "ridge_penalty": penalty, "fit_seconds": elapsed,
                **{name: float(coefficient[i]) for i, name in enumerate(SIGNALS)},
            })
        # After writing the month-t coefficient, month-t observations become
        # eligible for the next month's fit.  The current month's labels are
        # never used for current-month weights.
        g, v, n = monthly[month]
        gram += g
        xy += v
        count += n
    expected = {(TEST_START.year, TEST_START.month), (TEST_END.year, TEST_END.month)}
    found = {(int(r["month"][:4]), int(r["month"][5:])) for r in rows}
    if not expected <= found:
        raise RuntimeError("Coefficient history does not cover both test endpoints")
    with (DATA / "ridge_coefficients.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    profile = {
        "monthly_fits": len(rows),
        "training_statistic_preparation_seconds": preparation_seconds,
        "total_solve_seconds": sum(row["fit_seconds"] for row in rows),
        "maximum_single_solve_seconds": max(row["fit_seconds"] for row in rows),
    }
    (DATA / "ridge_fit_profile.json").write_text(json.dumps(profile, indent=2))
    print(profile)


def inputs() -> None:
    """Create one annual parquet input for each mandated and reference run."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    coeff = pl.read_csv(DATA / "ridge_coefficients.csv")
    gap_rows: list[dict] = []
    for year in test_years():
        panel = pl.read_parquet(DATA / f"panel_{year}.parquet").filter(
            pl.col("date").is_between(TEST_START, TEST_END)
        )
        beta_status = panel.group_by("date").agg(
            (pl.col("predicted_beta").is_null() |
             ~pl.col("predicted_beta").is_finite()).sum().alias("missing"),
            pl.len().alias("total"),
        )
        if beta_status.filter((pl.col("missing") > 0) &
                              (pl.col("missing") < pl.col("total"))).height:
            raise RuntimeError(f"Partly missing predicted beta in {year}")
        gap = beta_status.filter(pl.col("missing") == pl.col("total"))["date"].to_list()
        gap_rows.extend({"date": day.isoformat(), "reason": "no risk model"}
                        for day in gap)
        if gap:
            panel = panel.filter(~pl.col("date").is_in(gap))
        panel = panel.with_columns(
            [pl.col(name).fill_null(0.0) for name in SIGNALS]
        ).with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        ridge = panel.join(coeff.select(["month"] + list(SIGNALS)),
                           on="month", how="left", suffix="_coef")
        if ridge.filter(pl.col(f"{SIGNALS[0]}_coef").is_null()).height:
            raise RuntimeError(f"Missing ridge coefficient in {year}")
        alphas = {
            **{f"signal_{name}": pl.col(name) for name in SIGNALS},
            "equal_alpha": pl.sum_horizontal([pl.col(name) for name in SIGNALS]) / len(SIGNALS),
            "ridge": pl.sum_horizontal([
                pl.col(name) * pl.col(f"{name}_coef") for name in SIGNALS
            ]),
        }
        for variant, expression in alphas.items():
            source = ridge if variant == "ridge" else panel
            result = source.select(
                "date", "barrid", "predicted_beta", "benchmark_weight",
                expression.alias("alpha"),
            )
            if result.filter(~pl.col("alpha").is_finite()).height:
                raise RuntimeError(f"Nonfinite alpha: {variant}, {year}")
            for mode in MODES:
                result.write_parquet(INPUTS / f"{variant}_{mode}_{year}.parquet")
    with (DATA / "omitted_dates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["date", "reason"])
        writer.writeheader()
        writer.writerows(gap_rows)


def submit(dry_run: bool, only_year: int | None = None,
           only_variant: str | None = None,
           only_mode: str | None = None,
           skip: tuple[str, ...] = ()) -> None:
    """Submit annual jobs with the same dynamic runner as the Slack example."""
    from sf_backtester import BacktestDynamicConfig, BacktestDynamicRunner, SlurmConfig

    # The runner requires a mail-user header; notification delivery is off.
    byu_email = os.environ.get("BYU_EMAIL", "josmoore@byu.edu")
    project_root = HERE.parent
    if only_year is not None and only_year not in test_years():
        raise ValueError(f"Year {only_year} is outside the test window")
    valid_skips = {f"{variant}:{mode}:{year}"
                   for year in test_years() for variant in BASE_VARIANTS
                   for mode in MODES}
    if set(skip) - valid_skips:
        raise ValueError(f"Unknown skip entries: {sorted(set(skip) - valid_skips)}")
    for year in test_years():
        if only_year is not None and year != only_year:
            continue
        for variant in BASE_VARIANTS:
            if only_variant is not None and variant != only_variant:
                continue
            for mode, constraints in MODES.items():
                if only_mode is not None and mode != only_mode:
                    continue
                if f"{variant}:{mode}:{year}" in skip:
                    continue
                name = f"{variant}_{mode}"
                source = INPUTS / f"{name}_{year}.parquet"
                if not source.exists():
                    raise FileNotFoundError(source)
                config = BacktestDynamicConfig(
                    signal_name=name,
                    data_path=str(source),
                    target_active_risk=TARGET_TE,
                    active_weights=True,
                    project_root=str(project_root),
                    byu_email=byu_email,
                    constraints=list(constraints),
                    slurm=SlurmConfig(n_cpus=8, mem="32G", time="06:00:00",
                                      mail_type="NONE"),
                    output_dir=str(WEIGHTS / name),
                    logs_dir=str(RUN_ROOT / "logs" / name),
                )
                BacktestDynamicRunner(config).submit(dry_run=dry_run)


def _read_weights(variant: str, mode: str) -> pl.DataFrame:
    """Require every year and date before any performance calculation."""
    pieces = []
    for year in test_years():
        file = WEIGHTS / f"{variant}_{mode}" / f"{year}.parquet"
        if not file.exists():
            raise FileNotFoundError(file)
        pieces.append(pl.read_parquet(file))
    weights = pl.concat(pieces).filter(pl.col("date").is_between(TEST_START, TEST_END))
    if weights.select("date", "barrid").is_duplicated().any():
        raise RuntimeError(f"Duplicate weights: {variant}, {mode}")
    return weights


def _validate_weights(variant: str, mode: str, weights: pl.DataFrame) -> list[dict]:
    """Check every optimizer date against the stated investment mandate."""
    rows = []
    for year in test_years():
        source = pl.read_parquet(INPUTS / f"{variant}_{mode}_{year}.parquet")
        current = weights.filter(pl.col("date").dt.year() == year)
        if current.height != source.height:
            raise RuntimeError(f"Weight row count mismatch: {variant}, {mode}, {year}")
        paired = current.join(source, on=["date", "barrid"], how="inner")
        if paired.height != current.height:
            raise RuntimeError(f"Weight asset mismatch: {variant}, {mode}, {year}")
        audit = paired.group_by("date").agg(
            pl.col("weight").sum().alias("active_investment"),
            (pl.col("weight") * pl.col("predicted_beta")).sum().alias("active_beta"),
            (pl.col("weight") + pl.col("benchmark_weight")).min().alias("minimum_total_weight"),
            pl.col("active_risk").max().alias("predicted_te"),
        )
        for record in audit.iter_rows(named=True):
            if abs(record["active_investment"]) > 1e-5:
                raise RuntimeError(f"Investment constraint failed: {record}")
            if abs(record["active_beta"]) > 1e-5:
                raise RuntimeError(f"Beta constraint failed: {record}")
            # Conic solvers can leave a small residual at the risk boundary.
            # The reference uses a wider tolerance for its SCS fallback dates.
            risk_tolerance = 1e-6 if mode == "mandate" else 1e-5
            if record["predicted_te"] > TARGET_TE + risk_tolerance:
                raise RuntimeError(f"Tracking-error cap failed: {record}")
            if mode == "mandate" and record["minimum_total_weight"] < -1e-8:
                raise RuntimeError(f"Long-only constraint failed: {record}")
            rows.append({"variant": variant, "mode": mode, **record})
    return rows


def _transfer_coefficients(
    variant: str, mandate: pl.DataFrame, reference: pl.DataFrame,
) -> list[dict]:
    """Compare constrained and reference forecast return per unit model risk.

    TC_t = (alpha_t' h_m / sigma_m) / (alpha_t' h_r / sigma_r).
    The reference retains zero investment and zero beta; it only removes the
    total long-only rule.  The statistic is undefined when reference forecast
    return or either model risk is zero.  It is a transfer-coefficient measure
    for this precise matched reference, not a realized skill estimate.
    """
    output = []
    for year in test_years():
        forecast = pl.read_parquet(INPUTS / f"{variant}_mandate_{year}.parquet").select(
            "date", "barrid", "alpha"
        )
        series = []
        for mode, weights in (("mandate", mandate), ("reference", reference)):
            merged = weights.filter(pl.col("date").dt.year() == year).join(
                forecast, on=["date", "barrid"], how="inner"
            )
            if merged.height != forecast.height:
                raise RuntimeError(f"Transfer coefficient asset gap: {variant}, {mode}, {year}")
            value = merged.group_by("date").agg(
                (pl.col("weight") * pl.col("alpha")).sum().alias("forecast_active_return"),
                pl.col("active_risk").first().alias("model_te"),
            ).with_columns(pl.lit(mode).alias("mode"))
            series.append(value)
        wide = series[0].join(series[1], on="date", suffix="_reference")
        for row in wide.iter_rows(named=True):
            if row["model_te"] <= 0 or row["model_te_reference"] <= 0:
                tc = float("nan")
            else:
                numerator = row["forecast_active_return"] / row["model_te"]
                denominator = row["forecast_active_return_reference"] / row["model_te_reference"]
                tc = numerator / denominator if denominator > 0 else float("nan")
            output.append({"date": row["date"], "variant": variant,
                           "transfer_coefficient": tc})
    return output


def _write_transfer_chart(transfers: list[dict]) -> None:
    """Plot transfer coefficients in calendar order, independent of CSV order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for variant, label in (("equal_alpha", METHOD_NAMES["control_2"]),
                           ("ridge", METHOD_NAMES["method_2"])):
        values = sorted((v for v in transfers if v["variant"] == variant),
                        key=lambda row: row["date"])
        ax.plot([v["date"] for v in values],
                [v["transfer_coefficient"] for v in values],
                label=label, linewidth=.8, alpha=.75)
    ax.set(title="Daily transfer coefficient against the no-long-only reference",
           ylabel="Transfer coefficient", xlabel="Date")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "transfer_coefficients.png", dpi=220)
    plt.close(fig)


def _control_one(weights: dict[tuple[str, str], pl.DataFrame], mode: str) -> pl.DataFrame:
    """Average five active portfolios; each has an identical input universe."""
    selected = [weights[(f"signal_{name}", mode)].select(
        "date", "barrid", "weight"
    ) for name in SIGNALS]
    count = selected[0].height
    for frame in selected[1:]:
        if frame.height != count:
            raise RuntimeError(f"Equal Portfolios member universe mismatch: {mode}")
    stacked = pl.concat(selected)
    coverage = stacked.group_by("date", "barrid").len()
    if coverage.filter(pl.col("len") != len(SIGNALS)).height:
        raise RuntimeError(f"Equal Portfolios has missing member weights: {mode}")
    return stacked.group_by("date", "barrid").agg(
        (pl.col("weight").sum() / len(SIGNALS)).alias("weight")
    ).sort("date", "barrid")


def _control_one_model_risk(weights: dict[str, pl.DataFrame]) -> list[dict]:
    """Calculate the equal-portfolio mix risk with the source factor model.

    Member risks alone cannot give the mix risk because the member portfolios
    are correlated. This uses the same model components as the optimizer.
    """
    from sf_quant.data.covariance_matrix import construct_factor_model_components

    by_mode = {
        mode: {frame["date"][0]: frame.sort("barrid")
               for frame in weights[mode].partition_by("date", maintain_order=True)}
        for mode in MODES
    }
    dates = sorted(by_mode["mandate"])
    if set(dates) != set(by_mode["reference"]):
        raise RuntimeError("Equal Portfolios risk dates differ between modes")

    def one_date(day: dt.date) -> list[dict]:
        mandate = by_mode["mandate"][day]
        reference = by_mode["reference"][day]
        barrids = mandate["barrid"].to_list()
        if barrids != reference["barrid"].to_list():
            raise RuntimeError(f"Equal Portfolios risk assets differ on {day}")
        exposure, covariance, specific_variance = (
            construct_factor_model_components(day, barrids)
        )
        output = []
        for mode, frame in (("mandate", mandate), ("reference", reference)):
            h = frame["weight"].to_numpy()
            factor_load = exposure.T @ h
            variance = (factor_load.T @ covariance @ factor_load
                        + np.sum(specific_variance * np.square(h)))
            model_te = float(np.sqrt(max(0.0, variance)))
            if model_te > TARGET_TE + 1e-4:
                raise RuntimeError(f"Equal Portfolios predicted TE cap failed: {day}, {mode}, {model_te}")
            output.append({"strategy": "control_1", "mode": mode,
                           "date": day, "model_te": model_te})
        return output

    rows = []
    # The source tables are read-only. Four threads share the factor-model
    # loading work without creating a new process or changing the calculation.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(dates), 32):
            for result in pool.map(one_date, dates[start:start + 32]):
                rows.extend(result)
            if (start + 32) % 96 == 0 or start + 32 >= len(dates):
                print(f"Equal Portfolios model risk: {min(start + 32, len(dates))} dates",
                      flush=True)
    return rows


def _dict_by_date(df: pl.DataFrame, value: str) -> dict[dt.date, dict[str, float]]:
    """Build small date-keyed dictionaries for the audited portfolio simulator."""
    return {
        day["date"][0]: dict(zip(day["barrid"].to_list(), day[value].to_list()))
        for day in df.partition_by("date", maintain_order=True)
    }


def _simulate(
    strategy: str, mode: str, schedule: str,
    active: dict[dt.date, dict[str, float]],
    benchmark: dict[dt.date, dict[str, float]],
    returns: dict[dt.date, dict[str, float]],
) -> list[dict]:
    """Trade at date-t close, then use date-t to next-session returns.

    Weekly holdings drift as *total* weights between the final trade date of
    each ISO week.  Current benchmark weights define active return each day.
    A missing next-session stock return is set to zero.  Its absolute held
    weight is recorded so the sensitivity calculation can omit affected days.
    A gap longer than seven calendar days starts a new observed segment.
    """
    dates = sorted(benchmark)
    if not dates:
        raise RuntimeError("No out-of-sample dates")
    last_in_week = {
        day for i, day in enumerate(dates)
        if i == len(dates) - 1 or day.isocalendar()[:2] != dates[i + 1].isocalendar()[:2]
    }
    total: dict[str, float] = {}
    rows = []
    for i, day in enumerate(dates):
        segment_start = i > 0 and (day - dates[i - 1]).days > 7
        if segment_start:
            total = {}
        b = benchmark[day]
        if abs(sum(b.values()) - 1) > 0.001:
            raise RuntimeError(f"Benchmark mass invalid on {day}")
        trade = schedule == "daily" or i == 0 or segment_start or day in last_in_week
        turnover = 0.0
        if trade:
            if day not in active:
                raise RuntimeError(f"Missing {strategy} {mode} weights on {day}")
            h = active[day]
            if abs(sum(h.values())) > 1e-4:
                raise RuntimeError(f"Active investment invalid on {day}")
            new_total = {name: b.get(name, 0.0) + h.get(name, 0.0)
                         for name in set(b) | set(h)}
            if mode == "mandate" and min(new_total.values()) < -1e-5:
                raise RuntimeError(f"Total long-only violation on {day}")
            if i and not segment_start:
                turnover = 0.5 * sum(abs(new_total.get(k, 0) - total.get(k, 0))
                                     for k in set(new_total) | set(total))
            total = new_total
        r = {k: value for k, value in returns.get(day, {}).items()
             if value is not None and np.isfinite(value)}
        missing_portfolio = sum(abs(w) for k, w in total.items() if k not in r)
        missing_benchmark = sum(abs(w) for k, w in b.items() if k not in r)
        portfolio_return = sum(w * r.get(k, 0.0) for k, w in total.items())
        benchmark_return = sum(w * r.get(k, 0.0) for k, w in b.items())
        rows.append({"date": day, "strategy": strategy, "mode": mode,
                     "schedule": schedule, "active_return": portfolio_return - benchmark_return,
                     "portfolio_return": portfolio_return, "benchmark_return": benchmark_return,
                     "turnover": turnover, "rebalance": trade,
                     "missing_portfolio_weight": missing_portfolio,
                     "missing_benchmark_weight": missing_benchmark})
        # Drift total holdings at the asset level.  The next date's benchmark
        # is read afresh and can therefore differ from the held portfolio.
        wealth = 1 + portfolio_return
        if wealth <= 0:
            raise RuntimeError(f"Nonpositive portfolio wealth on {day}")
        total = {k: w * (1 + r.get(k, 0.0)) / wealth
                 for k, w in total.items()}
    return rows


def _cumulative_log_relative_return(rows: list[dict]) -> np.ndarray:
    """Return log portfolio wealth minus log benchmark wealth over time.

    Log transforms apply to each total return before subtraction.  Applying
    ``log1p`` to the arithmetic active return would give a different series.
    """
    portfolio = np.array([float(row["portfolio_return"]) for row in rows])
    benchmark = np.array([float(row["benchmark_return"]) for row in rows])
    if (not np.all(np.isfinite(portfolio)) or
            not np.all(np.isfinite(benchmark)) or
            np.any(portfolio <= -1) or np.any(benchmark <= -1)):
        raise ValueError("Cumulative log return requires finite returns above -100%")
    return np.cumsum(np.log1p(portfolio) - np.log1p(benchmark))


def _write_cumulative_log_figures(
    groups: dict[tuple[str, str, str], list[dict]], summary: list[dict]
) -> None:
    """Draw four wealth-relative charts with each portfolio's measured IR."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    colors = {"control_1": "#2278B5", "control_2": "#D89025", "method_2": "#2B9465"}
    names = METHOD_NAMES
    information_ratios = {
        (row["strategy"], row["mode"], row["schedule"]):
        float(row["information_ratio"]) for row in summary
    }
    for schedule in ("daily", "weekly"):
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for strategy in colors:
            rows = sorted(groups[(strategy, "mandate", schedule)], key=lambda row: row["date"])
            dates = [row["date"] for row in rows]
            ax.plot(dates, _cumulative_log_relative_return(rows),
                    label=f"{names[strategy]} (IR = {information_ratios[(strategy, 'mandate', schedule)]:.2f})",
                    color=colors[strategy], linewidth=1.6)
        ax.set(title=f"Cumulative log return relative to Russell 3000: {schedule}",
               ylabel="Cumulative log relative return (log points)")
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"method_comparison_{schedule}.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, sharey=True)
        for ax, strategy in zip(axes, colors):
            for mode, style in (("mandate", "-"), ("reference", "--")):
                rows = sorted(groups[(strategy, mode, schedule)], key=lambda row: row["date"])
                dates = [row["date"] for row in rows]
                ax.plot(dates, _cumulative_log_relative_return(rows), style,
                        label=f"{mode} (IR = {information_ratios[(strategy, mode, schedule)]:.2f})",
                        linewidth=1.4)
            ax.set(title=names[strategy], ylabel="Cumulative log relative return (log points)")
            ax.grid(alpha=.25)
            ax.legend()
        fig.suptitle(f"Cumulative log return relative to Russell 3000: {schedule}")
        axes[-1].set_xlabel("Date")
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"mandate_vs_reference_{schedule}.png", dpi=220)
        plt.close(fig)

        # The combined view puts all six portfolios on one vertical scale.
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for strategy in colors:
            for mode, style in (("mandate", "-"), ("reference", "--")):
                rows = sorted(groups[(strategy, mode, schedule)], key=lambda row: row["date"])
                dates = [row["date"] for row in rows]
                ax.plot(dates, _cumulative_log_relative_return(rows), style,
                        color=colors[strategy], linewidth=1.5,
                        label=(f"{names[strategy]}, {mode} "
                               f"(IR = {information_ratios[(strategy, mode, schedule)]:.2f})"))
        ax.set(title=f"All portfolios, cumulative log return relative to Russell 3000: {schedule}",
               ylabel="Cumulative log relative return (log points)", xlabel="Date")
        ax.grid(alpha=.25)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"all_portfolios_{schedule}.png", dpi=220)
        plt.close(fig)


def redraw_figures() -> None:
    """Rebuild PNGs and PDF from measured CSVs without rerunning portfolios."""
    with (RESULTS / "daily_returns.csv").open() as file:
        daily_rows = [
            {**row, "date": dt.date.fromisoformat(row["date"]),
             **{name: float(row[name]) for name in
                ("active_return", "portfolio_return", "benchmark_return",
                 "turnover", "missing_portfolio_weight")}}
            for row in csv.DictReader(file)
        ]
    groups = defaultdict(list)
    for row in daily_rows:
        groups[(row["strategy"], row["mode"], row["schedule"])].append(row)
    summary = pl.read_csv(RESULTS / "summary.csv").to_dicts()
    with (RESULTS / "predicted_tracking_error.csv").open() as file:
        risk_rows = [
            {**row, "date": dt.date.fromisoformat(row["date"]),
             "model_te": float(row["model_te"])}
            for row in csv.DictReader(file)
        ]
    with (RESULTS / "transfer_coefficients.csv").open() as file:
        transfers = [
            {**row, "date": dt.date.fromisoformat(row["date"]),
             "transfer_coefficient": float(row["transfer_coefficient"])}
            for row in csv.DictReader(file)
        ]
    _write_result_figures(groups, risk_rows, transfers, summary)
    _write_sensitivity_figures()
    for row in summary:
        if row["mean_transfer_coefficient"] is None:
            row["mean_transfer_coefficient"] = ""
    _write_report(summary, pl.read_csv(DATA / "ridge_coefficients.csv"))


def _write_result_figures(groups: dict, risk_rows: list[dict],
                          transfers: list[dict], summary: list[dict]) -> None:
    """Rebuild charts from saved return, risk, transfer, and fit data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"control_1": "#2278B5", "control_2": "#D89025", "method_2": "#2B9465"}
    names = METHOD_NAMES
    _write_cumulative_log_figures(groups, summary)
    for schedule in ("daily", "weekly"):
        fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        for strategy in colors:
            rows = groups[(strategy, "mandate", schedule)]
            dates = [v["date"] for v in rows]
            r = np.array([v["active_return"] for v in rows])
            window = TRADING_DAYS
            rolling_ir = [float("nan")] * len(r)
            rolling_te = [float("nan")] * len(r)
            for end in range(window, len(r) + 1):
                sample = r[end - window:end]
                risk = np.std(sample, ddof=1) * np.sqrt(TRADING_DAYS)
                rolling_te[end - 1] = float(risk)
                rolling_ir[end - 1] = (float(np.mean(sample) * TRADING_DAYS / risk)
                                       if risk > 0 else float("nan"))
            axes[0].plot(dates, rolling_ir, label=names[strategy], color=colors[strategy])
            axes[1].plot(dates, np.array(rolling_te) * 100,
                         label=names[strategy], color=colors[strategy])
        axes[0].set(ylabel="Rolling information ratio", title="252-session rolling results")
        axes[1].set(ylabel="Realized tracking error (%)", xlabel="Date")
        for ax in axes:
            ax.grid(alpha=.25)
            ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / f"rolling_risk_and_ir_{schedule}.png", dpi=220)
        plt.close(fig)

    coeff = pl.read_csv(DATA / "ridge_coefficients.csv")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    dates = [dt.date.fromisoformat(m + "-01") for m in coeff["month"]]
    for name in SIGNALS:
        ax.plot(dates, coeff[name].to_numpy(), label=name, linewidth=1.4)
    ax.set(title="Ridge-Weighted Alpha Pooling: monthly coefficients",
           ylabel=r"Coefficient $\theta_j$ (unitless)",
           xlabel="Refit month")
    ax.grid(alpha=.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "ridge_coefficients.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dates, coeff["fit_seconds"].to_numpy() * 1000, color="#6A4C93")
    ax.set(title="Ridge-Weighted Alpha Pooling: monthly fit time", ylabel="Solve time (ms)",
           xlabel="Refit month")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "ridge_fit_time.png", dpi=220)
    plt.close(fig)

    _write_transfer_chart(transfers)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for strategy in colors:
        rows = groups[(strategy, "mandate", "daily")]
        months = defaultdict(float)
        for row in rows:
            months[row["date"].strftime("%Y-%m")] += row["turnover"]
        ax.plot([dt.date.fromisoformat(month + "-01") for month in sorted(months)],
                [100 * months[month] for month in sorted(months)],
                label=names[strategy], color=colors[strategy], linewidth=1)
    ax.set(title="Monthly one-way turnover: daily rebalance",
           ylabel="Turnover (%)", xlabel="Month")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "monthly_turnover_daily.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for strategy in colors:
        rows = groups[(strategy, "mandate", "daily")]
        months = defaultdict(float)
        for row in rows:
            month = row["date"].strftime("%Y-%m")
            months[month] = max(months[month], row["missing_portfolio_weight"])
        ax.plot([dt.date.fromisoformat(month + "-01") for month in sorted(months)],
                [100 * months[month] for month in sorted(months)],
                label=names[strategy], color=colors[strategy], linewidth=1)
    ax.set(title="Largest daily holding weight with no forward return, by month",
           ylabel="Absolute portfolio weight (%)", xlabel="Month")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "missing_return_exposure.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for strategy in colors:
        selected = sorted((row for row in risk_rows
                           if row["strategy"] == strategy and row["mode"] == "mandate"),
                          key=lambda row: row["date"])
        ax.plot([row["date"] for row in selected],
                [100 * row["model_te"] for row in selected],
                label=names[strategy], color=colors[strategy], linewidth=1)
    ax.axhline(100 * TARGET_TE, color="black", linestyle="--", linewidth=1,
               label="2.5% cap")
    ax.set(title="Predicted tracking error of daily target portfolios",
           ylabel="Predicted tracking error (%)", xlabel="Date")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "predicted_tracking_error.png", dpi=220)
    plt.close(fig)


def _write_sensitivity_figures() -> None:
    """Refresh sensitivity charts from their saved result tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cap_path = RESULTS / "capped_stock_return_sensitivity.csv"
    if cap_path.exists():
        with cap_path.open() as file:
            rows = [row for row in csv.DictReader(file)
                    if row["mode"] == "mandate"]
        positions = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        ax.bar(positions - .18, [float(row["full_information_ratio"]) for row in rows],
               width=.36, label="Source returns", color="#2278B5")
        ax.bar(positions + .18, [float(row["capped_information_ratio"]) for row in rows],
               width=.36, label="50% stock return cap", color="#D89025")
        ax.set_xticks(positions, [METHOD_NAMES[row["strategy"]] for row in rows])
        ax.set(title="Daily information ratio with a stock-return cap",
               ylabel="Information ratio")
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / "capped_stock_return_sensitivity.png", dpi=220)
        plt.close(fig)

    outlier_path = RESULTS / "return_outlier_sensitivity.csv"
    if outlier_path.exists():
        with outlier_path.open() as file:
            rows = [row for row in csv.DictReader(file)
                    if row["mode"] == "mandate"]
        positions = np.arange(len(rows))
        fig, ax = plt.subplots(figsize=(13, 5.2))
        ax.bar(positions - .18, [float(row["full_information_ratio"]) for row in rows],
               width=.36, label="All dates", color="#2278B5")
        ax.bar(positions + .18,
               [float(row["without_outlier_dates_information_ratio"]) for row in rows],
               width=.36, label="Omit flagged dates", color="#D89025")
        tick_labels = [METHOD_NAMES[row["strategy"]].replace(" Alpha ", "\nAlpha ")
                       + "\n" + row["schedule"] for row in rows]
        ax.set_xticks(positions, tick_labels)
        ax.set(title="Information ratio sensitivity to stock returns above 50%",
               ylabel="Information ratio")
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(RESULTS / "figures" / "return_outlier_sensitivity.png", dpi=220)
        plt.close(fig)


def analyze() -> None:
    """Require complete jobs, simulate both schedules, and write measured results."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    weight_frames = {(variant, mode): _read_weights(variant, mode)
                     for variant in BASE_VARIANTS for mode in MODES}
    audits = []
    for (variant, mode), weights in weight_frames.items():
        audits += _validate_weights(variant, mode, weights)
    with (RESULTS / "constraint_audit.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(audits[0]))
        writer.writeheader()
        writer.writerows(audits)

    transfers = []
    for variant in ("equal_alpha", "ridge"):
        transfers += _transfer_coefficients(
            variant, weight_frames[(variant, "mandate")],
            weight_frames[(variant, "reference")],
        )
    transfers.sort(key=lambda row: (row["variant"], row["date"]))
    with (RESULTS / "transfer_coefficients.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(transfers[0]))
        writer.writeheader()
        writer.writerows(transfers)
    for mode in MODES:
        weight_frames[("control_1", mode)] = _control_one(weight_frames, mode)
    weight_frames[("control_2", "mandate")] = weight_frames[("equal_alpha", "mandate")]
    weight_frames[("control_2", "reference")] = weight_frames[("equal_alpha", "reference")]
    weight_frames[("method_2", "mandate")] = weight_frames[("ridge", "mandate")]
    weight_frames[("method_2", "reference")] = weight_frames[("ridge", "reference")]
    risk_rows = _control_one_model_risk({
        mode: weight_frames[("control_1", mode)] for mode in MODES
    })
    for mode in MODES:
        for strategy in ("control_2", "method_2"):
            frame = weight_frames[(strategy, mode)].group_by("date").agg(
                pl.col("active_risk").first().alias("model_te")
            )
            risk_rows += [{"strategy": strategy, "mode": mode, **record}
                          for record in frame.iter_rows(named=True)]
    with (RESULTS / "predicted_tracking_error.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(risk_rows[0]))
        writer.writeheader()
        writer.writerows(risk_rows)
    model_risk = {(row["strategy"], row["mode"], row["date"]): row["model_te"]
                  for row in risk_rows}

    benchmark: dict[dt.date, dict[str, float]] = {}
    returns: dict[dt.date, dict[str, float]] = {}
    omitted = set()
    with (DATA / "omitted_dates.csv").open() as file:
        omitted = {dt.date.fromisoformat(row["date"])
                   for row in csv.DictReader(file)}
    for year in test_years():
        panel = pl.read_parquet(DATA / f"panel_{year}.parquet").filter(
            pl.col("date").is_between(TEST_START, TEST_END) &
            ~pl.col("date").is_in(omitted)
        )
        benchmark.update(_dict_by_date(panel.select("date", "barrid", "benchmark_weight"),
                                       "benchmark_weight"))
        fwd = pl.read_parquet(DATA / f"returns_{year}.parquet").filter(
            pl.col("date").is_between(TEST_START, TEST_END) &
            ~pl.col("date").is_in(omitted)
        )
        returns.update(_dict_by_date(fwd, "forward_return"))
    date_set = set(benchmark)
    for (variant, mode), df in weight_frames.items():
        if set(df["date"].to_list()) != date_set:
            raise RuntimeError(f"Incomplete dates for {variant}, {mode}")

    daily_rows: list[dict] = []
    for strategy in ("control_1", "control_2", "method_2"):
        for mode in MODES:
            holdings = _dict_by_date(weight_frames[(strategy, mode)], "weight")
            for schedule in ("daily", "weekly"):
                daily_rows += _simulate(strategy, mode, schedule, holdings, benchmark, returns)

    with (RESULTS / "daily_returns.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(daily_rows[0]))
        writer.writeheader()
        writer.writerows(daily_rows)
    missing_rows = [row for row in daily_rows
                    if max(row["missing_portfolio_weight"],
                           row["missing_benchmark_weight"]) > 1e-6]
    with (RESULTS / "missing_return_exposure.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(daily_rows[0]))
        writer.writeheader()
        writer.writerows(missing_rows)
    summary = []
    sensitivity = []
    groups = defaultdict(list)
    for row in daily_rows:
        groups[(row["strategy"], row["mode"], row["schedule"])].append(row)
    for (strategy, mode, schedule), rows in sorted(groups.items()):
        r = np.array([v["active_return"] for v in rows])
        te = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS))
        ann = float(np.mean(r) * TRADING_DAYS)
        if te <= 0:
            raise RuntimeError(f"Zero realized tracking error: {strategy}, {mode}, {schedule}")
        covered = np.array([v["active_return"] for v in rows
                            if max(v["missing_portfolio_weight"],
                                   v["missing_benchmark_weight"]) <= 1e-6])
        if len(covered) > 1:
            covered_te = float(np.std(covered, ddof=1) * np.sqrt(TRADING_DAYS))
            covered_return = float(np.mean(covered) * TRADING_DAYS)
            covered_ir = covered_return / covered_te if covered_te > 0 else float("nan")
        else:
            covered_te = covered_return = covered_ir = float("nan")
        sensitivity.append({
            "strategy": strategy, "mode": mode, "schedule": schedule,
            "n_days": len(rows), "fully_observed_days": len(covered),
            "zero_filled_days": len(rows) - len(covered),
            "fully_observed_annual_active_return": covered_return,
            "fully_observed_realized_tracking_error": covered_te,
            "fully_observed_information_ratio": covered_ir,
            "full_sample_information_ratio": ann / te,
        })
        cumulative = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.r_[1.0, cumulative])[1:]
        drawdown = float(np.min(cumulative / peak - 1))
        variant_for_tc = {"control_2": "equal_alpha", "method_2": "ridge"}.get(strategy)
        tc_values = []
        if mode == "mandate" and variant_for_tc:
            chosen_dates = {row["date"] for row in rows if row["rebalance"]}
            tc_values = [v["transfer_coefficient"] for v in transfers
                         if v["variant"] == variant_for_tc and v["date"] in chosen_dates
                         and np.isfinite(v["transfer_coefficient"])]
        summary.append({
            "strategy": strategy, "mode": mode, "schedule": schedule,
            "start": rows[0]["date"], "end": rows[-1]["date"],
            "n_days": len(rows), "annual_active_return": ann,
            "omitted_gap_days": len(omitted),
            "realized_tracking_error": te, "information_ratio": ann / te,
            "max_active_drawdown": drawdown,
            "annual_one_way_turnover": sum(v["turnover"] for v in rows) /
            (len(rows) / TRADING_DAYS),
            "positive_day_fraction": float(np.mean(r > 0)),
            "mean_predicted_te_at_rebalance": float(np.mean([
                model_risk[(strategy, mode, v["date"])] for v in rows if v["rebalance"]
            ])),
            "max_predicted_te_at_rebalance": max(
                model_risk[(strategy, mode, v["date"])]
                for v in rows if v["rebalance"]
            ),
            "zero_filled_days": len(rows) - len(covered),
            "max_missing_portfolio_weight": max(v["missing_portfolio_weight"]
                                                 for v in rows),
            "max_missing_benchmark_weight": max(v["missing_benchmark_weight"]
                                                 for v in rows),
            "mean_transfer_coefficient": float(np.mean(tc_values)) if tc_values else "",
        })
    with (RESULTS / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (RESULTS / "missing_return_sensitivity.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(sensitivity[0]))
        writer.writeheader()
        writer.writerows(sensitivity)

    _write_result_figures(groups, risk_rows, transfers, summary)
    coeff = pl.read_csv(DATA / "ridge_coefficients.csv")
    _write_report(summary, coeff)
    print("Wrote", RESULTS / "summary.csv")


def _write_report(summary: list[dict], coeff: pl.DataFrame) -> None:
    """Make a short controlled-English PDF from measured, complete results."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, Image, KeepTogether)

    target = RESULTS / "alpha_combination_report.pdf"
    doc = SimpleDocTemplate(str(target), pagesize=letter, rightMargin=48,
                            leftMargin=48, topMargin=44, bottomMargin=42)
    styles = getSampleStyleSheet()
    omitted_path = DATA / "omitted_dates.csv"
    with omitted_path.open() as file:
        omitted_rows = list(csv.DictReader(file))
    with (RESULTS / "missing_return_sensitivity.csv").open() as file:
        sensitivity = list(csv.DictReader(file))
    story = [Paragraph("Alpha combination: active portfolio test", styles["Title"]),
             Spacer(1, 10),
             Paragraph(f"Signal dates: {TEST_START.isoformat()} to {TEST_END.isoformat()}. "
                       "Each signal date uses the next market session's return. "
                       "The first ridge fit uses data from "
                       "January 2000 to June 2016. The model is fit again each month. "
                       "Each fit uses earlier signal dates only. We write theta for each "
                       "alpha coefficient. Beta names the stock market exposure.",
                       styles["BodyText"]),
             Paragraph(f"Data coverage: {len(omitted_rows)} dates with no risk model "
                       "are excluded from performance. Annual results use observed "
                       "dates only. See omitted_dates.csv for the exact dates.",
                       styles["BodyText"]),
             Spacer(1, 10),
             Paragraph("The total portfolio is the Russell 3000 benchmark plus the active "
                       "portfolio. The mandate sets a 2.5% predicted tracking error cap, "
                       "zero active beta, and long-only total holdings. The reference "
                       "removes the long-only rule. All other rules stay the same.",
                       styles["BodyText"]), Spacer(1, 12)]
    table_data = [["Method", "Trade", "Active return", "TE", "IR", "Turnover", "TC"]]
    labels = METHOD_NAMES
    method_style = styles["BodyText"].clone("MethodCell")
    method_style.fontSize = 8
    method_style.leading = 10
    for row in summary:
        if row["mode"] != "mandate":
            continue
        tc = row["mean_transfer_coefficient"]
        table_data.append([
            Paragraph(labels[row["strategy"]], method_style), row["schedule"],
            f"{100*row['annual_active_return']:.2f}%",
            f"{100*row['realized_tracking_error']:.2f}%",
            f"{row['information_ratio']:.2f}",
            f"{100*row['annual_one_way_turnover']:.1f}%",
            f"{tc:.2f}" if tc != "" else "n/a",
        ])
    table = Table(table_data, colWidths=[140, 48, 70, 53, 37, 67, 34], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15334B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CED7DE")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F7")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [table, Spacer(1, 11),
              Paragraph("IR is the annual mean active return divided by realized tracking "
                        "error. TC is the ratio of forecast active return per unit model risk "
                        "to the same ratio for the reference. TC does not apply to the "
                        "equal-portfolio mix.", styles["BodyText"]), Spacer(1, 10),
              Paragraph(f"The longest monthly ridge solve took "
                        f"{1000*coeff['fit_seconds'].max():.2f} ms. This is the solve time "
                        "after the input statistics were prepared. See the fit profile for "
                        "the full preparation time.", styles["BodyText"]),
              Spacer(1, 10)]
    daily_risks = [row for row in summary
                   if row["mode"] == "mandate" and row["schedule"] == "daily"]
    risk_text = "; ".join(
        f"{labels[row['strategy']]}: {100*row['max_predicted_te_at_rebalance']:.2f}%"
        for row in daily_risks
    )
    story += [Paragraph("The largest predicted tracking error of the daily target "
                        f"portfolios is {risk_text}. The cap is 2.5%.",
                        styles["BodyText"]), Spacer(1, 10)]
    realized_text = "; ".join(
        f"{labels[row['strategy']]}: {100*row['realized_tracking_error']:.2f}%"
        for row in daily_risks
    )
    story += [Paragraph("Realized tracking error is based on observed returns. "
                        f"For daily trades it is {realized_text}. "
                        "The predicted cap does not limit realized tracking error.",
                        styles["BodyText"]), Spacer(1, 10)]
    daily_sensitivity = [row for row in sensitivity
                         if row["mode"] == "mandate" and row["schedule"] == "daily"]
    coverage_text = "; ".join(
        f"{labels[row['strategy']]}: {row['zero_filled_days']} dates, "
        f"IR {float(row['fully_observed_information_ratio']):.2f}"
        for row in daily_sensitivity
    )
    story += [Paragraph("Some held stocks have no next-day return in the source table. "
                        "The main result sets these returns to 0%. The check that omits "
                        "all affected dates gives these daily mandate results: "
                        f"{coverage_text}. This check changes the sample. "
                        "It does not supply the missing returns. "
                        "See the exposure and sensitivity files for all dates and methods.",
                        styles["BodyText"]), Spacer(1, 10)]
    cap_path = RESULTS / "capped_stock_return_sensitivity.csv"
    if cap_path.exists():
        with cap_path.open() as file:
            cap_rows = list(csv.DictReader(file))
        cap_daily = [row for row in cap_rows
                     if row["mode"] == "mandate" and row["schedule"] == "daily"]
        cap_text = "; ".join(
            f"{labels[row['strategy']]}: {float(row['capped_information_ratio']):.2f}"
            for row in cap_daily
        )
        story += [Paragraph("Some one-session stock returns exceed 50%. A check "
                            "limits each stock return to 50% in either direction. "
                            f"The daily IR is then {cap_text}. "
                            "The check keeps the same dates and weights. The cap is a "
                            "test of sensitivity; it is not a correction to source data.",
                            styles["BodyText"]), Spacer(1, 10)]
    for name in ("all_portfolios_daily.png", "ridge_coefficients.png"):
        picture = Image(str(RESULTS / "figures" / name), width=6.9*inch,
                        height=3.45*inch)
        if name == "all_portfolios_daily.png":
            story += [KeepTogether([
                Paragraph("The performance chart shows the cumulative log return "
                          "of the total portfolio minus the cumulative log return "
                          "of the Russell 3000. Its unit is log points. Solid lines "
                          "follow the mandate. Dashed lines show the reference.",
                          styles["BodyText"]), Spacer(1, 5), picture,
            ]), Spacer(1, 10)]
        else:
            story += [picture, Spacer(1, 10)]
    if TEST_END < dt.date(2026, 6, 30):
        final_return = (" The final next-session return ends on 2025-10-16."
                        if TEST_END == dt.date(2025, 10, 15) else "")
        story += [Paragraph("This is a partial test. The shared research tables have a "
                            "data gap after the stated end date. Do not treat this "
                            f"report as the requested full-period result.{final_return}",
                            styles["BodyText"])]
    story += [Paragraph("The source is the existing sf-quant alpha table. Each usual "
                        "alpha is a signal z-score times 0.05 times Barra specific risk. "
                        "The one-day-forward result uses the package's lag-0 convention. "
                        "The test assumes that each signal is available at the signal-date close. "
                        "Confirm the time of publication before use. "
                        "The study does not include trading costs.", styles["BodyText"])]
    doc.build(story)


def report() -> None:
    """Sort the transfer series, redraw its chart, and regenerate the PDF."""
    transfer_path = RESULTS / "transfer_coefficients.csv"
    with transfer_path.open() as file:
        transfers = [{**row,
                      "date": dt.date.fromisoformat(row["date"]),
                      "transfer_coefficient": float(row["transfer_coefficient"])}
                     for row in csv.DictReader(file)]
    transfers.sort(key=lambda row: (row["variant"], row["date"]))
    with transfer_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(transfers[0]))
        writer.writeheader()
        writer.writerows(transfers)
    _write_transfer_chart(transfers)
    summary = pl.read_csv(RESULTS / "summary.csv").to_dicts()
    for row in summary:
        if row["mean_transfer_coefficient"] is None:
            row["mean_transfer_coefficient"] = ""
    coeff = pl.read_csv(DATA / "ridge_coefficients.csv")
    _write_report(summary, coeff)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "prepare", "fit", "inputs",
                                          "submit", "analyze", "report", "redraw-figures"))
    parser.add_argument("--dry-run", action="store_true", help="Print SLURM scripts without submission")
    parser.add_argument("--year", type=int, help="Limit submit to one test year")
    parser.add_argument("--variant", choices=BASE_VARIANTS,
                        help="Limit submit to one existing alpha variant")
    parser.add_argument("--mode", choices=tuple(MODES),
                        help="Limit submit to mandate or reference")
    parser.add_argument("--skip", action="append", default=[],
                        help="Skip a submitted variant:mode:year (repeatable)")
    args = parser.parse_args()
    {"check": check, "prepare": prepare, "fit": fit, "inputs": inputs,
     "submit": lambda: submit(args.dry_run, args.year, args.variant, args.mode,
                              tuple(args.skip)),
     "analyze": analyze, "report": report,
     "redraw-figures": redraw_figures}[args.stage]()


if __name__ == "__main__":
    main()
