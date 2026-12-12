"""Revalue daily active portfolios after limiting single-stock returns.

This check keeps every test date and every optimized weight. It clips each
one-session stock return to [-50%, +50%] for the valuation only. For daily
rebalancing, active return equals the active weights times next-session stock
returns, so the capped return can be computed without another optimization.
The raw-value calculation must reproduce ``daily_returns.csv`` before the
sensitivity is accepted. Weekly holdings drift, so this script covers daily
rebalancing only. The cap is an illustrative stress check, not a correction
to the source return table.
"""

from __future__ import annotations

import csv
import datetime as dt
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from config import METHOD_NAMES, SIGNALS, TEST_END, TEST_START, TRADING_DAYS
from experiment import DATA, RESULTS, WEIGHTS, MODES, test_years


CAP = 0.50


def metrics(values: list[float]) -> tuple[float, float, float]:
    """Calculate annual mean active return, realized TE, and IR."""
    array = np.asarray(values, dtype=float)
    annual_return = float(np.mean(array) * TRADING_DAYS)
    te = float(np.std(array, ddof=1) * np.sqrt(TRADING_DAYS))
    return annual_return, te, annual_return / te if te > 0 else float("nan")


def main() -> None:
    """Write a source-return-cap sensitivity table, date file, and PNG."""
    recalculated: dict[tuple[str, str, dt.date], tuple[float, float]] = {}
    for year in test_years():
        returns = (
            pl.read_parquet(DATA / f"returns_{year}.parquet")
            .filter(pl.col("date").is_between(TEST_START, TEST_END))
            .select("date", "barrid", pl.col("forward_return").alias("raw_return"))
        )
        member_results: dict[str, list[pl.DataFrame]] = defaultdict(list)
        for mode in MODES:
            variants = [f"signal_{name}" for name in SIGNALS] + ["equal_alpha", "ridge"]
            for variant in variants:
                weights = pl.read_parquet(
                    WEIGHTS / f"{variant}_{mode}" / f"{year}.parquet"
                )
                values = (
                    weights.join(returns, on=["date", "barrid"], how="left")
                    .with_columns(pl.col("raw_return").fill_null(0.0).fill_nan(0.0))
                    .group_by("date")
                    .agg(
                        (pl.col("weight") * pl.col("raw_return")).sum().alias("raw_active"),
                        (pl.col("weight") *
                         pl.col("raw_return").clip(-CAP, CAP)).sum().alias("capped_active"),
                    )
                )
                if variant.startswith("signal_"):
                    member_results[mode].append(values)
                else:
                    strategy = "control_2" if variant == "equal_alpha" else "method_2"
                    for row in values.iter_rows(named=True):
                        recalculated[(strategy, mode, row["date"])] = (
                            row["raw_active"], row["capped_active"]
                        )
            members = pl.concat(member_results[mode]).group_by("date").agg(
                (pl.col("raw_active").sum() / len(SIGNALS)).alias("raw_active"),
                (pl.col("capped_active").sum() / len(SIGNALS)).alias("capped_active"),
            )
            for row in members.iter_rows(named=True):
                recalculated[("control_1", mode, row["date"])] = (
                    row["raw_active"], row["capped_active"]
                )
        print(f"Return cap check: {year}", flush=True)

    dated_rows = []
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (RESULTS / "daily_returns.csv").open() as file:
        for row in csv.DictReader(file):
            if row["schedule"] != "daily":
                continue
            day = dt.date.fromisoformat(row["date"])
            key = (row["strategy"], row["mode"], day)
            if key not in recalculated:
                raise RuntimeError(f"No capped return for {key}")
            raw, capped = recalculated[key]
            reported = float(row["active_return"])
            if abs(raw - reported) > 1e-7:
                raise RuntimeError(f"Raw return does not reproduce main result: {key}")
            record = {"date": day, "strategy": key[0], "mode": key[1],
                      "reported_active_return": reported,
                      "capped_active_return": capped,
                      "change_from_cap": capped - reported}
            dated_rows.append(record)
            groups[(key[0], key[1])].append(record)
    with (RESULTS / "capped_stock_return_daily_returns.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dated_rows[0]))
        writer.writeheader()
        writer.writerows(dated_rows)

    summary = []
    for (strategy, mode), rows in sorted(groups.items()):
        original = metrics([r["reported_active_return"] for r in rows])
        capped = metrics([r["capped_active_return"] for r in rows])
        summary.append({
            "strategy": strategy, "mode": mode, "schedule": "daily",
            "stock_return_cap": CAP, "n_days": len(rows),
            "changed_days": sum(abs(r["change_from_cap"]) > 1e-8 for r in rows),
            "full_annual_active_return": original[0],
            "full_realized_tracking_error": original[1],
            "full_information_ratio": original[2],
            "capped_annual_active_return": capped[0],
            "capped_realized_tracking_error": capped[1],
            "capped_information_ratio": capped[2],
        })
    with (RESULTS / "capped_stock_return_sensitivity.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    selected = [row for row in summary if row["mode"] == "mandate"]
    positions = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(positions - .18, [r["full_information_ratio"] for r in selected],
           width=.36, label="Source returns", color="#2278B5")
    ax.bar(positions + .18, [r["capped_information_ratio"] for r in selected],
           width=.36, label="50% stock return cap", color="#D89025")
    ax.set_xticks(positions, [METHOD_NAMES[r["strategy"]] for r in selected])
    ax.set(title="Daily information ratio with a stock-return cap",
           ylabel="Information ratio")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "capped_stock_return_sensitivity.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
