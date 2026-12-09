"""Measure how extreme source stock returns affect the completed backtest.

This is a sensitivity check, not a replacement for the raw-return result.
It flags a signal date if any stock in that date's investable panel has an
absolute next-session return above 50%. It then recalculates the mean active
return, realized tracking error, and information ratio after omitting those
dates from each already-simulated strategy. The rule is intentionally broad:
even a stock with zero portfolio weight can flag a date.

Run this after ``experiment.py analyze`` with the same ALPHA_TEST_END and
ALPHA_RUN_NAME environment variables. It does not reoptimize or change any
main result file.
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

from config import METHOD_NAMES, TEST_END, TEST_START, TRADING_DAYS
from experiment import DATA, RESULTS, test_years


THRESHOLD = 0.50


def metrics(returns: list[float]) -> tuple[float, float, float]:
    """Return annual mean active return, realized TE, and IR."""
    values = np.asarray(returns, dtype=float)
    if len(values) < 2:
        raise ValueError("At least two returns are required")
    annual_return = float(np.mean(values) * TRADING_DAYS)
    te = float(np.std(values, ddof=1) * np.sqrt(TRADING_DAYS))
    return annual_return, te, annual_return / te if te > 0 else float("nan")


def main() -> None:
    """Scan point-in-time panel returns and write two tables plus one chart."""
    outliers = []
    for year in test_years():
        frame = (
            pl.scan_parquet(DATA / f"panel_{year}.parquet")
            .filter(pl.col("date").is_between(TEST_START, TEST_END))
            .group_by("date")
            .agg(
                pl.col("forward_return").abs().max().alias("largest_absolute_stock_return"),
                (pl.col("forward_return").abs() > THRESHOLD).sum().alias("n_extreme_stocks"),
            )
            .filter(pl.col("n_extreme_stocks") > 0)
            .collect()
        )
        outliers.extend(frame.iter_rows(named=True))
    outliers.sort(key=lambda row: row["date"])
    outlier_dates = {row["date"] for row in outliers}
    with (RESULTS / "return_outlier_dates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "date", "largest_absolute_stock_return", "n_extreme_stocks",
        ])
        writer.writeheader()
        writer.writerows(outliers)

    groups: dict[tuple[str, str, str], list[tuple[dt.date, float]]] = defaultdict(list)
    with (RESULTS / "daily_returns.csv").open() as file:
        for row in csv.DictReader(file):
            key = (row["strategy"], row["mode"], row["schedule"])
            groups[key].append((dt.date.fromisoformat(row["date"]),
                                float(row["active_return"])))
    if len(groups) != 12:
        raise RuntimeError(f"Expected 12 return series; found {len(groups)}")
    summary = []
    for (strategy, mode, schedule), series in sorted(groups.items()):
        full_return, full_te, full_ir = metrics([r for _, r in series])
        kept = [r for day, r in series if day not in outlier_dates]
        kept_return, kept_te, kept_ir = metrics(kept)
        summary.append({
            "strategy": strategy, "mode": mode, "schedule": schedule,
            "threshold_absolute_stock_return": THRESHOLD,
            "all_dates": len(series), "flagged_dates": len(series) - len(kept),
            "kept_dates": len(kept),
            "full_annual_active_return": full_return,
            "full_realized_tracking_error": full_te,
            "full_information_ratio": full_ir,
            "without_outlier_dates_annual_active_return": kept_return,
            "without_outlier_dates_realized_tracking_error": kept_te,
            "without_outlier_dates_information_ratio": kept_ir,
        })
    with (RESULTS / "return_outlier_sensitivity.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    selected = [row for row in summary if row["mode"] == "mandate"]
    locations = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(locations - 0.18, [r["full_information_ratio"] for r in selected],
           width=0.36, label="All dates", color="#2278B5")
    ax.bar(locations + 0.18,
           [r["without_outlier_dates_information_ratio"] for r in selected],
           width=0.36, label="Omit flagged dates", color="#D89025")
    tick_labels = [METHOD_NAMES[row["strategy"]].replace(" Alpha ", "\nAlpha ")
                   + "\n" + row["schedule"] for row in selected]
    ax.set_xticks(locations, tick_labels)
    ax.set(title="Information ratio sensitivity to stock returns above 50%",
           ylabel="Information ratio")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "return_outlier_sensitivity.png", dpi=220)
    plt.close(fig)
    print(f"Flagged {len(outlier_dates)} of {len(next(iter(groups.values())))} dates")


if __name__ == "__main__":
    main()
