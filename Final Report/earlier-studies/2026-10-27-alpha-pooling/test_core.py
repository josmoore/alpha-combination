"""Small deterministic checks for the timing and holding calculations.

Run `python -m unittest test_core.py`.  These checks do not use production data
and do not replace the complete backtest and constraint audit.
"""

import datetime as dt
import unittest

import numpy as np
import polars as pl

from config import SIGNALS
from experiment import (_cumulative_log_relative_return,
                        _monthly_sufficient_statistics, _simulate)


class TimingAndHoldTests(unittest.TestCase):
    def test_log_chart_measures_relative_compound_wealth(self) -> None:
        rows = [
            {"portfolio_return": .10, "benchmark_return": .05},
            {"portfolio_return": -.05, "benchmark_return": -.02},
        ]
        actual = _cumulative_log_relative_return(rows)
        self.assertAlmostEqual(actual[0], np.log(1.10 / 1.05))
        self.assertAlmostEqual(actual[1], np.log((1.10 * .95) / (1.05 * .98)))

    def test_monthly_regression_statistics_use_date_demeaned_returns(self) -> None:
        day = dt.date(2016, 6, 29)
        final_day = dt.date(2016, 6, 30)
        frame = pl.DataFrame({
            "date": [day, day, final_day, final_day],
            "barrid": ["a", "b", "a", "b"],
            "forward_return": [0.01, -0.01, 1.0, -1.0],
            **{name: [0.1, -0.1, 1.0, -1.0] for name in SIGNALS},
        })
        gram, xy, count = _monthly_sufficient_statistics(frame)["2016-06"]
        self.assertEqual(count, 2)
        self.assertAlmostEqual(float(gram[0, 0]), 0.02)
        self.assertAlmostEqual(float(xy[0]), 0.002)

    def test_weekly_total_holdings_drift_before_next_trade(self) -> None:
        friday = dt.date(2016, 7, 1)
        tuesday = dt.date(2016, 7, 5)
        wednesday = dt.date(2016, 7, 6)
        benchmark = {day: {"a": .5, "b": .5} for day in (friday, tuesday, wednesday)}
        active = {day: {"a": .1, "b": -.1} for day in (friday, tuesday, wednesday)}
        returns = {
            friday: {"a": .1, "b": 0.0},
            tuesday: {"a": 0.0, "b": 0.0},
            wednesday: {"a": 0.0, "b": 0.0},
        }
        rows = _simulate("control_1", "mandate", "weekly", active,
                         benchmark, returns)
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0]["rebalance"])
        self.assertFalse(rows[1]["rebalance"])
        self.assertAlmostEqual(rows[0]["active_return"], .01)
        self.assertTrue(np.isfinite(rows[1]["active_return"]))

    def test_gap_starts_new_observed_weekly_segment(self) -> None:
        before = dt.date(2025, 7, 3)
        after = dt.date(2025, 7, 24)
        benchmark = {day: {"a": .5, "b": .5} for day in (before, after)}
        active = {day: {"a": .1, "b": -.1} for day in (before, after)}
        returns = {day: {"a": 0.0, "b": 0.0} for day in (before, after)}
        rows = _simulate("control_1", "mandate", "weekly", active,
                         benchmark, returns)
        self.assertTrue(rows[1]["rebalance"])
        self.assertEqual(rows[1]["turnover"], 0.0)

    def test_missing_stock_return_is_zero_with_exposure_recorded(self) -> None:
        day = dt.date(2016, 7, 1)
        rows = _simulate(
            "control_2", "mandate", "daily",
            {day: {"a": .1, "b": -.1}},
            {day: {"a": .5, "b": .5}},
            {day: {"b": .02}},
        )
        self.assertAlmostEqual(rows[0]["portfolio_return"], .008)
        self.assertAlmostEqual(rows[0]["benchmark_return"], .01)
        self.assertAlmostEqual(rows[0]["missing_portfolio_weight"], .6)
        self.assertAlmostEqual(rows[0]["missing_benchmark_weight"], .5)


if __name__ == "__main__":
    unittest.main()
