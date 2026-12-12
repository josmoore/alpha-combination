"""Slide table: one row per core-3 backtest (AMRW chosen eta and Equal-Alpha), train through 2014 / 2019."""
import pandas as pd
fx = lambda v: f"{v + 0:.2f}".replace("-0.00", "0.00")
from pathlib import Path
from tables_local import draw   # reuses the table renderer (also rebuilds the other slide tables)
R = Path(__file__).parent / "results"; D = R / "charts"
S = pd.read_csv(R / "report/train_test_stats_core3.csv"); W = pd.read_csv(R / "report/amrw_walk_forward.csv")
FL = {"daily": "Daily", "weekly": "Weekly (5 sessions)", "semimonthly": "Twice a month", "monthly": "Monthly"}
SPL = {2015: ("train 2000-2014 / test 2015-2025", "2000–2014", "2015–2025"), 2020: ("train 2000-2019 / test 2020-2025", "2000–2019", "2020–2025")}
g = lambda name, sp, part, col: S[(S.strategy == name) & (S.split == sp) & (S.part == part)][col].iloc[0]
rows = []
for sp, (lab, tr, te) in SPL.items():
    for f, fl in FL.items():
        eta = W[(W.freq == f) & (W.set == "core3") & (W.split == lab)]["chosen_eta"].iloc[0]
        a, e = f"amrw_core3_{f}_eta{eta:g}", f"eq_core3_{f}"
        rows.append({"Train → test": f"{tr} → {te}", "Rebalance": fl, "AMRW η": f"{eta:g}",
                     "AMRW IR\ntrain": fx(g(a, sp, 'train', 'ir_daily')), "AMRW IR\ntest": fx(g(a, sp, 'test', 'ir_daily')),
                     "Equal-Alpha IR\ntrain": fx(g(e, sp, 'train', 'ir_daily')), "Equal-Alpha IR\ntest": fx(g(e, sp, 'test', 'ir_daily')),
                     "AMRW realized TE\ntrain / test": f"{100*g(a, sp, 'train', 'realized_te'):.1f}% / {100*g(a, sp, 'test', 'realized_te'):.1f}%",
                     "Equal-Alpha realized TE\ntrain / test": f"{100*g(e, sp, 'train', 'realized_te'):.1f}% / {100*g(e, sp, 'test', 'realized_te'):.1f}%",
                     "AMRW avg daily\nturnover (test)": f"{100*g(a, sp, 'test', 'annual_turnover')/252:.1f}%",
                     "Equal-Alpha avg daily\nturnover (test)": f"{100*g(e, sp, 'test', 'annual_turnover')/252:.1f}%"})
draw(pd.DataFrame(rows), D / "slide_table_train_test_core3.png", "AMRW vs Equal-Alpha Pooling by backtest: training and test results (core 3 signals)",
     "AMRW V1 with η chosen on training IR from {30, 100, 300, 1000}; AMRW and Equal-Alpha both start Jan 2000. Gross of costs, 2.5% predicted TE target. "
     "IR from daily active returns. Avg daily turnover = one-way turnover per trading day as % of portfolio, averaged over all test days.",
     bold=lambda i: i < 4)
print("ok")
