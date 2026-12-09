"""Slide tables from results/report/*.csv (runs locally; no parquet needed)."""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).parent / "results"; D = R / "charts"
P = pd.read_csv(R / "report/performance.csv"); W = pd.read_csv(R / "report/amrw_walk_forward.csv")
SET = {"core3": "Core 3", "plus_mom": "Core 3 + Mom", "plus_mom_rev": "Core 3 + Mom + Rev"}
WL = {"roll5y": "5-yr rolling", "decay3y": "3-yr half-life", "expanding": "Expanding"}


def draw(df, path, title, note, bold=None):
    widths = [max(len(str(c).split("\n")[0]) if "\n" not in str(c) else max(len(x) for x in str(c).split("\n")),
                  df[c].astype(str).str.len().max()) for c in df.columns]
    widths = [w + 4 for w in widths]
    tot = sum(widths); cw = [w / tot for w in widths]
    fig, ax = plt.subplots(figsize=(0.13 * tot + 1, 0.55 + 0.36 * (len(df) + 2))); ax.axis("off")
    t = ax.table(cellText=df.values.tolist(), colLabels=list(df.columns), loc="center", cellLoc="center", colWidths=cw)
    t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 1.75)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#1f2d3d"); cell.get_text().set_color("white"); cell.get_text().set_weight("bold")
            cell.set_height(cell.get_height() * 1.6)
        elif bold and bold(r - 1):
            cell.set_facecolor("#f3f7fb")
    ax.set_title(title, fontsize=14, weight="bold", loc="left")
    ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=9.5, color="#555", va="top")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)


f2 = lambda x: "" if pd.isna(x) else f"{x:.2f}"
pc = lambda x: "" if pd.isna(x) else f"{100*x:+.2f}%"
for freq in ("daily", "monthly"):
    rows = []
    names = [f"eq_core3_{freq}"] + [f"reg_{freq}_{m}_{w}" for w in WL for m in ("ols", "ridge")]
    for n in names:
        q = P[P.strategy == n].set_index("period")
        g = lambda per, col: q.loc[per, col] if per in q.index else None
        lab = "Equal-Alpha Pooling" if n.startswith("eq") else f"{WL[n.split('_')[3]]}, {'OLS' if n.split('_')[2]=='ols' else 'ridge'}"
        rows.append({"Method": lab, "IR\n2005–25": f2(g("2005-2025", "ir_daily")), "Active\nreturn / yr": pc(g("2005-2025", "annual_active_return")),
                     "Realized\nTE": f"{100*g('2005-2025','realized_te'):.2f}%", "Turnover\n/ yr": f"{g('2005-2025','annual_turnover'):.0f}×",
                     "IR\n2005–09": f2(g("2005-2009", "ir_daily")), "IR\n2010–14": f2(g("2010-2014", "ir_daily")),
                     "IR\n2015–19": f2(g("2015-2019", "ir_daily")), "IR\n2020–25": f2(g("2020-2025", "ir_daily"))})
    draw(pd.DataFrame(rows), D / f"slide_table_regression_{freq}.png",
         f"Regression-weighted portfolios vs Equal-Alpha Pooling, {freq} rebalancing",
         "Gross of trading costs. 2.5% predicted TE target, zero active beta, long-only. IR from daily active returns. Signals: Barra momentum, Barra reversal, ivol.",
         bold=lambda i: i == 0)

rows = []
for _, r in W.iterrows():
    sp = r["split"].replace("train ", "").replace(" / test ", " → ")
    rows.append({"Rebalance": r["freq"].capitalize(), "Signals": SET[r["set"]], "Train → test": sp,
                 "Chosen η": f"{r['chosen_eta']:g}", "Train IR\nrange over η": f"{min(r[c] for c in W.columns if c.startswith('train_ir')):.2f}–{max(r[c] for c in W.columns if c.startswith('train_ir')):.2f}",
                 "AMRW\ntest IR": f2(r["test_ir_daily"]), "Equal-Alpha\ntest IR": f2(r["eq_test_ir_daily"]),
                 "AMRW −\nEqual-Alpha / yr": pc(r["diff_annual"]), "t-stat\n(NW)": f2(r["diff_t_nw"]),
                 "AMRW\nrealized TE": f"{100*r['test_realized_te']:.1f}%"})
draw(pd.DataFrame(rows), D / "slide_table_amrw_walk_forward.png", "AMRW V1 walk-forward: η chosen on training IR, then tested out of sample",
     "η grid {30, 100, 300, 1000}; start from equal alphas in Jan 2000. Gross of costs, 2.5% TE target. Core 3 = Barra momentum, Barra reversal, ivol; Mom/Rev = standard momentum/reversal.",
     bold=lambda i: rows[i]["Signals"] == "Core 3")
print("ok")

# frequency comparison, core 3 signals
FL = {"daily": "Daily", "weekly": "Weekly (5 sessions)", "semimonthly": "Twice a month", "monthly": "Monthly"}
rows = []
for f in FL:
    e = P[P.strategy == f"eq_core3_{f}"].set_index("period")
    ws = W[(W.freq == f) & (W.set == "core3")].set_index("split")
    r = {"Rebalance": FL[f], "Equal-Alpha IR\n2000–25": f2(e.loc["2000-2025", "ir_daily"]),
         "Turnover / yr\nEqual-Alpha": f"{e.loc['2000-2025', 'annual_turnover']:.0f}×"}
    for split, lab in (("train 2000-2009 / test 2010-2025", "2010–25"), ("train 2000-2014 / test 2015-2025", "2015–25"),
                       ("train 2000-2019 / test 2020-2025", "2020–25")):
        x = ws.loc[split]
        r[f"Test {lab}\nAMRW / Equal-Alpha IR"] = f"{x['test_ir_daily']:.2f} / {x['eq_test_ir_daily']:.2f}"
        r[f"Test {lab}\ndiff / yr (t)"] = f"{100*x['diff_annual']:+.2f}% ({x['diff_t_nw']:.1f})"
    a = P[(P.strategy == f"amrw_core3_{f}_eta300") & (P.period == "2000-2025")].iloc[0]
    r["Turnover / yr\nAMRW"] = f"{a['annual_turnover']:.0f}×"
    rows.append(r)
draw(pd.DataFrame(rows), D / "slide_table_frequency_comparison.png", "AMRW vs Equal-Alpha Pooling by rebalancing frequency (core 3 signals)",
     "AMRW V1, η chosen on training IR from {30, 100, 300, 1000}; test IR = out-of-sample. Gross of costs, 2.5% TE target. t = Newey-West t-stat of the daily return difference.")
print("frequency table ok")
