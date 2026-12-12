"""Out-of-sample-only chart: selected V1, selected V2 and constant, test period only, all starting at 0."""
import json

import numpy as np
import polars as pl

from config import OUT, TEST_START


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = json.loads((OUT / "selection.json").read_text())
    lines = [(sel["selected_v1"], "Selected Version 1: eta=100, no pull"),
             (sel["selected_v2"], "Selected Version 2: eta=100, pull half-life 63 days"),
             ("constant", "Constant coefficients [1, 1, 1]")]
    stats = {r["strategy"]: r for r in pl.read_csv(OUT / "test_period_stats.csv").to_dicts()}
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for name, label in lines:
        d = pl.read_parquet(OUT / "strategies" / name / "daily.parquet").filter(
            pl.col("execution_date") >= TEST_START).sort("date")
        path = np.cumsum(np.log1p(d["portfolio_return"].to_numpy()) - np.log1p(d["benchmark_return"].to_numpy()))
        ir = stats[name]["information_ratio"]
        ax.plot(d["date"], path, lw=1.4, ls="--" if name == "constant" else "-", label=f"{label} (IR {ir:.2f})")
    ax.axhline(0, color="k", lw=.5)
    ax.set(title="Out-of-sample only (July 2015 - July 2025): cumulative active log return vs Russell 3000, gross",
           ylabel="Cumulative active log return")
    ax.legend(fontsize=9, loc="upper left"); fig.tight_layout()
    fig.savefig(OUT / "figures" / "out_of_sample_cumulative.png", dpi=200); plt.close(fig)
    print("COMPLETE oos", flush=True)


if __name__ == "__main__":
    main()
