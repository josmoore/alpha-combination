"""Point-in-time daily inputs, adapted from the 18 Nov Black-Litterman run.

Timing: scores and risk observed at close t (signal_date), trade at close t+1
(execution_date), earn the return ending at close t+2 (label_available_date).
Benchmark = execution-date cap weights of the sf-quant Russell 3000 universe.
Stocks without lagged beta/specific risk stay at benchmark weight (zero active weight).
A missing predicted alpha contributes 0 for that signal (neutral), as in earlier runs.
Missing returns: CRSP recovery first, otherwise 0% (user-approved convention).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
import sf_quant.data as sfd
from sf_quant.data import _tables
from sf_quant.data._factors import factors as sf_factors

from config import ALPHA_COLS, ALPHA_DIR, BAB_DIR, EXTRA_SIGS, HERE, JUNK, JUNK_DIR, PREP, SIG_DIR, SIGNALS


def calendar():
    days = pl.read_csv(HERE / "nyse_calendar.csv", try_parse_dates=True)["date"].to_list()
    return {d: i for i, d in enumerate(days)}


def valid_session(sd, ex, rd, cal):
    """Skip any day whose signal/execution/return dates are not consecutive NYSE sessions."""
    return (sd in cal and ex in cal and rd in cal
            and cal[ex] == cal[sd] + 1 and cal[rd] == cal[ex] + 1)


def panel_years():
    return sorted(int(p.stem.split("_")[-1]) for p in PREP.glob("panel_*.parquet"))


def read_panel(year):
    """Panel rows for one signal year with sf-quant predicted alphas joined (missing alpha -> null)."""
    panel = pl.read_parquet(PREP / f"panel_{year}.parquet", columns=[
        "signal_date", "execution_date", "label_available_date", "barrid", "predicted_beta", "specific_risk"])
    alphas = pl.read_parquet(ALPHA_DIR / f"alphas_{year}.parquet").rename({"date": "signal_date"})
    out = panel.join(alphas, on=["signal_date", "barrid"], how="left", validate="1:1")
    junk = JUNK_DIR / f"junk_{year}.parquet"
    if junk.exists():
        out = out.join(pl.read_parquet(junk), on=["signal_date", "barrid"], how="left", validate="1:1")
    else:
        out = out.with_columns(*[pl.lit(None, dtype=pl.Float64).alias(f"alpha_{j}") for j in JUNK])
    bab = BAB_DIR / f"bab_{year}.parquet"
    if bab.exists():
        out = out.join(pl.read_parquet(bab), on=["signal_date", "barrid"], how="left", validate="1:1")
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("alpha_bab"))
    for name in EXTRA_SIGS:
        f = SIG_DIR / name / f"{name}_{year}.parquet"
        if f.exists():
            out = out.join(pl.read_parquet(f), on=["signal_date", "barrid"], how="left", validate="1:1")
        else:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"alpha_{name}"))
    return out.sort("signal_date", "barrid")


class Days:
    def __init__(self):
        self.cal = calendar()

    @lru_cache(maxsize=3)
    def assets_year(self, year):
        data = pl.read_parquet(PREP / f"assets_{year}.parquet")
        return {g["date"][0]: g for g in data.partition_by("date", maintain_order=True)}

    @lru_cache(maxsize=3)
    def recovered_year(self, year):
        file = PREP / f"return_recovery_{year}.parquet"
        if not file.exists():
            return {}
        data = pl.read_parquet(file).filter(pl.col("recovered_return").is_not_null())
        return {(r["signal_date"], r["barrid"]): r["recovered_return"] for r in data.to_dicts()}

    def build(self, lag):
        """lag = one signal date's panel rows. Returns arrays for the optimizer."""
        sd, ex, rd = (lag[c][0] for c in ("signal_date", "execution_date", "label_available_date"))
        execution = self.assets_year(ex.year)[ex].filter(
            pl.col("in_universe") & (pl.col("market_cap") > 0)).sort("barrid")
        realized = self.assets_year(rd.year)[rd].select("barrid", pl.col("return").alias("realized_return"))
        full = execution.join(realized, on="barrid", how="left", validate="1:1").with_columns(
            (pl.col("market_cap") / pl.col("market_cap").sum()).alias("b"))
        candidates = full.select("barrid").join(
            lag.select("barrid", "predicted_beta", "specific_risk", *ALPHA_COLS), on="barrid", how="inner",
            validate="1:1").filter(pl.col("predicted_beta").is_finite() & pl.col("specific_risk").is_finite()
                                   & (pl.col("specific_risk") > 0)).sort("barrid")
        ids = full["barrid"].to_list()
        lookup = {v: i for i, v in enumerate(ids)}
        ii = np.array([lookup[v] for v in candidates["barrid"]])
        r = full["realized_return"].to_numpy().copy()
        missing = ~np.isfinite(r)
        repairs = self.recovered_year(sd.year)
        for i in np.flatnonzero(missing):
            v = repairs.get((sd, ids[i]))
            if v is not None:
                r[i] = v
        unresolved = ~np.isfinite(r)
        r[unresolved] = 0.0
        return dict(signal_date=sd, execution_date=ex, date=rd, ids=ids, ii=ii, candidates=candidates,
                    alphas=candidates.select(ALPHA_COLS).to_numpy(), beta=candidates["predicted_beta"].to_numpy(),
                    b=full["b"].to_numpy(), r=r, unresolved=int(unresolved.sum()))


class Risk:
    """Barra factor model from sf-quant tables (annual decimal units), one year cached."""

    @lru_cache(maxsize=2)
    def year(self, year):
        sfd.env(root=str(Path.home()), database="production")
        members = pl.scan_parquet(PREP / f"panel_{year}.parquet").select(pl.col("signal_date").alias("date"), "barrid")
        exposures = _tables.exposures_table.scan(year).join(members, on=["date", "barrid"], how="inner").collect(engine="streaming")
        covariances = _tables.covariances_table.scan(year).collect(engine="streaming")
        ed = {g["date"][0]: g for g in exposures.partition_by("date", maintain_order=True)}
        fd = {g["date"][0]: g for g in covariances.partition_by("date", maintain_order=True)}
        print("loaded risk year", year, flush=True)
        return ed, fd, list(sf_factors)

    def day(self, dt, candidates):
        ed, fd, factors = self.year(dt.year)
        if dt not in ed or dt not in fd:
            raise ValueError("missing risk date")
        x = candidates.select("barrid").join(ed[dt].drop("date").with_columns(pl.lit(True).alias("_m")),
                                             on="barrid", how="left", validate="1:1")
        if x["_m"].null_count():
            raise ValueError("missing stock exposure row")
        e = x.select(factors).fill_null(0).to_numpy()
        frame = fd[dt].filter(pl.col("factor_1").is_in(factors)).sort("factor_1")
        if frame["factor_1"].to_list() != factors:
            raise ValueError("factor ordering mismatch")
        upper = frame.select(factors).to_numpy()
        f = np.nan_to_num(np.where(np.isnan(upper), upper.T, upper), nan=0) / 100 ** 2  # triangular storage
        s = (candidates["specific_risk"].to_numpy() / 100) ** 2
        if not all(np.isfinite(v).all() for v in (e, f, s)) or (s <= 0).any():
            raise ValueError("invalid risk inputs")
        return e, f, s
