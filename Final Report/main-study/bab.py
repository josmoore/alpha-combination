"""Betting-against-beta alpha (7 Dec 2026). Loads sf-quant's 'beta' alpha for 2000-2025 into results/bab/bab_{year}.parquet
as alpha_bab, oriented so that it FAVORS LOW-BETA stocks (betting against beta): if its average cross-sectional rank
correlation with Barra predicted beta is positive, the sign is flipped. Also reports its scale vs the core alphas
(sd of alpha / specific_risk; core alphas are ~0.0005). Writes results/bab/bab_meta.json."""
import json
from datetime import date

import numpy as np
import polars as pl
import sf_quant.data as sfd
from pathlib import Path

from config import BAB_DIR, DATA_START, END, PREP
from data import panel_years


def rank_corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 100:
        return np.nan
    ra = np.argsort(np.argsort(a[m])); rb = np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def stage_bab():
    sfd.env(root=str(Path.home()), database="production")
    BAB_DIR.mkdir(parents=True, exist_ok=True)
    frames, corr, scale = {}, [], []
    for y in [y for y in panel_years() if DATA_START.year <= y <= END.year]:
        a = sfd.load_alphas(date(y, 1, 1), date(y, 12, 31), names=["beta"])
        value = [c for c in a.columns if c not in ("date", "barrid", "signal_name") and a.schema[c].is_numeric()]
        assert len(value) == 1, a.columns
        a = a.select(pl.col("date").alias("signal_date"), "barrid", pl.col(value[0]).cast(pl.Float64).alias("alpha_bab"))
        assert not a.select("signal_date", "barrid").is_duplicated().any(), y
        p = pl.read_parquet(PREP / f"panel_{y}.parquet", columns=["signal_date", "barrid", "predicted_beta", "specific_risk"])
        j = a.join(p, on=["signal_date", "barrid"], how="inner")
        for g in j.partition_by("signal_date")[::10]:                    # every 10th date is plenty
            corr.append(rank_corr(g["alpha_bab"].to_numpy(), g["predicted_beta"].to_numpy()))
            q = (g["alpha_bab"] / g["specific_risk"]).to_numpy()
            scale.append(float(np.nanstd(q[np.isfinite(q)])))
        frames[y] = a
        print("bab loaded", y, a.height, flush=True)
    c = float(np.nanmean(corr))
    sign = -1.0 if c > 0 else 1.0
    for y, a in frames.items():
        a.with_columns(pl.col("alpha_bab") * sign).write_parquet(BAB_DIR / f"bab_{y}.parquet")
    meta = dict(raw_mean_rank_corr_with_predicted_beta=c, sign_applied=sign,
                oriented_mean_rank_corr=c * sign, mean_sd_alpha_over_specific_risk=float(np.nanmean(scale)))
    (BAB_DIR / "bab_meta.json").write_text(json.dumps(meta, indent=2))
    print("BAB", meta, flush=True)
