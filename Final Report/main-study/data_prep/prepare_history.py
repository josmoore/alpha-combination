"""Prepare dated sf-quant inputs and delayed signal performance in Slurm.

No missing holding return is replaced with zero.
Missing/invalid dates and scores are exported explicitly for review.
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import sf_quant.data as sfd
from sf_quant.data import _tables
from bl_math import SIGNALS, orthogonal_scores, view_portfolios

HERE = Path(__file__).resolve().parent
COLS = ['date', 'barrid', 'in_universe', 'market_cap', 'return', 'predicted_beta', 'specific_risk']


def load_assets(year, database):
    sfd.env(root=str(Path.home()), database=database)
    return _tables.assets_table.scan(year).select(COLS).collect(engine='streaming')


def prepare(first, last, assets_database, scores_database, output):
    output.mkdir(parents=True, exist_ok=True)
    audits, performance = [], []
    for year in range(first, last + 1):
        print('Preparing', year, flush=True)
        assets = load_assets(year, assets_database).sort('date', 'barrid')
        if assets.select('date', 'barrid').is_duplicated().any():
            raise ValueError(f'Duplicate asset identifiers: {year}')
        returns = assets.select('date', 'barrid', (pl.col('return') / 100).alias('holding_return'))
        try:
            extra = load_assets(year + 1, assets_database).filter(pl.col('date') < date(year + 1, 1, 15))
            returns = pl.concat([returns, extra.select('date', 'barrid', (pl.col('return') / 100).alias('holding_return'))])
        except (FileNotFoundError, pl.exceptions.ComputeError):
            pass
        days = returns['date'].unique().sort().to_list()
        timing = pl.DataFrame({'signal_date': days[:-2], 'execution_date': days[1:-1], 'label_available_date': days[2:]})
        # A calendar-gap flag is retained; absent daily returns must never be
        # interpreted as cumulative returns spanning that gap.
        timing = timing.with_columns(
            (pl.col('execution_date') - pl.col('signal_date')).dt.total_days().alias('execution_calendar_gap'),
            (pl.col('label_available_date') - pl.col('execution_date')).dt.total_days().alias('holding_calendar_gap'))
        sfd.env(root=str(Path.home()), database=scores_database)
        scores = sfd.load_scores(date(year, 1, 1), date(year, 12, 31), names=list(SIGNALS))
        if scores.select('date', 'barrid', 'signal_name').is_duplicated().any():
            raise ValueError(f'Duplicate signal identifiers: {year}')
        scores = scores.pivot(on='signal_name', index=['date', 'barrid'], values='score')
        for signal in SIGNALS:
            if signal not in scores.columns:
                scores = scores.with_columns(pl.lit(None, dtype=pl.Float64).alias(signal))
        panel = assets.filter(pl.col('in_universe')).join(scores, on=['date', 'barrid'], how='left', validate='1:1')
        panel = panel.rename({'date': 'signal_date'}).join(timing, on='signal_date', how='left', validate='m:1')
        panel = panel.with_columns((pl.col('market_cap') / pl.col('market_cap').sum().over('signal_date')).alias('benchmark_weight'))
        panel = panel.join(returns.rename({'date': 'label_available_date'}), on=['label_available_date', 'barrid'], how='left', validate='m:1').sort('signal_date', 'barrid')
        panel.write_parquet(output / f'panel_{year}.parquet')
        # Keep all stocks' realized returns, including names leaving the index,
        # available to the holdings simulator. Store one compact annual file.
        assets.select('date', 'barrid', (pl.col('return') / 100).alias('return'),
                      'in_universe', 'market_cap', 'predicted_beta', 'specific_risk').write_parquet(output / f'assets_{year}.parquet')
        for day in panel.partition_by('signal_date', maintain_order=True):
            dt = day['signal_date'][0]
            row = {'signal_date': dt, 'execution_date': day['execution_date'][0],
                   'label_available_date': day['label_available_date'][0], 'stocks': day.height,
                   'missing_holding_returns': int((~np.isfinite(day['holding_return'].to_numpy())).sum()),
                   'execution_calendar_gap': day['execution_calendar_gap'][0],
                   'holding_calendar_gap': day['holding_calendar_gap'][0]}
            try:
                z, residual_audit, missing = orthogonal_scores(day.select(SIGNALS).to_numpy())
                p = view_portfolios(z, day['predicted_beta'].to_numpy())
                for name, count in zip(SIGNALS, missing):
                    row[f'{name}_missing_scores'] = int(count)
                for audit in residual_audit:
                    row[audit['signal'] + '_before_corr'] = audit['before_corr']
                    row[audit['signal'] + '_after_corr'] = audit['after_corr']
                r = day['holding_return'].to_numpy()
                if not np.isfinite(r).all():
                    row['status'] = 'missing_holding_returns'
                elif row['holding_calendar_gap'] is None or row['holding_calendar_gap'] > 4:
                    row['status'] = 'calendar_gap_requires_review'
                else:
                    row['status'] = 'ok'
                    performance.append({'signal_date': dt, 'execution_date': row['execution_date'],
                                        'label_available_date': row['label_available_date'], **dict(zip(SIGNALS, p @ r))})
            except (ValueError, np.linalg.LinAlgError) as exc:
                row['status'] = str(exc)
            audits.append(row)
        pl.DataFrame(audits, infer_schema_length=None).write_parquet(output / 'preparation_audit.parquet')
        if performance:
            pl.DataFrame(performance).write_parquet(output / 'signal_performance.parquet')
        print('Prepared', year, 'rows', panel.height, 'valid signal-performance days so far', len(performance), flush=True)
    metadata = dict(first=first, last=last, assets_database=assets_database, scores_database=scores_database,
                    stock_return_units='daily decimal; raw sf-quant return divided by 100',
                    execution='score at t close; execute t+1 close; first earned return t+2',
                    missing_returns='not imputed; flagged for explicit resolution',
                    missing_scores='neutral standardized score after pairwise residualization; counts exported',
                    benchmark='dated market-cap weights of sf-quant in_universe; reconstructed Russell universe proxy')
    (output / 'preparation_metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', type=int, default=2000)
    parser.add_argument('--last', type=int, default=date.today().year)
    parser.add_argument('--assets-database', default='production')
    parser.add_argument('--scores-database', default='production')
    parser.add_argument('--output', type=Path, default=HERE / 'prepared')
    args = parser.parse_args()
    prepare(args.first, args.last, args.assets_database, args.scores_database, args.output)
