"""Audit CRSP recovery of missing holding returns.

Never infer a return from a later available price or use zero as a fallback.
Map barrid to PERMNO using the contemporaneous CUSIP at the signal date;
require unique CUSIP mapping. Export every unresolved observation explicitly.
"""
import argparse
import json
from pathlib import Path
import polars as pl
import sf_quant.data as sfd
from sf_quant.data import _tables


def crsp(year, table):
    sfd.env(root=str(Path.home()), database='research')
    return getattr(_tables, table + '_table').scan(year).select('date', 'permno', 'cusip', 'ret')


def recover(folder, halt=True, only_year=None):
    summary = []
    for file in sorted(folder.glob('panel_*.parquet')):
        year = int(file.stem.split('_')[-1])
        if only_year is not None and year != only_year:
            continue
        timing = pl.scan_parquet(file).select('signal_date','execution_date','label_available_date').unique().filter(pl.col('label_available_date').is_not_null()).collect()
        paths = [folder / f'assets_{year}.parquet']
        if (folder / f'assets_{year+1}.parquet').exists():
            paths.append(folder / f'assets_{year+1}.parquet')
        assets = pl.scan_parquet(paths).select('date','barrid','return','in_universe','market_cap')
        execution = assets.filter(pl.col('in_universe') & (pl.col('market_cap') > 0)).select(
            pl.col('date').alias('execution_date'),'barrid','market_cap').join(timing.lazy(),on='execution_date',how='inner').with_columns(
            (pl.col('market_cap') / pl.col('market_cap').sum().over('execution_date')).alias('benchmark_weight'))
        future = assets.select(pl.col('date').alias('label_available_date'),'barrid',pl.col('return').alias('holding_return'))
        missing = execution.join(future,on=['label_available_date','barrid'],how='left',validate='m:1').filter(
            ~pl.col('holding_return').is_finite().fill_null(False)).select(
            'signal_date','execution_date','label_available_date','barrid','benchmark_weight').collect(engine='streaming')
        if not missing.height:
            summary.append({'year': year, 'missing': 0, 'recovered': 0, 'unresolved': 0})
            continue
        sfd.env(root=str(Path.home()), database='production')
        mapping = _tables.assets_table.scan(year).select(
            pl.col('date').alias('signal_date'), 'barrid',
            pl.col('cusip').str.slice(0, 8).alias('cusip8')).join(
                missing.lazy().select('signal_date', 'barrid').unique(), on=['signal_date', 'barrid'], how='inner').collect(engine='streaming')
        result = missing.join(mapping, on=['signal_date', 'barrid'], how='left', validate='m:1')
        errors = {}
        for table in ['crsp_v2_daily', 'crsp_daily']:
            try:
                # Mapping is taken at the signal date, not inferred from a
                # surviving security's current CUSIP or from future returns.
                link = crsp(year, table).select(
                    pl.col('date').alias('signal_date'), pl.col('cusip').str.slice(0, 8).alias('cusip8'), 'permno'
                ).join(mapping.lazy().select('signal_date', 'cusip8').unique(), on=['signal_date', 'cusip8'], how='inner').collect(engine='streaming')
                counts = link.group_by('signal_date', 'cusip8').agg(pl.col('permno').n_unique().alias('n_permnos'))
                link = link.join(counts, on=['signal_date', 'cusip8']).filter(pl.col('n_permnos') == 1).unique(['signal_date', 'cusip8']).drop('n_permnos')
                candidate = result.select('signal_date', 'label_available_date', 'barrid', 'cusip8').join(link, on=['signal_date', 'cusip8'], how='left', validate='m:1')
                dates = candidate['label_available_date'].unique().to_list()
                returns = []
                for target_year in sorted({d.year for d in dates}):
                    try:
                        returns.append(crsp(target_year, table).filter(pl.col('date').is_in(dates)).select(
                            pl.col('date').alias('label_available_date'), 'permno', pl.col('ret').alias(table + '_return')).collect(engine='streaming'))
                    except (FileNotFoundError, pl.exceptions.ComputeError) as exc:
                        errors[f'{table}_{target_year}'] = repr(exc)
                if not returns:
                    raise ValueError('No CRSP return partitions available for required dates')
                returns = pl.concat(returns)
                if returns.select('label_available_date', 'permno').is_duplicated().any():
                    raise ValueError('Duplicate date/PERMNO returns')
                candidate = candidate.join(returns, on=['label_available_date', 'permno'], how='left', validate='m:1').select(
                    'signal_date', 'label_available_date', 'barrid', pl.col('permno').alias(table + '_permno'), table + '_return')
                # CRSP legacy negative sentinel codes are not economic returns.
                candidate = candidate.with_columns(pl.when(
                    pl.col(table + '_return').is_finite() & (pl.col(table + '_return') >= -1)
                ).then(pl.col(table + '_return')).otherwise(None).alias(table + '_return'))
                result = result.join(candidate, on=['signal_date', 'label_available_date', 'barrid'], how='left', validate='1:1')
            except Exception as exc:
                errors[table] = repr(exc)
                result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias(table + '_return'))
        result = result.with_columns(pl.coalesce('crsp_v2_daily_return', 'crsp_daily_return').alias('recovered_return'))
        result = result.with_columns(pl.when(pl.col('recovered_return').is_not_null()).then(pl.lit('recovered')).otherwise(pl.lit('unresolved')).alias('status'))
        result.write_parquet(folder / f'return_recovery_{year}.parquet')
        result.write_csv(folder / f'return_recovery_{year}.csv')
        n = result['recovered_return'].is_not_null().sum()
        record = dict(year=year, missing=result.height, recovered=n, unresolved=result.height-n,
                      unresolved_benchmark_weight_sum=float(result.filter(pl.col('status')=='unresolved')['benchmark_weight'].sum()), errors=errors)
        summary.append(record)
        print(json.dumps(record), flush=True)
    report_file = folder / 'return_recovery_summary.json'
    if only_year is not None and report_file.exists():
        previous = json.loads(report_file.read_text())
        summary = sorted([r for r in previous if r['year'] != only_year] + summary, key=lambda r:r['year'])
    report_file.write_text(json.dumps(summary, indent=2))
    if halt and any(s['unresolved'] for s in summary):
        raise SystemExit('HALTED: unresolved stock returns remain. No portfolio performance calculated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--continue-audit', action='store_true')
    parser.add_argument('--year', type=int)
    args = parser.parse_args()
    recover(args.folder, halt=not args.continue_audit, only_year=args.year)
