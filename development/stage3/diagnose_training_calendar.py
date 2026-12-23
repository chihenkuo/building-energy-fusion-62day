"""Exploratory Jan-Jun-only calendar diagnostic; no fits or candidate predictions."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'
import hashlib
import json
import datetime
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SOURCE = RESEARCH / 'data_cache/train_month01_06.parquet'
IDS = HERE / 'preparation/full_clean_train_row_ids.npy'
DEST = HERE / 'calendar_transfer_diagnostic_v1'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(name, obj):
    with (DEST / name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)

def standardize(cells):
    """Common pooled weekday weights remove weekday-mix differences descriptively."""
    a = cells[cells.first_week].set_index('dow')
    b = cells[~cells.first_week].set_index('dow')
    common = a.index.intersection(b.index)
    if not len(common):
        return {'common_weekdays': 0, 'delta_zero_rate': None}
    a, b = a.loc[common], b.loc[common]
    w = (a.n + b.n).to_numpy(dtype='float64')
    w /= w.sum()
    za, zb = a.zeros.to_numpy() / a.n.to_numpy(), b.zeros.to_numpy() / b.n.to_numpy()
    return {'common_weekdays': len(common),
            'first_week_standardized_zero_rate': float(w @ za),
            'rest_standardized_zero_rate': float(w @ zb),
            'delta_zero_rate': float(w @ (za - zb)),
            'first_week_rows': int(a.n.sum()), 'rest_rows': int(b.n.sum())}

def main():
    DEST.mkdir(exist_ok=False)
    # Fix the scope before any energy-column decoding.
    protocol = {
        'status': 'EXPLORATORY_TRAIN_ONLY_NOT_MODEL_ADMISSION',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'motivation': 'Existing posthoc dev first-week error concentration suggests checking whether month-boundary patterns recur in the fitting period. This is an adaptively motivated diagnostic, not independent confirmation.',
        'source': str(SOURCE), 'source_sha256': sha(SOURCE),
        'id_sha256': sha(IDS), 'script_sha256': sha(__file__),
        'population': 'Fixed full-clean Jan-Jun9543337 IDs only. No extra target-based exclusions.',
        'contrast': 'Calendar days1-7 versus remaining observed days within each month/site/meter; all site-meter groups retained. Also standardize both groups to their pooled common weekday distribution.',
        'outcomes': ['fraction of observed meter_reading==0', 'mean native log1p reading'],
        'scope_limit': 'Association and training support only; no sensor-fault, holiday or shutdown attribution. No subgroup routing, new model, hyperparameter choice or inference on unseen periods.',
        'forbidden_reads': ['Jul-Aug targets', 'Sep-Dec targets', '2017/2018', 'candidate predictions/models'],
        'fits': 0,
    }
    assert protocol['id_sha256'] == '7bb7192310df1dfc7ed78e81dd7e104075dc5c6fccc16c4633eff9d45ac92d17'
    dump('protocol_before_decode.json', protocol)
    # Hand-calculated weekday oracle, including missing-weekday intersection.
    toy = pd.DataFrame({'dow': [0, 1, 0, 1], 'first_week': [True, True, False, False],
                        'n': [10, 10, 10, 10], 'zeros': [8, 2, 4, 2]})
    assert abs(standardize(toy)['delta_zero_rate'] - .2) < 1e-12
    assert standardize(toy.iloc[[0, 3]])['common_weekdays'] == 0
    columns = ['original_row_id', 'building_id', 'site_id', 'meter', 'timestamp', 'meter_reading']
    frame = pd.read_parquet(SOURCE, columns=columns)
    assert len(frame) == 9898185 and frame.original_row_id.is_unique
    assert frame.timestamp.ge('2016-01-01').all() and frame.timestamp.lt('2016-07-01').all()
    keep = ~(frame.building_id.eq(1099) | (frame.building_id.le(104) & frame.meter.eq(0) & frame.timestamp.lt('2016-05-20')))
    excluded = int((~keep).sum())
    frame = frame.loc[keep].sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(frame.original_row_id.to_numpy(), np.load(IDS, allow_pickle=False))
    assert len(frame) == 9543337
    y = frame.meter_reading.to_numpy(dtype='float32')
    assert np.isfinite(y).all() and (y >= 0).all()
    frame['month'] = frame.timestamp.dt.month.astype('int8')
    frame['dow'] = frame.timestamp.dt.dayofweek.astype('int8')
    frame['first_week'] = frame.timestamp.dt.day.le(7)
    frame['zero'] = (y == 0).astype('int8')
    frame['target_log'] = np.log1p(y).astype('float64')
    keys = ['month', 'site_id', 'meter', 'first_week']
    monthly = frame.groupby(keys, observed=True).agg(n=('zero', 'size'), zeros=('zero', 'sum'),
        log_sum=('target_log', 'sum'), buildings=('building_id', 'nunique')).reset_index()
    monthly['zero_rate'] = monthly.zeros / monthly.n
    monthly['mean_native_log'] = monthly.log_sum / monthly.n
    monthly.to_csv(DEST / 'by_month_site_meter.csv', index=False)
    weekday = frame.groupby(keys + ['dow'], observed=True).agg(n=('zero', 'size'), zeros=('zero', 'sum')).reset_index()
    weekday.to_csv(DEST / 'weekday_cells.csv', index=False)
    contrasts = []
    for (month, site, meter), cells in weekday.groupby(['month', 'site_id', 'meter'], observed=True):
        contrasts.append({'month': int(month), 'site_id': int(site), 'meter': int(meter), **standardize(cells)})
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(DEST / 'weekday_standardized.csv', index=False)
    # Preserve every site's consistency; no outcome-selected subset or inferential p-values.
    consistency = []
    for (site, meter), group in contrasts.groupby(['site_id', 'meter'], observed=True):
        valid = group.dropna(subset=['delta_zero_rate'])
        consistency.append({'site_id': int(site), 'meter': int(meter), 'available_months': len(valid),
            'all_seven_weekdays_months': int(valid.common_weekdays.eq(7).sum()),
            'months_first_week_higher': int(valid.delta_zero_rate.gt(0).sum()),
            'months_first_week_lower': int(valid.delta_zero_rate.lt(0).sum()),
            'equal_month_mean_delta': float(valid.delta_zero_rate.mean()) if len(valid) else None,
            'minimum_month_delta': float(valid.delta_zero_rate.min()) if len(valid) else None,
            'maximum_month_delta': float(valid.delta_zero_rate.max()) if len(valid) else None})
    pd.DataFrame(consistency).to_csv(DEST / 'all_site_meter_consistency.csv', index=False)
    assert int(monthly.n.sum()) == len(frame) and int(weekday.n.sum()) == len(frame)
    assert int(monthly.zeros.sum()) == int(frame.zero.sum()) == int(weekday.zeros.sum())
    assert sha(SOURCE) == protocol['source_sha256'] and sha(IDS) == protocol['id_sha256'] and sha(__file__) == protocol['script_sha256']
    summary = {'status': 'COMPLETED_EXPLORATORY_TRAIN_ONLY_DIAGNOSTIC', 'rows': len(frame), 'excluded_rows': excluded,
        'zeros': int(frame.zero.sum()), 'site_meter_groups': len(consistency),
        'monthly_contrast_cells': len(contrasts), 'all_counts_conserved': True,
        'independent_output_audit': False, 'scalar_standardization_checks_passed': True,
        'full_group_consistency': consistency,
        'no_model_admission': True, 'fits': 0, 'dev_or_sealed_energy_or_predictions_read': False,
        'output_sha256': {p.name: sha(p) for p in DEST.iterdir() if p.is_file()},
        'caveat': protocol['motivation'] + ' Month first-week contrast is diagnostic only, not evidence for a new algorithm.'}
    dump('summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('full_group_consistency', 'output_sha256')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
