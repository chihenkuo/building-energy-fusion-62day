"""Exploratory training-only paired federal-holiday association, no model fits."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2)
pa.set_io_thread_count(2)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'data_cache/train_month01_06.parquet'
IDS = HERE / 'preparation/full_clean_train_row_ids.npy'
MAPPING = ROOT / 'reference_sources/bdg2_mapping/building_site_mapping.csv'
DEST = HERE / 'holiday_training_diagnostic_v1'
HOLIDAYS = {'2016-01-01': 'New Year', '2016-01-18': 'Martin Luther King Jr',
            '2016-02-15': 'Washington Birthday', '2016-05-30': 'Memorial Day'}
OFFSETS = (-14, -7, 7, 14)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write(name, value):
    with (DEST / name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def matched_event(frame, day):
    keys = ['building_id', 'site_id', 'meter', 'timestamp']
    day = pd.Timestamp(day)
    dates = frame.timestamp.dt.normalize()
    holiday = frame.loc[dates.eq(day), keys + ['zero', 'target_log']].copy()
    controls = []
    for offset in OFFSETS:
        control_day = day + pd.Timedelta(days=offset)
        if control_day.strftime('%Y-%m-%d') in HOLIDAYS:
            continue
        part = frame.loc[dates.eq(control_day), keys + ['zero', 'target_log']].copy()
        part['timestamp'] -= pd.Timedelta(days=offset)
        controls.append(part)
    reference = pd.concat(controls).groupby(keys, observed=True).agg(
        control_count=('zero', 'size'), control_zero=('zero', 'mean'), control_log=('target_log', 'mean')).reset_index()
    paired = holiday.merge(reference, on=keys, how='left', validate='one_to_one')
    paired = paired.loc[paired.control_count.ge(2)].copy()
    paired['delta_zero'] = paired.zero - paired.control_zero
    paired['delta_log'] = paired.target_log - paired.control_log
    paired['holiday'] = day.strftime('%Y-%m-%d')
    return paired, len(holiday)


def toy_check():
    # Same building/hour, different same-weekday dates. Mean of 0 and 1 is .5.
    toy = pd.DataFrame({'building_id': [1, 1, 1], 'site_id': [3, 3, 3], 'meter': [0, 0, 0],
                        'timestamp': pd.to_datetime(['2016-02-15 12:00', '2016-02-08 12:00', '2016-02-22 12:00']),
                        'zero': [1., 0., 1.], 'target_log': [0., 4., 0.]})
    paired, n = matched_event(toy, '2016-02-15')
    assert n == 1 and len(paired) == 1
    assert paired.delta_zero.iloc[0] == .5 and paired.delta_log.iloc[0] == -2
    assert len(matched_event(toy.iloc[:2], '2016-02-15')[0]) == 0


def main():
    toy_check()
    DEST.mkdir(exist_ok=False)
    metadata = pd.read_csv(MAPPING)
    assert metadata.groupby('site_id_kaggle').timezone.nunique().eq(1).all()
    us_sites = sorted(int(x) for x in metadata.loc[metadata.timezone.str.startswith('US/'), 'site_id_kaggle'].unique())
    pins = {str(p): sha(p) for p in (SOURCE, IDS, MAPPING, Path(__file__))}
    prior = json.loads((HERE / 'calendar_transfer_diagnostic_v1/protocol_before_decode.json').read_text(encoding='utf-8'))
    assert pins[str(SOURCE)] == prior['source_sha256']
    assert pins[str(IDS)] == '7bb7192310df1dfc7ed78e81dd7e104075dc5c6fccc16c4633eff9d45ac92d17'
    write('protocol_before_decode.json', {
        'status': 'EXPLORATORY_TRAIN_ONLY_NOT_MODEL_ADMISSION', 'time': datetime.now(timezone.utc).isoformat(),
        'source_sha256': pins, 'holidays': HOLIDAYS, 'US_sites_from_metadata': us_sites,
        'official_calendar': 'https://content.govdelivery.com/accounts/USDHSCBP/bulletins/12baf00',
        'calendar_publication_date': '2015-12-17', 'calendar_scope': 'Federal employee holiday dates; building observance is unknown',
        'population': 'Fixed clean Jan-Jun IDs at US-timezone sites, all meter types, no new label-based exclusions',
        'contrast': 'Each holiday building-meter-hour against mean of available non-holiday same-weekday timestamps at -14,-7,+7,+14 days; require >=2 controls inside Jan-Jun',
        'outcomes': ['zero probability contrast', 'native log1p mean contrast'],
        'limits': ['Adaptively motivated by previously inspected July errors, not independent confirmation',
                   'Four dates only; no causal holiday, school closure or sensor-state attribution',
                   'No weather adjustment, no significance test, no candidate selection or claimed novelty'],
        'forbidden_reads': ['July onwards energy labels', 'sealed periods', 'model predictions'], 'model_fits': 0})
    desired_dates = {pd.Timestamp(day) + pd.Timedelta(days=offset) for day in HOLIDAYS for offset in (0, *OFFSETS)}
    expected = np.load(IDS, mmap_mode='r', allow_pickle=False)
    cursor = raw_rows = 0
    pieces = []
    columns = ['original_row_id', 'building_id', 'site_id', 'meter', 'timestamp', 'meter_reading']
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=131072, columns=columns, use_threads=False):
        frame = batch.to_pandas()
        raw_rows += len(frame)
        assert frame.timestamp.ge('2016-01-01').all() and frame.timestamp.lt('2016-07-01').all()
        keep = ~(frame.building_id.eq(1099) | (frame.building_id.le(104) & frame.meter.eq(0) & frame.timestamp.lt('2016-05-20')))
        frame = frame.loc[keep]
        np.testing.assert_array_equal(frame.original_row_id.to_numpy(), expected[cursor:cursor + len(frame)])
        cursor += len(frame)
        frame = frame.loc[frame.site_id.isin(us_sites) & frame.timestamp.dt.normalize().isin(desired_dates)].copy()
        values = frame.meter_reading.to_numpy(dtype='float32')
        assert np.isfinite(values).all() and (values >= 0).all()
        frame['zero'] = (values == 0).astype('float64')
        frame['target_log'] = np.log1p(values).astype('float64')
        pieces.append(frame.drop(columns=['original_row_id', 'meter_reading']))
    assert raw_rows == 9898185 and cursor == len(expected) == 9543337
    selected = pd.concat(pieces, ignore_index=True)
    assert not selected.duplicated(['building_id', 'meter', 'timestamp']).any()
    paired_all, coverage = [], []
    for date in HOLIDAYS:
        paired, available = matched_event(selected, date)
        paired_all.append(paired)
        coverage.append({'holiday': date, 'available_holiday_rows': available, 'paired_rows': len(paired),
                         'excluded_for_fewer_than_two_controls': available - len(paired)})
    paired = pd.concat(paired_all, ignore_index=True)
    def aggregate(keys):
        return paired.groupby(keys, observed=True).agg(rows=('zero', 'size'),
            holiday_zero_rate=('zero', 'mean'), control_zero_rate=('control_zero', 'mean'),
            delta_zero=('delta_zero', 'mean'), holiday_mean_log=('target_log', 'mean'),
            control_mean_log=('control_log', 'mean'), delta_log=('delta_log', 'mean'),
            mean_control_count=('control_count', 'mean')).reset_index()
    by_site = aggregate(['holiday', 'site_id', 'meter'])
    by_event = aggregate(['holiday'])
    by_building = aggregate(['holiday', 'site_id', 'building_id', 'meter'])
    for name, table in [('by_site_meter.csv', by_site), ('by_holiday.csv', by_event), ('by_building_meter.csv', by_building)]:
        table.to_csv(DEST / name, index=False)
    assert int(by_site.rows.sum()) == int(by_event.rows.sum()) == int(by_building.rows.sum()) == len(paired)
    assert all(sha(path) == digest for path, digest in pins.items())
    summary = {'status': 'COMPLETED_TRAIN_ONLY_PAIRED_HOLIDAY_DIAGNOSTIC',
               'raw_rows_checked': raw_rows, 'clean_ids_verified': cursor, 'US_sites': us_sites,
               'paired_rows': len(paired), 'coverage': coverage, 'by_holiday': by_event.to_dict('records'),
               'site9_all_events_and_meters': by_site.loc[by_site.site_id.eq(9)].to_dict('records'),
               'model_fits': 0, 'development_or_sealed_labels_read': False,
               'independent_confirmation': False, 'causal_effect_identified': False,
               'counts_conserved': True, 'hand_calculated_pairing_checks_passed': True,
               'sources_unchanged': True, 'outputs': {p.name: sha(p) for p in DEST.iterdir() if p.is_file()}}
    write('summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('site9_all_events_and_meters', 'outputs')}))


if __name__ == '__main__':
    main()
