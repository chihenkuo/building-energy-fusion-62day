"""Independent synthetic check; no energy data cache or prediction files opened."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
source = HERE.parent / 'weather_context' / 'run_weather_context.py'
spec = importlib.util.spec_from_file_location('reviewed_weather_context', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
before = hashlib.sha256(source.read_bytes()).hexdigest()
times = pd.date_range('2016-08-29', '2016-09-01 08:00', freq='h')
parts = []
for site in (0, 1):
    block = pd.DataFrame({'timestamp': times, 'site_id': site})
    for j, col in enumerate(module.WEATHER):
        block[col] = np.arange(len(times), dtype=float) - 50 + j * 100 + site * 1000
    parts.append(block)
weather = pd.concat(parts, ignore_index=True)
aligned = weather.copy()
aligned['timestamp'] += pd.to_timedelta(aligned.site_id.map(dict(enumerate(module.STANDARD_OFFSETS))), unit='h')
context = module.make_weather_context(aligned)
frame = pd.DataFrame({'original_row_id': [40, 20, 10], 'building_id': [0, 1, 0],
                      'site_id': [0, 1, 0], 'meter': [0, 0, 0],
                      'timestamp': pd.to_datetime(['2016-08-31 23:00', '2016-08-30 00:00', '2016-08-30 00:00']),
                      'primary_use': ['Office'] * 3, 'square_feet': [1000.] * 3,
                      'year_built': [2000.] * 3, 'floor_count': [2.] * 3,
                      'meter_reading': [0., 10., 100.]})
for col in module.WEATHER:
    frame[col] = -9999.
saved_frame = frame.copy(deep=True)
x = module.attach(frame, context, aligned)
expected = [26., 974., -21.]
np.testing.assert_array_equal(x.air_temperature.to_numpy(), expected)
np.testing.assert_array_equal(x.air_temperature_lag24.to_numpy(), np.array(expected) - 24)
np.testing.assert_allclose(x.air_temperature_mean24.to_numpy(), np.array(expected) - 11.5)
np.testing.assert_array_equal(x.dew_gap.to_numpy(), [-200.] * 3)
np.testing.assert_array_equal(x.heating_degree_18.to_numpy(), [0., 0., 39.])
np.testing.assert_array_equal(x.cooling_degree_18.to_numpy(), [8., 956., 0.])
pd.testing.assert_frame_equal(frame, saved_frame)
assert not {'meter_reading', 'target_log', 'original_row_id', 'timestamp'}.intersection(x.columns)
changed = frame.copy()
changed['meter_reading'] = -123456.
pd.testing.assert_frame_equal(x, module.attach(changed, context, aligned))
cutoff = pd.Timestamp('2016-08-30 00:00')
future_changed = aligned.copy()
future_changed.loc[future_changed.timestamp > cutoff, module.WEATHER] += 10000
future_context = module.make_weather_context(future_changed)
future_x = module.attach(frame, future_context, future_changed)
past = frame.timestamp <= cutoff
pd.testing.assert_frame_equal(x.loc[past], future_x.loc[past])
assert hashlib.sha256(source.read_bytes()).hexdigest() == before
result = {'passed': True, 'source_sha256': before, 'synthetic_rows': len(frame),
          'offset_direction_verified': True, 'all_current_weather_replaced_before_enrich': True,
          'rolling_uses_same_clock': True, 'raw_september_weather_maps_to_august_local_time': True,
          'input_rows_and_targets_unmodified': True, 'target_perturbation_invariant': True,
          'derived_heating_cooling_aligned': True, 'future_aligned_weather_does_not_change_past': True,
          'data_scope': 'Synthetic weather/energy rows; shared features read building_metadata.csv only. No label caches or predictions read.',
          'python': sys.executable, 'numpy': np.__version__, 'pandas': pd.__version__}
(HERE / 'weather_alignment_check.json').write_text(json.dumps(result, indent=2), encoding='utf8')
print(json.dumps(result, indent=2))
