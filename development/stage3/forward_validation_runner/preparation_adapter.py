"""Forward preparation adapter; real entry requires the existing root Binding.

No entry is invoked on import. Mock tests inject parquet/CSV readers and a pin
verifier. No model backend is imported. Only the three exposed cache blocks are
supported; there is no final-test loader.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
import pandas as pd
import forward_core as core

META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
WEATHER = ['air_temperature', 'cloud_coverage', 'dew_temperature', 'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction', 'wind_speed']
INPUT = ['original_row_id', 'building_id', 'meter', 'timestamp', 'site_id', 'primary_use', 'square_feet', 'year_built', 'floor_count'] + WEATHER
CATS = ['building_id', 'site_id', 'meter', 'primary_use', 'building_meter']
OFFSETS = [-5, 0, -7, -5, -8, 0, -5, -5, -5, -6, -7, -5, 0, -6, -5, -5]
CACHES = {'train_month01_06.parquet': ('2016-01-01', '2016-07-01'),
          'dev_month07_08.parquet': ('2016-07-01', '2016-09-01'),
          'select_month09_10.parquet': ('2016-09-01', '2016-11-01')}
SOURCE_PINS = {'experiments/run_screen.py': 'f47e757ca02573ca3b9176d8625ca64d45bb901481ddca18decc3bab26187520',
               'stage2/weather_context/run_weather_context.py': '55667ded0e25bd95217b2de730bb6ff91e104336ee97da9926b2672fb7a8ccd6',
               'stage3/forward_validation_plan/weather_context_v2.py': core.WEATHER_SHA,
               'stage3/forward_validation_runner/root_execution_clarifications_v1.json': '7aee7c946907626c8800c28f18764b005cb5650b036e98503ee0298cccba3283'}

def require_binding(binding):
    if not isinstance(binding, core.Binding) or len(binding.release_sha256) != 64 or len(binding.audit_sha256) != 64:
        raise PermissionError('Use the existing completed-capacity root Binding before any real source access')
    core.need(binding.reference == core.ANCHOR and 2 <= len(binding.unique_families) <= 3, 'Invalid bound family roster')

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def verify_pins(pins, paths):
    for path in paths:
        key = str(Path(path).resolve())
        core.need(key in pins and file_sha(path) == pins[key], 'Source hash mismatch or unbound source: ' + key)

def load_weather_helper(research_root):
    path = Path(research_root) / 'stage3/forward_validation_plan/weather_context_v2.py'
    core.need(file_sha(path) == core.WEATHER_SHA, 'Weather helper source changed')
    spec = importlib.util.spec_from_file_location('pinned_forward_weather_context', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.make_weather_context

def features(df, primary_use_values):
    """Frozen run_screen.features port; only static-vocab I/O is injected."""
    x = df.drop(columns=['meter_reading', 'timestamp', 'original_row_id', 'row_id'], errors='ignore').copy()
    ts = df.timestamp
    x['hour'] = ts.dt.hour.astype('int8'); x['dow'] = ts.dt.dayofweek.astype('int8')
    x['month'] = ts.dt.month.astype('int8'); x['dayofyear'] = ts.dt.dayofyear.astype('int16')
    x['weekend'] = (x.dow >= 5).astype('int8')
    x['square_feet'] = np.log1p(x.square_feet).astype('float32')
    for c in CATS[:-1]:
        vals = primary_use_values if c == 'primary_use' else range({'building_id': 2000, 'site_id': 30, 'meter': 4}[c])
        x[c] = pd.Categorical(x[c], categories=vals)
    return x

def enrich(x, df):
    """Frozen run_screen.enrich formulas and category universes unchanged."""
    x = x.copy()
    x['hour_sin'] = np.sin(2*np.pi*x.hour/24).astype('float32'); x['hour_cos'] = np.cos(2*np.pi*x.hour/24).astype('float32')
    x['year_sin'] = np.sin(2*np.pi*x.dayofyear/366).astype('float32'); x['year_cos'] = np.cos(2*np.pi*x.dayofyear/366).astype('float32')
    x['hour_of_week'] = (x.dow.astype('int16')*24+x.hour).astype('int16')
    for c in WEATHER: x[c + '_missing'] = x[c].isna().astype('int8')
    x['heating_degree_18'] = (18-x.air_temperature).clip(lower=0).astype('float32')
    x['cooling_degree_18'] = (x.air_temperature-18).clip(lower=0).astype('float32')
    x['dew_gap'] = (x.air_temperature-x.dew_temperature).astype('float32')
    x['wind_sin'] = np.sin(x.wind_direction*np.pi/180).astype('float32'); x['wind_cos'] = np.cos(x.wind_direction*np.pi/180).astype('float32')
    x['building_meter'] = pd.Categorical(df.building_id.astype('int32')*4+df.meter, categories=range(8000))
    return x

def attach(df, context, aligned_weather, primary_use_values):
    """Same attach ordering and merges; no target/history-derived columns."""
    core.need(list(df.columns) == INPUT, 'Feature input projection/order changed')
    ids = df.original_row_id.to_numpy().copy()
    df = df.drop(columns=WEATHER).merge(aligned_weather[['site_id', 'timestamp']+WEATHER],
        on=['site_id', 'timestamp'], how='left', sort=False, validate='many_to_one')
    np.testing.assert_array_equal(ids, df.original_row_id)
    joined = df.merge(context, on=['site_id', 'timestamp'], how='left', sort=False, validate='many_to_one')
    np.testing.assert_array_equal(ids, joined.original_row_id)
    x = enrich(features(df, primary_use_values), df)
    for c in context.columns.difference(['timestamp', 'site_id']): x[c] = joined[c].to_numpy()
    core.need(len(x.columns) == 67, 'Expected the frozen full-clock67 representation')
    return x

def feature_contract(frame):
    return {'columns': list(frame.columns), 'categoricals': {c: {'values': frame[c].cat.categories.tolist(),
        'ordered': bool(frame[c].cat.ordered)} for c in frame if isinstance(frame[c].dtype, pd.CategoricalDtype)}}

@dataclass
class RoleData:
    metadata: pd.DataFrame
    features: pd.DataFrame
    target_log: object  # None for the entire outer horizon, ndarray only for prior rows.

@dataclass
class PreparedOrigin:
    origin: str
    binding_sha256: str
    splits: dict
    roles: dict
    contract: dict
    public_primary_use_values: tuple

def prepare_frames(binding, origin, preorigin, outer, weather, static_metadata, make_context):
    """Pure in-memory transformation, also used by mocked-reader tests."""
    require_binding(binding); start, _, end = core.origin_window(origin)
    core.need(list(preorigin.columns) == INPUT + ['meter_reading'], 'Prior projection must include only the declared target')
    core.need(list(outer.columns) == INPUT and 'meter_reading' not in outer, 'Outer target columns are forbidden')
    core.need(preorigin.timestamp.ge('2016-01-01').all() and preorigin.timestamp.lt(start).all(), 'Prior targets cross origin')
    core.need(outer.timestamp.ge(start).all() and outer.timestamp.lt(end).all(), 'Outer metadata outside its fixed horizon')
    core.need(preorigin.original_row_id.is_unique and outer.original_row_id.is_unique, 'Duplicate row IDs')
    meta = pd.concat([preorigin[META], outer[META]], ignore_index=True)
    splits = core.split_metadata(meta, origin)
    values = tuple(sorted(static_metadata.primary_use.dropna().unique()))
    core.need(len(values) > 0, 'Empty public primary_use vocabulary')
    aligned = weather[['site_id', 'timestamp']+WEATHER].copy()
    core.need(not aligned[['site_id', 'timestamp']].isna().any().any(), 'Missing weather site/time key before clock shift')
    core.need(aligned.site_id.isin(range(16)).all() and pd.api.types.is_datetime64_any_dtype(aligned.timestamp)
              and aligned.timestamp.dt.tz is None, 'Unknown weather clock/site')
    aligned.timestamp += pd.to_timedelta(aligned.site_id.map(dict(enumerate(OFFSETS))), unit='h')
    core.need(not aligned[['site_id', 'timestamp']].isna().any().any(), 'Invalid weather site/time key after clock shift')
    aligned = aligned.loc[aligned.timestamp.lt(end)].copy()
    context = make_context(aligned, grid_start='2016-01-01', grid_end_exclusive=end)
    roles = {}; contract = None
    for role in ('inner_fit', 'inner_es', 'full_refit', 'score_raw'):
        source = outer if role == 'score_raw' else preorigin
        index = source.set_index('original_row_id', drop=False)
        frame = index.loc[splits[role].original_row_id].reset_index(drop=True)
        x = attach(frame[INPUT], context, aligned, values)
        current = feature_contract(x)
        if contract is None: contract = current
        core.need(current == contract, 'Feature order/public dictionary changed between roles')
        target = None if role == 'score_raw' else np.log1p(frame.meter_reading.to_numpy(dtype='float32'))
        if target is not None: core.need(np.isfinite(target).all() and (target >= 0).all(), 'Invalid native log1p target')
        roles[role] = RoleData(frame[META].copy(), x, target)
    return PreparedOrigin(origin, binding.release_sha256, splits, roles, contract, values)

def load_origin(research_root, binding, origin, source_pins, *, parquet_reader=pd.read_parquet,
                csv_reader=pd.read_csv, verifier=verify_pins, context_function=None):
    """Actual adapter entry, not invoked during this task's mocked checks.

    Parquet row predicates are mandatory before returned targets are available.
    They restrict the analytical projection, not physical Parquet row-group bytes.
    """
    require_binding(binding); start, _, end = core.origin_window(origin)
    research = Path(research_root).resolve(); cache = research / 'data_cache'
    public = [research.parent/'building_metadata.csv', research.parent/'weather_train.csv']
    code_paths = [research/p for p in SOURCE_PINS]
    for rel, expected in SOURCE_PINS.items():
        core.need(source_pins.get(str((research/rel).resolve())) == expected, 'Helper/clarification source pin missing/changed')
    for name in ('forward_core.py', 'preparation_adapter.py'):
        code_paths.append(Path(__file__).resolve().parent/name)
    paths = [cache/name for name in CACHES] + public + code_paths
    # Both code and authorized input identities must be frozen before any reader.
    verifier(source_pins, paths)
    def projection(lo, hi, target):
        blocks = []
        for name, (a, b) in CACHES.items():
            left, right = max(lo, pd.Timestamp(a)), min(hi, pd.Timestamp(b))
            if left >= right: continue
            cols = INPUT + (['meter_reading'] if target else [])
            frame = parquet_reader(cache/name, columns=cols, filters=[('timestamp', '>=', left), ('timestamp', '<', right)])
            core.need(list(frame.columns) == cols, 'Reader ignored the exact column projection')
            core.need(frame.timestamp.ge(left).all() and frame.timestamp.lt(right).all(), 'Reader ignored strict timestamp predicate')
            blocks.append(frame)
        core.need(bool(blocks), 'No authorized cache intersects the requested period')
        return pd.concat(blocks, ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    # Outer read is always target-free; later fitting/ES target reads end strictly before origin.
    outer = projection(start, end, False)
    preorigin = projection(pd.Timestamp('2016-01-01'), start, True)
    metadata = csv_reader(public[0], usecols=['primary_use'])
    weather = csv_reader(public[1], usecols=['site_id', 'timestamp']+WEATHER, parse_dates=['timestamp'])
    helper = context_function or load_weather_helper(research)
    result = prepare_frames(binding, origin, preorigin, outer, weather, metadata, helper)
    verifier(source_pins, paths)
    return result
