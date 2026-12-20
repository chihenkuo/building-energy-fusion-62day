"""BDG2 buildings outside the GEPIII competition data, forecast with the frozen BDG2 2017 recipe (T1-A, data set BNC).

Stages: roster -> prepare -> fit (tree and hurdle, three seeds, CPU) -> foundation (GPU) -> assemble (hash manifest).
Meter readings at or after the origin are never parsed: every meter file is read with `nrows` = hours before the origin.
"""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '2'
os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', PYTHONUTF8='1')
import sys, csv, json, hashlib, argparse, subprocess, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
R = E.parents[1]
D = R / 'independent_validation_design_20261010'
J = R / 'independent_january_preparation_v1'
TS = R / 'stage4_time_series'
for p in [TS, TS / 'weather_availability_v1', D, J, R / 'stage3/forward_validation_runner']:
    sys.path.insert(0, str(p))
BDG = R / 'external_candidates/bdg2_full'
BASE = E / 'bnc'
FILES = {0: 'electricity', 1: 'chilledwater', 2: 'steam', 3: 'hotwater'}       # GEPIII meter codes
RENAME = {'airTemperature': 'air_temperature', 'cloudCoverage': 'cloud_coverage', 'dewTemperature': 'dew_temperature',
          'precipDepth1HR': 'precip_depth_1_hr', 'seaLvlPressure': 'sea_level_pressure', 'windDirection': 'wind_direction',
          'windSpeed': 'wind_speed'}
START = pd.Timestamp('2016-01-01'); ORIGINS = ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']
SCENARIOS = ['observed_weather', 'past_weather_proxy']
ALL_SCENARIOS = SCENARIOS + ['exante_weather']          # scenario X of experiment T1-B (../T1B_scenario/CHANGES.md)
SEEDS = [20261009, 20261010, 20261011]
DS = 'bdg2017'                       # rule namespace of the frozen BDG2 recipe (units, transform, calendar, selector cap)
STRIDE = 20000                       # > 17,544 hourly steps of 2016-2017
PY_GPU = R / '.venv-timeseries/Scripts/python.exe'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(p, v):
    with Path(p).open('x', encoding='utf8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, default=str)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def log(*a):
    print(datetime.now().strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)


def configure(origin):
    global ORIGIN, END, OUT, HH
    need(origin in ORIGINS, 'Undeclared origin')
    ORIGIN = pd.Timestamp(origin); END = ORIGIN + pd.Timedelta(hours=1488); OUT = BASE / f'outputs_{origin}'
    HH = int((ORIGIN - START) / pd.Timedelta(hours=1))


# ------------------------------------------------------------------ roster (metadata and header rows only)
def roster():
    BASE.mkdir(exist_ok=True)
    m = pd.read_csv(BDG / 'metadata.csv'); nc = m[m.building_id_kaggle.isna()]; names = set(nc.building_id)
    streams = []
    for meter, name in FILES.items():
        with open(BDG / f'{name}.csv', newline='') as fh:
            head = next(csv.reader(fh))
        need(head[0] == 'timestamp' and len(set(head)) == len(head), 'Unexpected meter file header')
        streams += [(c, meter) for c in head[1:] if c in names]
    buildings = sorted({b for b, _ in streams}); bid = {b: 1449 + i for i, b in enumerate(buildings)}
    info = nc.set_index('building_id').loc[buildings]
    new_sites = sorted(info.loc[info.site_id_kaggle.isna(), 'site_id'].unique())
    site_code = {s: 16 + i for i, s in enumerate(new_sites)}
    site_code.update({s: int(k) for s, k in info.dropna(subset=['site_id_kaggle']).groupby('site_id').site_id_kaggle.first().items()})
    static = pd.DataFrame(dict(building_id=[bid[b] for b in buildings], site_id=[site_code[s] for s in info.site_id],
                               primary_use=info.primaryspaceusage.to_numpy(), square_feet=info.sqft.to_numpy(dtype='float64'),
                               year_built=info.yearbuilt.to_numpy(dtype='float64'), floor_count=info.numberoffloors.to_numpy(dtype='float64'),
                               bdg2_name=buildings, bdg2_site=info.site_id.to_numpy(), timezone=info.timezone.to_numpy()))
    need(static.building_id.max() < 2000 and static.site_id.max() < 30 and static.square_feet.notna().all(), 'Category range')
    cat = pd.DataFrame(streams, columns=['bdg2_name', 'meter']); cat['building_id'] = cat.bdg2_name.map(bid)
    cat = cat.merge(static[['building_id', 'site_id', 'bdg2_site']], on='building_id', validate='many_to_one')
    cat = cat.sort_values(['meter', 'building_id']).reset_index(drop=True); cat['series_index'] = np.arange(len(cat), dtype='int32')
    static.to_parquet(BASE / 'static.parquet', index=False); cat.to_parquet(BASE / 'streams.parquet', index=False)
    write(BASE / 'roster.json', dict(created_at=datetime.now().astimezone().isoformat(), streams=len(cat), buildings=len(static),
                                     sites={s: int(c) for s, c in sorted(site_code.items())}, new_sites=new_sites,
                                     streams_by_meter=cat.meter.value_counts().sort_index().to_dict(),
                                     streams_by_site=cat.groupby('bdg2_site').size().to_dict(),
                                     source_sha256={f.name: sha(f) for f in sorted(BDG.glob('*.csv'))},
                                     rule='columns of the four raw meter files whose building has no building_id_kaggle',
                                     meter_readings_decoded=0))
    log('ROSTER', len(cat), 'streams', len(static), 'buildings', len(site_code), 'sites; new sites', new_sites)


# ------------------------------------------------------------------ prepare (history strictly before the origin)
def load_weather():
    import preparation_adapter as legacy
    code = read(BASE / 'roster.json')['sites']
    w = pd.read_csv(BDG / 'weather.csv', parse_dates=['timestamp']).rename(columns=RENAME)
    w = w[w.site_id.isin(code)].copy(); w['site_id'] = w.site_id.map(code).astype('int64')
    w = w[['site_id', 'timestamp'] + legacy.WEATHER]; w = w[(w.timestamp >= START) & (w.timestamp < END)]
    need(not w.duplicated(['site_id', 'timestamp']).any(), 'Duplicate weather key')
    return w.sort_values(['site_id', 'timestamp']).reset_index(drop=True)


def prepare():
    import preparation_adapter as legacy
    from training_population_v1 import prepare as prep_pop, UNITS
    from score_kernel_v2 import validate_grid
    from panel import build_panel, make_exog, EXOG, WEATHER as PANEL_WEATHER
    from proxy import diurnal_proxy
    dest = OUT / 'panel'; dest.mkdir(parents=True, exist_ok=False)
    cat = pd.read_parquet(BASE / 'streams.parquet'); pins = read(BASE / 'roster.json')['source_sha256']
    hours = pd.date_range(START, periods=HH, freq='h'); native = np.full((len(cat), HH), np.nan); negatives = 0
    for meter, name in FILES.items():
        part = cat[cat.meter == meter]
        if part.empty:
            continue
        need(sha(BDG / f'{name}.csv') == pins[f'{name}.csv'], 'Changed source file')
        # nrows bounds the parser: rows at or after the origin are never read.
        f = pd.read_csv(BDG / f'{name}.csv', usecols=['timestamp'] + part.bdg2_name.tolist(), nrows=HH, parse_dates=['timestamp'])
        need(len(f) == HH and (f.timestamp.to_numpy() == hours.to_numpy()).all() and f.timestamp.max() < ORIGIN, 'History grid differs')
        v = f[part.bdg2_name.tolist()].to_numpy(dtype='float64').T
        bad = ~np.isfinite(v) | (v < 0); negatives += int((v < 0).sum()); v[bad] = np.nan
        native[part.series_index.to_numpy()] = v
    k = np.repeat(cat.series_index.to_numpy(dtype='int64'), HH); h = np.tile(np.arange(HH, dtype='int64'), len(cat))
    stamp = hours.to_numpy()[h]; base = np.where(h >= 8784, 1 << 48, 0)
    meta = pd.DataFrame(dict(original_row_id=base + k * STRIDE + h, building_id=np.repeat(cat.building_id.to_numpy(dtype='int64'), HH),
                             meter=np.repeat(cat.meter.to_numpy(dtype='int64'), HH), site_id=np.repeat(cat.site_id.to_numpy(dtype='int64'), HH),
                             timestamp=stamp))[META]
    pop, audit = prep_pop(meta, native.reshape(-1), dataset=DS, outer_origin=str(ORIGIN.date()), target_unit=UNITS[DS], seed=SEEDS[0], validation_cap=300000)
    fh = np.arange(HH, HH + 1488, dtype='int64'); fk = np.repeat(cat.series_index.to_numpy(dtype='int64'), 1488); fhh = np.tile(fh, len(cat))
    ledger = pd.DataFrame(dict(original_row_id=(1 << 48) + fk * STRIDE + fhh, building_id=np.repeat(cat.building_id.to_numpy(dtype='int64'), 1488),
                               meter=np.repeat(cat.meter.to_numpy(dtype='int64'), 1488), site_id=np.repeat(cat.site_id.to_numpy(dtype='int64'), 1488),
                               timestamp=(START + pd.to_timedelta(fhh, unit='h')).to_numpy()))[META]
    ledger = validate_grid(ledger, DS, str(ORIGIN.date()))
    catalog, y, mask, ids, mapping = build_panel(pop[META], pop.target_log.to_numpy(), ledger, ORIGIN, START)
    need(len(catalog) == len(cat), 'A roster stream is missing from the panel')
    np.testing.assert_array_equal(catalog[['building_id', 'meter']].to_numpy(), cat[['building_id', 'meter']].to_numpy())
    pop.to_parquet(dest / 'training_population.parquet', index=False); ledger.to_parquet(dest / 'forecast_ledger.parquet', index=False)
    weather = load_weather(); sites = sorted(catalog.site_id.unique().tolist()); past = weather[weather.timestamp < ORIGIN]
    proxy, support = diurnal_proxy(past, origin=ORIGIN, sites=sites, columns=legacy.WEATHER, circular=['wind_direction'])
    support.to_csv(dest / 'proxy_support.csv', index=False); prefix = None
    for scen, wx in [('observed_weather', weather), ('past_weather_proxy', pd.concat([past, proxy], ignore_index=True))]:
        o = dest / scen; o.mkdir(); wx.to_parquet(o / 'weather.parquet', index=False)
        exog = make_exog(wx[['site_id', 'timestamp'] + PANEL_WEATHER], sites, START, END)
        need(exog.shape == (len(sites), HH + 1488, 10), 'Wrong exogenous shape')
        if prefix is None:
            prefix = exog[:, :HH].copy()
        np.testing.assert_array_equal(prefix, exog[:, :HH])
        for name, arr in [('past_log', y), ('past_mask', mask), ('past_row_ids', ids), ('calendar_weather', exog)]:
            np.save(o / (name + '.npy'), arr, allow_pickle=False)
        catalog.to_parquet(o / 'catalog.parquet', index=False); mapping.to_parquet(o / 'future_mapping.parquet', index=False)
        write(o / 'manifest.json', dict(dataset='bdg2_noncompetition', origin=str(ORIGIN), history_start=str(START), history_hours=HH,
                                        horizon_hours=1488, context_hours=672, streams=len(catalog), sites=sites, exogenous_columns=EXOG,
                                        outer_rows=len(ledger), eligible_streams=int(catalog.sequence_eligible.sum()), weather_scenario=scen,
                                        outer_target_values_stored=False))
    write(dest / 'completion.json', dict(completed_at=datetime.now().astimezone().isoformat(), origin=str(ORIGIN), rows_parsed_per_meter_file=HH,
                                         readings_at_or_after_origin_parsed=0, negative_history_readings_set_missing=negatives,
                                         clean_rows=len(pop), population_audit=audit, eligible_streams=int(catalog.sequence_eligible.sum()),
                                         eligible_by_meter=catalog.groupby('meter').sequence_eligible.sum().to_dict(),
                                         artifact_pins={str(p.relative_to(OUT)): sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}))
    log('PREPARE_DONE', ORIGIN.date(), 'clean rows', len(pop), 'eligible', int(catalog.sequence_eligible.sum()), 'of', len(catalog), 'negatives', negatives)


# ------------------------------------------------------------------ features (frozen 67-covariate recipe)
class Covariates:
    """Same calls as the frozen BDG `Covariates`; only the admitted identifier ranges are wider (new buildings and sites)."""
    def __init__(self, static, weather):
        import preparation_adapter as legacy
        self.legacy = legacy; self.static = static; self.weather = weather
        need(list(weather) == ['site_id', 'timestamp'] + legacy.WEATHER and weather.timestamp.lt(END).all(), 'Weather projection differs')
        self.vocab = tuple(sorted(static.primary_use.dropna().unique()))
        self.context = legacy.load_weather_helper(R)(weather, grid_start=START, grid_end_exclusive=END)

    def features(self, meta):
        legacy = self.legacy
        need(list(meta) == META and meta.notna().all().all() and meta.original_row_id.is_unique, 'Metadata-only feature input required')
        raw = meta.merge(self.static[['building_id', 'primary_use', 'square_feet', 'year_built', 'floor_count']], on='building_id',
                         how='left', sort=False, validate='many_to_one')
        np.testing.assert_array_equal(raw.original_row_id, meta.original_row_id)
        for c in legacy.WEATHER:
            raw[c] = np.nan
        x = legacy.attach(raw[legacy.INPUT], self.context, self.weather, self.vocab)
        need(len(x) == len(meta) and len(x.columns) == 67, 'Changed forward feature count')
        need(set(x).isdisjoint({'timestamp', 'row_id', 'original_row_id', 'meter_reading', 'target_native', 'target_log'}), 'Identity/target predictor')
        x.index = pd.Index(meta.original_row_id.to_numpy(), name='original_row_id')
        return x


# ------------------------------------------------------------------ fit: LightGBM and hurdle, three seeds
def fit(meters):
    import lightgbm as lgb
    from tree_training_v1 import fit as tree_fit
    import hurdle_training_v1 as hurdle
    from training_population_v1 import meter_views
    sys.path.insert(0, str(R / 'external_candidates/cu_bems'))
    from external_estimator import source_parameters
    panel = OUT / 'panel'; pop = pd.read_parquet(panel / 'training_population.parquet'); ledger = pd.read_parquet(panel / 'forecast_ledger.parquet')
    static = pd.read_parquet(BASE / 'static.parquet')[['building_id', 'site_id', 'primary_use', 'square_feet', 'year_built', 'floor_count']]
    t0 = time.perf_counter(); x = None; px = {}
    for scen in SCENARIOS:
        cov = Covariates(static, pd.read_parquet(panel / scen / 'weather.parquet'))
        hx = cov.features(pop[META])
        if x is None:
            x = hx
        else:
            pd.testing.assert_frame_equal(x, hx, check_exact=True)      # history covariates do not depend on the weather scenario
        px[scen] = cov.features(ledger[META]); del cov, hx
    log('FEATURES', x.shape, 'seconds', round(time.perf_counter() - t0, 1))
    y = pop.target_log.to_numpy(dtype='float32'); pcat = pd.concat(list(px.values()), ignore_index=True); n = len(ledger)
    for meter in meters:
        dest = OUT / 'experts' / f'meter{meter}'
        take = ledger.meter.eq(meter).to_numpy()
        if not take.any():
            continue
        dest.mkdir(parents=True, exist_ok=False); started = time.perf_counter()
        allrows = meter_views(pop, meter)['refit']
        # ---- direct LightGBM: frozen fit for the first seed, identical refit for the two further seeds
        preds, receipt = tree_fit(pop, x, px, dataset=DS, meter=meter, out=dest / 'tree', cap=9999, patience=60)
        rounds = receipt['selected_rounds']; L = {s: {SEEDS[0]: preds[s][take]} for s in SCENARIOS}
        for seed in SEEDS[1:]:
            log('TREE REFIT', meter, seed, 'rounds', rounds)
            reg = lgb.LGBMRegressor(**source_parameters('lgb', 127, seed=seed, rounds=rounds)); reg.fit(x.iloc[allrows], y[allrows])
            path = dest / 'tree' / f'model_seed{seed}.txt'; path.write_text(reg.booster_.model_to_string(), encoding='utf8')
            restored = lgb.Booster(model_str=path.read_text(encoding='utf8'))
            for s in SCENARIOS:
                L[s][seed] = np.maximum(restored.predict(px[s].loc[take], num_threads=2), 0)
        tree_seconds = time.perf_counter() - started; started = time.perf_counter()
        # ---- hurdle: frozen fit for the first seed, identical refit for the two further seeds; declared fallback H = L
        H = None; hurdle_note = 'fitted'; hrounds = None
        try:
            answer, parts, hreceipt = hurdle.fit(pop, x, px, dataset=DS, meter=meter, out=dest / 'hurdle', cap=9999, patience=60)
        except ValueError as exc:
            # Declared fallback (PROTOCOL.md amendments): any validity stop raised by the frozen hurdle head gives H = L.
            hurdle_note = f'fallback H = L ({exc})'; log('HURDLE FALLBACK', meter, exc)
        else:
            hrounds = hreceipt['selected_rounds']; H = {s: {SEEDS[0]: np.asarray(answer[s], dtype='float64')[take]} for s in SCENARIOS}
            module = hurdle.load_head(DS); module.CAP = 9999; module.PATIENCE = 60
            for seed in SEEDS[1:]:
                heads = {}
                for head in ['occurrence', 'positive_log']:
                    log('HURDLE REFIT', meter, head, seed, 'rounds', hrounds[head])
                    heads[head] = module.fit_head(head=head, phase='refit', train_features=x.iloc[allrows], train_log_target=y[allrows],
                                                  predict_features=pcat, fixed_rounds=hrounds[head], seed=seed,
                                                  destination=dest / 'hurdle' / f'{head}_refit{seed}')['prediction']
                both = module.combine(heads['occurrence'], heads['positive_log']).astype('float64')
                for i, s in enumerate(SCENARIOS):
                    H[s][seed] = both[i * n:(i + 1) * n][take]
        for s in SCENARIOS:
            f = ledger.loc[take, META].copy()
            for seed in SEEDS:
                f[f'L_seed{seed}'] = L[s][seed]
            f['L'] = np.mean([L[s][seed] for seed in SEEDS], axis=0)
            if H is None:
                f['H'] = f['L']
            else:
                for seed in SEEDS:
                    f[f'H_seed{seed}'] = H[s][seed]
                f['H'] = np.mean([H[s][seed] for seed in SEEDS], axis=0)
            need(np.isfinite(f[['L', 'H']].to_numpy()).all() and (f[['L', 'H']].to_numpy() >= 0).all(), 'Invalid expert forecast')
            f.to_parquet(dest / f'{s}_tree_hurdle.parquet', index=False)
        write(dest / 'receipt.json', dict(meter=meter, streams=int(take.sum() // 1488), refit_rows=len(allrows), tree_rounds=rounds, seeds=SEEDS,
                                          tree_seconds=tree_seconds, hurdle=hurdle_note, hurdle_rounds=hrounds,
                                          hurdle_seconds=time.perf_counter() - started, completed=datetime.now().astimezone().isoformat(),
                                          readings_at_or_after_origin_parsed=0))
        log('FIT_DONE meter', meter, 'tree rounds', rounds, 'hurdle', hurdle_note, hrounds)


# ------------------------------------------------------------------ scenario X: install the saved-model forecasts and the panel
def exante():
    """Copies the scenario-X panel and writes the tree / hurdle forecasts under X (../T1B_scenario/predict_cpu.py, saved
    models, no refit) next to those of the two standard weather settings. No target is read."""
    import shutil
    src = E.parent / 'T1B_scenario'; shutil.copytree(src / 'panels/BNC' / str(ORIGIN.date()) / 'exante_weather', OUT / 'panel/exante_weather')
    for name in ['past_log.npy', 'past_mask.npy']:
        np.testing.assert_array_equal(np.load(OUT / 'panel/exante_weather' / name), np.load(OUT / 'panel/observed_weather' / name))
    f = pd.read_parquet(src / 'forecasts/BNC' / str(ORIGIN.date()) / 'exante_weather_L_H.parquet')
    for meter in sorted(f.meter.unique()):
        ref = pd.read_parquet(OUT / 'experts' / f'meter{meter}' / 'observed_weather_tree_hurdle.parquet'); g = f[f.meter == meter]
        g = g.set_index('original_row_id').loc[ref.original_row_id.to_numpy()].reset_index()
        need(set(ref.columns) <= set(g.columns), 'Scenario-X forecast lacks a seed column')
        path = OUT / 'experts' / f'meter{meter}' / 'exante_weather_tree_hurdle.parquet'; need(not path.exists(), 'Scenario-X forecast already installed')
        g[list(ref.columns)].to_parquet(path, index=False)
    log('EXANTE_INSTALLED', ORIGIN.date())


# ------------------------------------------------------------------ foundation (GPU)
def jobs():
    cat = pd.read_parquet(OUT / 'panel/observed_weather/catalog.parquet')
    meters = [int(m) for m in sorted(cat.loc[cat.sequence_eligible, 'meter'].unique())]
    return [(f, s, m) for f in ['Chronos2', 'TimesFM3'] for s in ALL_SCENARIOS for m in meters]


def worker(i):
    import torch
    from sequence_models_v2 import foundation_predict
    fam, scen, meter = jobs()[i]
    need(torch.cuda.is_available(), 'CUDA unavailable')
    free, _ = torch.cuda.mem_get_info(); need(free >= 12288 * 1024 ** 2, 'Less than 12 GiB GPU memory free (frozen headroom rule)')
    torch.cuda.set_per_process_memory_fraction(1 / 3); torch.set_num_threads(2); torch.manual_seed(SEEDS[0]); np.random.seed(SEEDS[0])
    out = OUT / 'foundation' / scen / fam / f'meter{meter}'; out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    raw, details = foundation_predict(fam, OUT / 'panel' / scen, meter, out)
    raw[['unique_id', 'ds', 'prediction_log']].to_parquet(out / 'raw_predictions.parquet', index=False)
    write(out / 'result.json', dict(family=fam, scenario=scen, meter=meter, details=details, wall_seconds=time.perf_counter() - t0,
                                    GPU=torch.cuda.get_device_name(0), peak_bytes=torch.cuda.max_memory_allocated()))
    log('FOUNDATION_DONE', fam, scen, meter)


def foundation():
    for i, job in enumerate(jobs()):
        if (OUT / 'foundation' / job[1] / job[0] / f'meter{job[2]}' / 'result.json').exists():
            continue
        r = subprocess.run([str(PY_GPU), '-X', 'utf8', '-u', str(Path(__file__)), 'worker', '--origin', str(ORIGIN.date()), '--job', str(i)], cwd=str(E))
        need(r.returncode == 0, f'Foundation job {i} failed')


# ------------------------------------------------------------------ assemble and hash
def assemble():
    from score_kernel_v2 import validate_grid, align
    from confirmatory_fusion_v1 import half_hurdle_equal4
    from history_baselines_v1 import predict_history
    from cofactor_foundation_finalize_v1 import finalize
    panel = OUT / 'panel'; ledger = validate_grid(pd.read_parquet(panel / 'forecast_ledger.parquet'), DS, str(ORIGIN.date()))
    cat = pd.read_parquet(panel / 'observed_weather/catalog.parquet'); mapping = pd.read_parquet(panel / 'observed_weather/future_mapping.parquet')
    y = np.load(panel / 'observed_weather/past_log.npy', mmap_mode='r'); mask = np.load(panel / 'observed_weather/past_mask.npy', mmap_mode='r')
    eligible = cat.sequence_eligible.to_numpy(); selected = np.flatnonzero(eligible)
    history = predict_history(y[selected, -672:], mask[selected, -672:])['weekly_mean28d']
    location = pd.Index(selected).get_indexer(mapping.series_index); ok = location >= 0
    hour = ((ledger.timestamp - ORIGIN) / pd.Timedelta(hours=1)).to_numpy(); a = 0.25 + 0.375 * np.minimum(1.0, hour / 336.0)
    recent = np.where(np.asarray(mask[:, -8760:]), np.asarray(y[:, -8760:]), -np.inf).max(axis=1)
    cap_stream = np.where(np.isfinite(recent), np.log1p(2 * np.expm1(np.maximum(recent, 0))), np.inf)
    cap = align(mapping[META].assign(v=cap_stream[mapping.series_index.to_numpy()]), ledger, 'v')
    dest = OUT / 'sealed'; dest.mkdir(exist_ok=False); rows = []
    for scen in ALL_SCENARIOS:
        parts = pd.concat([pd.read_parquet(p) for p in sorted((OUT / 'experts').glob(f'meter*/{scen}_tree_hurdle.parquet'))], ignore_index=True)
        L = align(parts[META + ['L']], ledger, 'L'); H = align(parts[META + ['H']], ledger, 'H')
        base = ledger.copy(); base['prediction_log'] = L
        S = L.copy(); wk = align(mapping[META].assign(v=np.where(ok, history[np.maximum(location, 0), mapping.horizon_hour.to_numpy()], np.nan)), ledger, 'v')
        S[np.isfinite(wk)] = wk[np.isfinite(wk)]                      # ineligible streams keep the LightGBM forecast (frozen BDG rule)
        fm = {}
        for fam in ['Chronos2', 'TimesFM3']:
            raw = pd.concat([pd.read_parquet(p) for p in sorted((OUT / 'foundation' / scen / fam).glob('meter*/raw_predictions.parquet'))], ignore_index=True)
            pd.testing.assert_frame_equal(mapping[META].reset_index(drop=True), base[META].reset_index(drop=True), check_dtype=False)
            fm[fam] = align(finalize(raw, mapping, cat, base, str(ORIGIN.date()))[META + ['prediction_log']], ledger, 'prediction_log')
        C, T = fm['Chronos2'], fm['TimesFM3']; E3 = (L + S + C) / 3; E4 = (L + S + C + T) / 4
        models = {'L': L, 'S': S, 'C': C, 'T': T, 'H': H, 'L+S': (L + S) / 2, 'E3': E3, 'E4': E4, 'L4': 0.5 * L + 0.5 * E4,
                  'H4': half_hurdle_equal4(E4, H), 'HA14': a * L + (1 - a) * (S + C + T) / 3}
        # T1-C arms (native units, registered in T1C_towt/CHANGES.md); stored as log1p of the native forecast
        Wa = np.load(E.parent / 'T1C_towt/forecasts/BNC' / str(ORIGIN.date()) / f'{scen}_W.npy')
        W = align(mapping[META].assign(v=Wa[mapping.series_index.to_numpy(), mapping.horizon_hour.to_numpy()]), ledger, 'v')
        nl, ns, nc, nt = np.expm1(L), np.expm1(S), np.expm1(C), np.expm1(T); W = np.where(np.isfinite(W), W, nl)
        models.update({'W': np.log1p(W), 'E4n': np.log1p((nl + ns + nc + nt) / 4), 'E5n': np.log1p((nl + ns + nc + nt + W) / 5),
                       'E3w': np.log1p((nl + ns + W) / 3)})
        g = lambda q: np.minimum(q, cap)          # guarded arms (T1C_towt/CHANGES.md addendum)
        models['E4g'] = (g(L) + g(S) + g(C) + g(T)) / 4
        models['E5g'] = np.log1p((np.expm1(g(L)) + np.expm1(g(S)) + np.expm1(g(C)) + np.expm1(g(T)) + np.minimum(W, np.expm1(cap))) / 5)
        for seed in SEEDS:
            models[f'L_seed{seed}'] = align(parts[META + [f'L_seed{seed}']], ledger, f'L_seed{seed}')
        for name, p in models.items():
            need(np.isfinite(p).all() and (p >= 0).all(), 'Invalid forecast')
            f = ledger.copy(); f['prediction_log'] = p; path = dest / f"{scen}_{name.replace('+', 'plus')}.parquet"; f.to_parquet(path, index=False)
            rows.append(dict(dataset='bdg2_noncompetition', origin=str(ORIGIN.date()), weather=scen, method=name, file=path.name,
                             rows=len(f), streams=int(f.groupby(['building_id', 'meter']).ngroups), sha256=sha(path)))
    pd.DataFrame(rows).to_csv(OUT / 'forecast_hash_manifest.csv', index=False)
    write(dest / 'sealed.json', dict(sealed_at=datetime.now().astimezone().isoformat(), forecasts=len(rows), readings_at_or_after_origin_parsed=0))
    log('SEALED', len(rows), 'forecast files')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['roster', 'prepare', 'fit', 'exante', 'foundation', 'worker', 'assemble'])
    p.add_argument('--origin'); p.add_argument('--job', type=int); p.add_argument('--meters', default='0,1,2,3'); a = p.parse_args()
    if a.stage == 'roster':
        roster(); sys.exit(0)
    configure(a.origin)
    if a.stage == 'worker':
        worker(a.job)
    elif a.stage == 'fit':
        fit([int(m) for m in a.meters.split(',')])
    else:
        {'prepare': prepare, 'exante': exante, 'foundation': foundation, 'assemble': assemble}[a.stage]()
