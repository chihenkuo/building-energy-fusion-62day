"""Frozen COFACTOR 2021 recipe applied to a small single-meter portfolio at a declared origin.

ENB-D-26-09157 revision, experiment T1-A. Stages:
  prepare -> tree -> hurdle -> foundation (GPU; one subprocess per job) -> assemble (hash manifest)
Datasets:
  cofactor  COFACTOR Drammen (45 buildings). `--origin 2021-01-01` is a replay used only to prove that this runner
            reproduces the sealed 2021 forecasts; `--origin 2022-01-01` is the unseen third year.
  oslo      COFACTOR-SBHUB Oslo schools; origins 2022-01-01, 04-01, 07-01, 10-01; roster fixed by a timestamp rule.
Energy at or after the origin is never decoded by this script.
"""
import os
for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[k] = '2'
os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', PYTHONUTF8='1')
import sys, json, hashlib, zipfile, argparse, importlib.util, subprocess, time
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
R = E.parents[1]
D = R / 'independent_validation_design_20261010'
J = R / 'independent_january_preparation_v1'
TS = R / 'stage4_time_series'
SOURCE = R / 'external_candidates/cofactor_drammen'
TREE = SOURCE / 'tree_v1'
for p in [TS, TS / 'weather_availability_v1', D, J]:
    sys.path.insert(0, str(p))
import calendar_policy

DS = 'cofactor2021'                      # rule namespace of COFACTOR (units, cleaning, transform, three seeds)
STRIDE = 1 << 40
OSLO = R / 'external_candidates/cofactor_sbhub_oslo'
CONFIG = {'cofactor': dict(start=datetime(2018, 1, 1), origins=['2021-01-01', '2022-01-01']),
          'oslo': dict(start=datetime(2019, 1, 1), origins=['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01'])}
SCENARIOS = ['observed_weather', 'past_weather_proxy']
ALL_SCENARIOS = SCENARIOS + ['exante_weather']          # scenario X of experiment T1-B (../T1B_scenario/CHANGES.md)
PY_CPU = R / '.venv-stage2/Scripts/python.exe'
PY_GPU = R / '.venv-timeseries/Scripts/python.exe'


def configure(dataset, origin):
    global NAME, START, ORIGIN, END, OUT
    if dataset not in CONFIG or origin not in CONFIG[dataset]['origins']:
        raise ValueError('Undeclared dataset or origin')
    NAME = dataset; START = CONFIG[dataset]['start']
    ORIGIN = datetime.fromisoformat(origin); END = ORIGIN + timedelta(hours=1488)
    # Calendar shim: only the evaluation year and the history start change; every other rule of the frozen recipe is kept.
    calendar_policy.DATASETS[DS] = (ORIGIN.year, START)
    OUT = E / dataset / f'outputs_{ORIGIN.date()}'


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


NEGATIVE = {'history_energy': 0}


def number(token, energy):
    text = token.strip().lower()
    if text in [b'', b'nan', b'na', b'null']:
        return np.nan
    v = float(text.decode('ascii'))
    need(np.isfinite(v), 'Nonfinite historical energy/weather value')
    if energy and v < 0:                 # declared rule: a negative reading is treated as missing
        NEGATIVE['history_energy'] += 1
        return np.nan
    return v / 1000. if energy else v


def clock(raw):
    t = datetime.fromisoformat(raw.partition(b';')[0].decode('ascii').strip())
    need(t.utcoffset() == timedelta(hours=1) and t.minute == t.second == t.microsecond == 0, 'Invalid fixed UTC+1 hourly clock')
    return t.replace(tzinfo=None)


def header(stream):
    first = stream.readline().removeprefix(b'\xef\xbb\xbf').strip().split(b';')
    need(first[0] == b'Header_line', 'Wrong header declaration'); n = int(first[1]); need(4 <= n <= 100, 'Bad header length')
    lines = [stream.readline().decode('utf-8-sig').strip().split(';') for _ in range(n - 1)]
    cols = lines[-1]; units = lines[-3]
    need(cols.count('ElImp') == cols.count('Tout') == 1, 'Ambiguous source variable')
    need(units[cols.index('ElImp')] == 'Wh' and units[cols.index('Tout')] == 'C', 'Wrong units')
    return cols


class Source:
    """Roster (sorted by building id) and byte streams of the source files; no value is decoded here."""
    def __init__(self):
        if NAME == 'cofactor':
            receipt = read(SOURCE / 'download_receipt_v1.json'); self.archive = SOURCE / receipt['filename']
            need(sha(self.archive) == receipt['sha256'], 'Archive digest differs')
            self.roster = sorted(read(SOURCE / 'profile_v2/metadata.json'), key=lambda x: int(x['building_id']))
            need(len(self.roster) == 45, 'Invalid building roster'); self.zip = zipfile.ZipFile(self.archive)
        else:
            self.zip = None; self.roster = read(E / 'oslo/roster.json')['roster']

    def open(self, item):
        return self.zip.open(item['source_file']) if self.zip else (OSLO / 'extracted' / item['source_file']).open('rb')


def oslo_roster():
    """Timestamp-only rule (declared in PROTOCOL.md): record starts on or before 2021-01-01 00:00 and reaches 2022-12-01 23:00."""
    receipt = read(OSLO / 'download_receipt.json'); pins = {}
    need(sha(OSLO / 'raw/Dataset_buildings_csv_files.zip') == next(f['sha256'] for f in receipt['downloaded_files'] if f['file_name'].endswith('.zip')), 'Archive digest differs')
    rows = []
    for path in sorted((OSLO / 'extracted').glob('export_*.txt')):
        with path.open('rb') as s:
            header(s); first = last = None; n = 0
            for raw in s:
                if not raw.strip():
                    continue
                t = clock(raw); need(last is None or t == last + timedelta(hours=1), 'Missing or duplicate source hour')
                first = first or t; last = t; n += 1
        keep = first <= datetime(2021, 1, 1) and last >= datetime(2022, 12, 1, 23)
        rows.append(dict(building_id=int(path.stem.split('_')[1]), source_file=path.name, first=str(first), last=str(last), hours=n, in_roster=bool(keep)))
        pins[path.name] = sha(path)
    roster = [dict(building_id=r['building_id'], source_file=r['source_file']) for r in rows if r['in_roster']]
    (E / 'oslo').mkdir(exist_ok=True)
    write(E / 'oslo/roster.json', dict(rule='first timestamp <= 2021-01-01T00:00 and last timestamp >= 2022-12-01T23:00 (timestamps only)',
                                       created_at=datetime.now().astimezone().isoformat(), buildings=len(roster), roster=roster,
                                       all_files=rows, source_sha256=pins, energy_values_decoded=0))
    log('OSLO_ROSTER', len(roster), 'of', len(rows))


def stream_rows(src, item):
    """Yield (timestamp, fields, columns) for consecutive hourly rows inside [START, END)."""
    with src.open(item) as s:
        cols = header(s); last = None
        for raw in s:
            if not raw.strip():
                continue
            t = clock(raw); need(last is None or t == last + timedelta(hours=1), 'Missing, duplicate or unordered source hour'); last = t
            if t >= END:
                break
            if t < START:
                continue
            fields = raw.rstrip(b'\r\n').split(b';'); need(len(fields) == len(cols), 'Data/header field count differs')
            yield t, fields, cols


# ------------------------------------------------------------------ prepare
def prepare():
    from panel import build_panel, make_exog, META, EXOG
    from proxy import diurnal_proxy
    from history_cleaning_v1 import clean_history
    from score_kernel_v2 import primary_transform, validate_grid
    dest = OUT / 'panel'; dest.mkdir(parents=True, exist_ok=False)
    src = Source(); roster = src.roster
    count = int((END - START) / timedelta(hours=1)); hh = int((ORIGIN - START) / timedelta(hours=1))
    times = pd.date_range(START, END, freq='h', inclusive='left')
    priors, weathers, futures, coverage = [], [], [], []
    if True:
        for site, m in enumerate(roster):
            b = int(m['building_id']); energy = np.full(hh, np.nan); temp = np.full(count, np.nan); seen = 0; future_seen = 0
            for t, fields, cols in stream_rows(src, m):
                k = int((t - START) / timedelta(hours=1))
                if t < ORIGIN:                      # the only energy decoding branch
                    energy[k] = number(fields[cols.index('ElImp')], True)
                else:
                    future_seen += 1
                temp[k] = number(fields[cols.index('Tout')], False)
                seen += 1
            coverage.append(dict(building_id=b, site_id=site, source_hours_in_span=seen, history_hours_present=seen - future_seen,
                                 future_hours_with_timestamps=future_seen, complete_window=bool(future_seen == 1488)))
            prior = pd.DataFrame(dict(original_row_id=site * STRIDE + np.arange(hh, dtype='int64'),
                                      building_id=b, meter=0, site_id=site, timestamp=times[:hh]))[META]
            mask, _ = clean_history(prior, energy, dataset=DS, cutoff=ORIGIN, role='refit')
            prior = prior.loc[mask].copy(); prior['target_log'] = primary_transform(energy[mask], DS).astype('float32')
            priors.append(prior)
            weathers.append(pd.DataFrame(dict(site_id=site, timestamp=times, air_temperature=temp, dew_temperature=np.nan)))
            futures.append(pd.DataFrame(dict(original_row_id=site * STRIDE + np.arange(hh, count, dtype='int64'),
                                             building_id=b, meter=0, site_id=site, timestamp=times[hh:]))[META])
            log('PREPARED', b, 'observed', int(mask.sum()), 'complete' if future_seen == 1488 else f'future hours {future_seen}')
    prior = pd.concat(priors, ignore_index=True); weather = pd.concat(weathers, ignore_index=True)
    future = validate_grid(pd.concat(futures, ignore_index=True), DS, str(ORIGIN.date()))
    catalog, y, mask, ids, mapping = build_panel(prior[META], prior.target_log.to_numpy(), future, ORIGIN, START)
    sites = sorted(catalog.site_id.unique().tolist()); past = weather.loc[weather.timestamp < ORIGIN]
    proxy, support = diurnal_proxy(past, origin=ORIGIN, sites=sites, columns=['air_temperature', 'dew_temperature'])
    observed = make_exog(weather, sites, START, END)
    proxy_exog = make_exog(pd.concat([past, proxy], ignore_index=True), sites, START, END)
    np.testing.assert_array_equal(observed[:, :hh], proxy_exog[:, :hh])
    future.to_parquet(dest / 'forecast_ledger.parquet', index=False)
    for scen, exog in [('observed_weather', observed), ('past_weather_proxy', proxy_exog)]:
        o = dest / scen; o.mkdir()
        for name, arr in [('past_log', y), ('past_mask', mask), ('past_row_ids', ids), ('calendar_weather', exog)]:
            np.save(o / (name + '.npy'), arr, allow_pickle=False)
        catalog.to_parquet(o / 'catalog.parquet', index=False); mapping.to_parquet(o / 'future_mapping.parquet', index=False)
        write(o / 'manifest.json', dict(dataset=f'{NAME}{ORIGIN.year}', origin=str(ORIGIN), history_start=str(START),
                                        history_hours=hh, horizon_hours=1488, context_hours=672, streams=len(catalog), sites=sites,
                                        exogenous_columns=EXOG, weather_scenario=scen, outer_rows=len(future),
                                        eligible_streams=int(catalog.sequence_eligible.sum()), future_energy_decoded=False))
    pd.DataFrame(coverage).to_csv(dest / 'coverage.csv', index=False); support.to_csv(dest / 'proxy_support.csv', index=False)
    write(dest / 'completion.json', dict(completed_at=datetime.now().astimezone().isoformat(), origin=str(ORIGIN),
                                         energy_decoding_end_exclusive=str(ORIGIN), future_energy_rows_decoded=0,
                                         negative_history_readings_set_missing=NEGATIVE['history_energy'],
                                         artifact_pins={str(p.relative_to(OUT)): sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}))
    log('PREPARE_DONE complete windows:', sum(c['complete_window'] for c in coverage), 'eligible', int(catalog.sequence_eligible.sum()))


# ------------------------------------------------------------------ tree and hurdle
def load_legacy():
    spec = importlib.util.spec_from_file_location('existing_cofactor_tree_worker', TREE / 'worker.py')
    legacy = importlib.util.module_from_spec(spec); sys.path.insert(0, str(TREE)); spec.loader.exec_module(legacy)
    return legacy


def population():
    """Native history decoded again from the archive (timestamp bounded first), as in the frozen 2021 tree runner."""
    from training_population_v1 import prepare as prep_pop, META, UNITS
    legacy = load_legacy()
    root = OUT / 'panel/observed_weather'; m = read(root / 'manifest.json')
    cat = pd.read_parquet(root / 'catalog.parquet'); mask = np.load(root / 'past_mask.npy')
    logs = np.load(root / 'past_log.npy'); ids = np.load(root / 'past_row_ids.npy')
    src = Source(); roster = src.roster; allmeta, native = [], []
    if True:
        for site, item in enumerate(roster):
            values = np.full(m['history_hours'], np.nan)
            for t, fields, cols in stream_rows(src, item):
                if t >= ORIGIN:
                    break
                values[int((t - START) / timedelta(hours=1))] = number(fields[cols.index('ElImp')], True)
            times = pd.date_range(START, periods=m['history_hours'], freq='h')
            meta = pd.DataFrame(dict(original_row_id=site * STRIDE + np.arange(m['history_hours'], dtype='int64'),
                                     building_id=int(item['building_id']), meter=0, site_id=site, timestamp=times))[META]
            allmeta.append(meta); native.append(values)
    meta = pd.concat(allmeta, ignore_index=True); native = np.concatenate(native)
    pop, audit = prep_pop(meta, native, dataset=DS, outer_origin=str(ORIGIN.date()), target_unit=UNITS[DS], seed=20261009, validation_cap=None)
    series, hours = np.where(mask); prior_ids = ids[series, hours]; order = np.argsort(prior_ids)
    np.testing.assert_array_equal(pop.original_row_id, prior_ids[order])
    np.testing.assert_array_equal(pop.target_log, logs[series, hours][order])
    exog = np.load(root / 'calendar_weather.npy', mmap_mode='r')
    x = legacy.features(cat, exog, m['sites'], series[order], hours[order], m['history_start'], m['exogenous_columns'])
    x.index = pd.Index(pop.original_row_id, name='original_row_id')
    previous = read(TREE / 'runs/2020-01-01/fit_spec.json'); need(list(x) == previous['columns'], 'Feature recipe changed')
    if NAME == 'cofactor':
        need(x.building_id.cat.categories.tolist() == previous['categorical_building_vocabulary'], 'Building vocabulary changed')
    mapping = pd.read_parquet(root / 'future_mapping.parquet'); px = {}
    for scen in SCENARIOS:
        q = OUT / 'panel' / scen; f = pd.read_parquet(q / 'future_mapping.parquet'); pd.testing.assert_frame_equal(f, mapping)
        e = np.load(q / 'calendar_weather.npy', mmap_mode='r')
        np.testing.assert_array_equal(e[:, :m['history_hours']], exog[:, :m['history_hours']])
        zf = legacy.features(cat, e, m['sites'], f.series_index.to_numpy(), f.horizon_hour.to_numpy() + m['history_hours'],
                             m['history_start'], m['exogenous_columns'])
        zf.index = pd.Index(f.original_row_id, name='original_row_id'); px[scen] = zf
    return legacy, cat, mask, logs, mapping, pop, x, px, META, audit


def tree():
    from tree_training_v1 import fit
    legacy, cat, mask, logs, mapping, pop, x, px, META, audit = population()
    dest = OUT / 'tree'; dest.mkdir(exist_ok=False)
    log('TREE population', len(pop), 'early', int(pop.selection_validation.sum()))
    preds, receipt = fit(pop, x, px, dataset=DS, meter=0, out=dest / 'fit', cap=9999, patience=60)
    history, eligible, fallback = legacy.forecasts(logs, mask); np.testing.assert_array_equal(eligible, cat.sequence_eligible)
    s = mapping.series_index.to_numpy(); h = mapping.horizon_hour.to_numpy(); ok = eligible[s]; fb = fallback[s]
    for scen, p in preds.items():
        p = np.where(ok, p, fb)
        for arm, v in [('lgb127', p), ('half_lgb_weekly', (p + history['weekly_mean28d'][s, h]) / 2)]:
            need(np.isfinite(v).all() and (v >= 0).all(), 'Invalid forecast')
            f = mapping[META].copy(); f['prediction_log'] = v; f.to_parquet(dest / f'{scen}_{arm}.parquet', index=False)
    write(dest / 'receipt.json', dict(fit=receipt, population=audit, completed=datetime.now().astimezone().isoformat()))
    log('TREE_DONE rounds', receipt['selected_rounds'], 'seconds', round(receipt['wall_seconds'], 1))


def hurdle():
    from hurdle_training_v1 import fit
    legacy, cat, mask, logs, mapping, pop, x, px, META, audit = population()
    need(pop.selection_validation.equals(pop.timestamp.ge(pd.Timestamp(ORIGIN) - pd.Timedelta(hours=672))), 'Changed selector population')
    dest = OUT / 'hurdle'; dest.mkdir(exist_ok=False)
    preds, parts, receipt = fit(pop, x, px, dataset=DS, meter=0, out=dest / 'fit', cap=9999, patience=60)
    history, eligible, fallback = legacy.forecasts(logs, mask)
    s = mapping.series_index.to_numpy(); ok = eligible[s]
    for scen, p in preds.items():
        p = np.where(ok, p, fallback[s]); need(np.isfinite(p).all() and (p >= 0).all(), 'Invalid hurdle forecast')
        f = mapping[META].copy(); f['prediction_log'] = p; f.to_parquet(dest / f'{scen}_ordinary_hurdle.parquet', index=False)
    write(dest / 'receipt.json', dict(fit=receipt, completed=datetime.now().astimezone().isoformat()))
    log('HURDLE_DONE rounds', receipt['selected_rounds'], 'seconds', round(receipt['wall_seconds'], 1))


# ------------------------------------------------------------------ scenario X: install the saved-model forecasts and the panel
def exante():
    """Copies the scenario-X panel and writes the LightGBM / hurdle forecasts under X (made by ../T1B_scenario/predict_cpu.py
    from the saved models, no refit) in the layout of the two standard weather settings. No target is read."""
    import shutil
    from score_kernel_v2 import META
    legacy = load_legacy(); code = {'cofactor': 'C22', 'oslo': 'OSL'}[NAME]; src = E.parent / 'T1B_scenario'
    shutil.copytree(src / 'panels' / code / str(ORIGIN.date()) / 'exante_weather', OUT / 'panel/exante_weather')
    root = OUT / 'panel/observed_weather'; mapping = pd.read_parquet(root / 'future_mapping.parquet')
    logs = np.load(root / 'past_log.npy'); mask = np.load(root / 'past_mask.npy')
    for name in ['past_log.npy', 'past_mask.npy']:
        np.testing.assert_array_equal(np.load(OUT / 'panel/exante_weather' / name), np.load(root / name))
    f = pd.read_parquet(src / 'forecasts' / code / str(ORIGIN.date()) / 'exante_weather_L_H.parquet')
    np.testing.assert_array_equal(f.original_row_id.to_numpy(), mapping.original_row_id.to_numpy())
    history, eligible, fallback = legacy.forecasts(logs, mask); s = mapping.series_index.to_numpy(); h = mapping.horizon_hour.to_numpy()
    np.testing.assert_allclose(f.L.to_numpy()[~eligible[s]], fallback[s][~eligible[s]], rtol=0, atol=1e-12)
    for folder, arm, v in [('tree', 'lgb127', f.L.to_numpy()), ('tree', 'half_lgb_weekly', (f.L.to_numpy() + history['weekly_mean28d'][s, h]) / 2),
                           ('hurdle', 'ordinary_hurdle', f.H.to_numpy())]:
        need(np.isfinite(v).all() and (v >= 0).all(), 'Invalid forecast')
        g = mapping[META].copy(); g['prediction_log'] = v; path = OUT / folder / f'exante_weather_{arm}.parquet'
        need(not path.exists(), 'Scenario-X forecast already installed'); g.to_parquet(path, index=False)
    log('EXANTE_INSTALLED', NAME, ORIGIN.date())


# ------------------------------------------------------------------ foundation (GPU)
JOBS = [(f, s) for f in ['Chronos2', 'TimesFM3'] for s in ALL_SCENARIOS]


def worker(i):
    import torch
    from sequence_models_v2 import foundation_predict
    from cofactor_foundation_finalize_v1 import finalize
    fam, scen = JOBS[i]
    need(torch.cuda.is_available(), 'CUDA unavailable')
    free, _ = torch.cuda.mem_get_info(); need(free >= 12288 * 1024 ** 2, 'Less than 12 GiB GPU memory free (frozen headroom rule)')
    torch.cuda.set_per_process_memory_fraction(1 / 3); torch.set_num_threads(2)
    torch.manual_seed(20261009); np.random.seed(20261009); torch.cuda.reset_peak_memory_stats()
    root = OUT / 'panel' / scen; out = OUT / 'foundation' / scen / fam; out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    raw, details = foundation_predict(fam, root, 0, out); raw = raw[['unique_id', 'ds', 'prediction_log']]
    raw.to_parquet(out / 'raw_predictions.parquet', index=False)
    mapping = pd.read_parquet(root / 'future_mapping.parquet'); cat = pd.read_parquet(root / 'catalog.parquet')
    base = pd.read_parquet(OUT / 'tree' / f'{scen}_lgb127.parquet')      # only for the declared ineligible-stream fallback
    frame = finalize(raw, mapping, cat, base, str(ORIGIN.date())); frame.to_parquet(out / 'predictions.parquet', index=False)
    write(out / 'result.json', dict(family=fam, scenario=scen, details=details, wall_seconds=time.perf_counter() - t0,
                                    GPU=torch.cuda.get_device_name(0), peak_bytes=torch.cuda.max_memory_allocated()))
    log('FOUNDATION_DONE', fam, scen)


def foundation():
    for i in range(len(JOBS)):
        r = subprocess.run([str(PY_GPU), '-X', 'utf8', '-u', str(Path(__file__)), 'worker', '--dataset', NAME, '--origin', str(ORIGIN.date()), '--job', str(i)], cwd=str(E))
        need(r.returncode == 0, f'Foundation job {i} failed')


# ------------------------------------------------------------------ assemble and hash
def assemble():
    from score_kernel_v2 import META, validate_grid, align
    from confirmatory_fusion_v1 import half_hurdle_equal4
    from history_baselines_v1 import predict_history
    root = OUT / 'panel/observed_weather'
    ledger = validate_grid(pd.read_parquet(OUT / 'panel/forecast_ledger.parquet'), DS, str(ORIGIN.date()))
    cat = pd.read_parquet(root / 'catalog.parquet'); mapping = pd.read_parquet(root / 'future_mapping.parquet')
    y = np.load(root / 'past_log.npy'); mask = np.load(root / 'past_mask.npy')
    eligible = mask[:, -672:].sum(axis=1) >= 168; np.testing.assert_array_equal(eligible, cat.sequence_eligible)
    n = mask.sum(axis=1); sums = np.where(mask, y, 0).sum(axis=1, dtype='float64')
    fallback = np.divide(sums, n, out=np.full(len(n), sums.sum() / n.sum()), where=n > 0)
    weekly = np.repeat(fallback[:, None], 1488, axis=1)
    weekly[eligible] = predict_history(y[eligible, -672:], mask[eligible, -672:])['weekly_mean28d']
    wk = align(mapping[META].assign(prediction_log=weekly[mapping.series_index, mapping.horizon_hour]), ledger, 'prediction_log')
    cov = pd.read_csv(OUT / 'panel/coverage.csv'); keep = set(cov.loc[cov.complete_window, 'building_id'])
    hour = ((ledger.timestamp - pd.Timestamp(ORIGIN)) / pd.Timedelta(hours=1)).to_numpy()
    ha = 0.25 + 0.375 * np.minimum(1.0, hour / 336.0)          # frozen HA14 rule (H_horizon_rule/CHANGES.md)
    recent = np.where(mask[:, -8760:], y[:, -8760:], -np.inf).max(axis=1)          # largest log1p value of the last 8,760 h per stream
    cap_stream = np.where(np.isfinite(recent), np.log1p(2 * np.expm1(np.maximum(recent, 0))), np.inf)
    cap = align(mapping[META].assign(prediction_log=cap_stream[mapping.series_index.to_numpy()]), ledger, 'prediction_log')
    dest = OUT / 'sealed'; dest.mkdir(exist_ok=False); rows = []
    for scen in ALL_SCENARIOS:
        src = {'L': OUT / 'tree' / f'{scen}_lgb127.parquet', 'LS': OUT / 'tree' / f'{scen}_half_lgb_weekly.parquet',
               'H': OUT / 'hurdle' / f'{scen}_ordinary_hurdle.parquet', 'C': OUT / 'foundation' / scen / 'Chronos2/predictions.parquet',
               'T': OUT / 'foundation' / scen / 'TimesFM3/predictions.parquet'}
        v = {k: align(pd.read_parquet(p)[META + ['prediction_log']], ledger, 'prediction_log') for k, p in src.items()}
        E3 = np.mean([v['L'], wk, v['C']], axis=0); E4 = np.mean([v['L'], wk, v['C'], v['T']], axis=0)
        np.testing.assert_array_equal(v['LS'], .5 * v['L'] + .5 * wk)
        models = {'direct_lgb127': v['L'], 'weekly_profile': wk, 'chronos2': v['C'], 'timesfm3': v['T'], 'ordinary_hurdle': v['H'],
                  'half_lgb_weekly': v['LS'], 'equal3_chronos': E3, 'equal4': E4,
                  'half_hurdle_equal4': half_hurdle_equal4(E4, v['H']), 'half_lgb_equal4': 0.5 * v['L'] + 0.5 * E4,
                  'horizon_aware14': ha * v['L'] + (1 - ha) * (wk + v['C'] + v['T']) / 3}
        # T1-C arms (native units, registered in T1C_towt/CHANGES.md); stored as log1p of the native forecast
        Wa = np.load(E.parent / 'T1C_towt/forecasts' / {'cofactor': 'C22', 'oslo': 'OSL'}[NAME] / str(ORIGIN.date()) / f'{scen}_W.npy')
        W = align(mapping[META].assign(prediction_log=Wa[mapping.series_index.to_numpy(), mapping.horizon_hour.to_numpy()]), ledger, 'prediction_log')
        nl, ns, nc, nt = np.expm1(v['L']), np.expm1(wk), np.expm1(v['C']), np.expm1(v['T']); W = np.where(np.isfinite(W), W, nl)
        models.update({'towt': np.log1p(W), 'native_equal4': np.log1p((nl + ns + nc + nt) / 4),
                       'native_equal5': np.log1p((nl + ns + nc + nt + W) / 5), 'native_lgb_weekly_towt': np.log1p((nl + ns + W) / 3)})
        # guarded arms (T1C_towt/CHANGES.md addendum): cap = twice the largest hourly value of the last 8,760 h of history
        g = lambda q: np.minimum(q, cap)
        models['guarded_equal4'] = (g(v['L']) + g(wk) + g(v['C']) + g(v['T'])) / 4
        models['guarded_native_equal5'] = np.log1p((np.expm1(g(v['L'])) + np.expm1(g(wk)) + np.expm1(g(v['C'])) + np.expm1(g(v['T'])) + np.minimum(W, np.expm1(cap))) / 5)
        sel = ledger.building_id.isin(keep).to_numpy()
        for name, p in models.items():
            f = ledger.loc[sel].copy(); f['prediction_log'] = p[sel]
            need(np.isfinite(f.prediction_log).all() and (f.prediction_log >= 0).all(), 'Invalid forecast')
            path = dest / f'{scen}_{name}.parquet'; f.to_parquet(path, index=False)
            rows.append(dict(dataset=f'{NAME}{ORIGIN.year}', origin=str(ORIGIN.date()), weather=scen, method=name,
                             file=path.name, rows=len(f), streams=int(f.building_id.nunique()), sha256=sha(path)))
    pd.DataFrame(rows).to_csv(OUT / 'forecast_hash_manifest.csv', index=False)
    write(dest / 'sealed.json', dict(sealed_at=datetime.now().astimezone().isoformat(), forecasts=len(rows), buildings=len(keep),
                                     energy_at_or_after_origin_decoded=False))
    log('SEALED', len(rows), 'forecast files for', len(keep), 'buildings')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['roster', 'prepare', 'tree', 'hurdle', 'exante', 'foundation', 'worker', 'assemble'])
    p.add_argument('--dataset', required=True, choices=list(CONFIG)); p.add_argument('--origin'); p.add_argument('--job', type=int); a = p.parse_args()
    if a.stage == 'roster':
        NAME = a.dataset; need(NAME == 'oslo', 'Only the Oslo roster is built by rule'); oslo_roster(); sys.exit(0)
    configure(a.dataset, a.origin)
    if a.stage == 'worker':
        worker(a.job)
    else:
        {'prepare': prepare, 'tree': tree, 'hurdle': hurdle, 'exante': exante, 'foundation': foundation, 'assemble': assemble}[a.stage]()
