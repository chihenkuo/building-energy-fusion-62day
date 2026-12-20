"""T1-A scoring run. Decodes forecast-window targets ONCE, after all forecasts are hash-listed.

Order enforced by the code:
  1. `seal` : concatenates the per-origin manifests into forecast_hash_manifest.csv, re-hashes every forecast file and
              writes manifest_seal.json. No target is read.
  2. `score`: refuses to run without the seal or if scores already exist; verifies every file hash again; only then
              decodes the targets and writes per-stream aggregates (no model or rule is fitted here).
Metric definitions follow the submitted manuscript (see PROTOCOL.md section 5).
"""
import os, sys, json, hashlib, argparse
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
SCORES = E / 'scores'
SHORT = {'direct_lgb127': 'L', 'weekly_profile': 'S', 'chronos2': 'C', 'timesfm3': 'T', 'ordinary_hurdle': 'H', 'half_lgb_weekly': 'L+S',
         'equal3_chronos': 'E3', 'equal4': 'E4', 'half_hurdle_equal4': 'H4', 'half_lgb_equal4': 'L4', 'horizon_aware14': 'HA14',
         'towt': 'W', 'native_equal4': 'E4n', 'native_equal5': 'E5n', 'native_lgb_weekly_towt': 'E3w',
         'guarded_equal4': 'E4g', 'guarded_native_equal5': 'E5g'}
PLAN = {'C22': ('cofactor', ['2022-01-01']), 'OSL': ('oslo', ['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01']),
        'BNC': ('bnc', ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01'])}
KEYS = ['building_id', 'meter', 'site_id']


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def manifests():
    frames = []
    for code, (folder, origins) in PLAN.items():
        for o in origins:
            path = E / folder / f'outputs_{o}' / 'forecast_hash_manifest.csv'
            need(path.exists(), f'Missing forecast manifest: {path}')
            f = pd.read_csv(path); f['code'] = code; f['folder'] = f'{folder}/outputs_{o}/sealed'; frames.append(f)
    return pd.concat(frames, ignore_index=True)


def verify(man):
    for r in man.itertuples():
        need(sha(E / r.folder / r.file) == r.sha256, f'Forecast file changed after sealing: {r.folder}/{r.file}')


def seal():
    need(not (E / 'manifest_seal.json').exists(), 'Seal already exists')
    man = manifests(); verify(man)
    expected = {'C22': 3 * 17, 'OSL': 4 * 3 * 17, 'BNC': 4 * 3 * 20}
    for code, n in expected.items():
        need(int((man.code == code).sum()) == n, f'Incomplete forecast set for {code}')
    man.to_csv(E / 'forecast_hash_manifest.csv', index=False)
    code_files = ['score_t1a.py', 'summarize_t1a.py', 'portfolio_runner.py', 'bnc_runner.py', 'PROTOCOL.md']
    out = dict(sealed_at=datetime.now().astimezone().isoformat(), forecasts=len(man), manifest_sha256=sha(E / 'forecast_hash_manifest.csv'),
               code_sha256={f: sha(E / f) for f in code_files}, targets_decoded_before_seal=False)
    (E / 'manifest_seal.json').write_text(json.dumps(out, indent=2), encoding='utf8'); print(json.dumps(out, indent=2))


# ------------------------------------------------------------------ targets (decoded only inside `score`)
def truth_portfolio(dataset, origin):
    import portfolio_runner as pr
    pr.configure(dataset, origin); src = pr.Source(); rows = []
    hh = int((pr.ORIGIN - pr.START) / timedelta(hours=1)); negatives = 0
    for site, item in enumerate(src.roster):
        v = np.full(1488, np.nan)
        for t, fields, cols in pr.stream_rows(src, item):
            if t < pr.ORIGIN:
                continue
            token = fields[cols.index('ElImp')].strip().lower()
            if token in [b'', b'nan', b'na', b'null']:
                continue
            x = float(token.decode('ascii'))
            if not np.isfinite(x) or x < 0:
                negatives += 1; continue
            v[int((t - pr.ORIGIN) / timedelta(hours=1))] = x / 1000.0
        rows.append(pd.DataFrame(dict(original_row_id=site * pr.STRIDE + np.arange(hh, hh + 1488, dtype='int64'), target_native=v)))
    return pd.concat(rows, ignore_index=True), negatives


def truth_bnc(origin):
    import bnc_runner as br
    br.configure(origin); cat = pd.read_parquet(br.BASE / 'streams.parquet'); native = np.full((len(cat), 1488), np.nan); negatives = 0
    times = pd.date_range(br.ORIGIN, periods=1488, freq='h')
    for meter, name in br.FILES.items():
        part = cat[cat.meter == meter]
        f = pd.read_csv(br.BDG / f'{name}.csv', usecols=['timestamp'] + part.bdg2_name.tolist(), skiprows=range(1, br.HH + 1), nrows=1488, parse_dates=['timestamp'])
        need((f.timestamp.to_numpy() == times.to_numpy()).all(), 'Target grid differs')
        v = f[part.bdg2_name.tolist()].to_numpy(dtype='float64').T; bad = ~np.isfinite(v) | (v < 0); negatives += int((v < 0).sum()); v[bad] = np.nan
        native[part.series_index.to_numpy()] = v
    k = np.repeat(cat.series_index.to_numpy(dtype='int64'), 1488); h = np.tile(np.arange(br.HH, br.HH + 1488, dtype='int64'), len(cat))
    return pd.DataFrame(dict(original_row_id=(1 << 48) + k * br.STRIDE + h, target_native=native.reshape(-1))), negatives


def score():
    need((E / 'manifest_seal.json').exists(), 'Seal the forecast manifest first')
    need(not SCORES.exists(), 'Scores already exist: the targets are decoded once')
    seal_info = json.loads((E / 'manifest_seal.json').read_text(encoding='utf8'))
    need(sha(E / 'forecast_hash_manifest.csv') == seal_info['manifest_sha256'], 'Manifest changed after sealing')
    need(sha(E / 'score_t1a.py') == seal_info['code_sha256']['score_t1a.py'], 'Scoring code changed after sealing')
    man = pd.read_csv(E / 'forecast_hash_manifest.csv'); verify(man)
    SCORES.mkdir(); band_rows, native_rows, receipts = [], [], []
    for code, (folder, origins) in PLAN.items():
        for origin in origins:
            truth, negatives = truth_bnc(origin) if code == 'BNC' else truth_portfolio(folder, origin)
            part = man[(man.code == code) & (man.origin == origin)]
            for r in part.itertuples():
                f = pd.read_parquet(E / r.folder / r.file).merge(truth, on='original_row_id', how='left', validate='one_to_one')
                obs = f.target_native.notna().to_numpy(); y = f.target_native.to_numpy()[obs]; p = f.prediction_log.to_numpy(dtype='float64')[obs]
                need(np.isfinite(p).all() and (p >= 0).all(), 'Invalid sealed forecast')
                # rounding order of each frozen recipe (score_kernel_v2.primary_transform)
                ylog = np.log1p(y.astype('float32')).astype('float64') if code == 'BNC' else np.log1p(y).astype('float32').astype('float64')
                sel = f.loc[obs, KEYS].reset_index(drop=True)
                el = ((f.timestamp.to_numpy()[obs] - np.datetime64(origin)) / np.timedelta64(1, 'h'))
                g = sel.copy(); g['band'] = np.where(el < 168, 'd1_7', np.where(el < 672, 'd8_28', 'd29_62')); g['n'] = 1; g['sse'] = (p - ylog) ** 2
                b = g.groupby(KEYS + ['band'], as_index=False)[['n', 'sse']].sum()
                method = SHORT.get(r.method, r.method)
                band_rows.append(b.assign(code=code, origin=origin, weather=r.weather, method=method))
                yhat = np.clip(np.expm1(p), 0, None)
                s = sel.copy(); s['n'] = 1; s['y'] = y; s['yhat'] = yhat; s['res'] = y - yhat; s['res2'] = (y - yhat) ** 2; s['zero'] = (y == 0).astype('int64')
                native_rows.append(s.groupby(KEYS, as_index=False)[['n', 'y', 'yhat', 'res', 'res2', 'zero']].sum().assign(code=code, origin=origin, weather=r.weather, method=method))
            receipts.append(dict(code=code, origin=origin, target_rows=int(truth.target_native.notna().sum()), grid_rows=len(truth),
                                 negative_or_nonfinite_targets_set_missing=negatives, forecasts_scored=len(part)))
            print(datetime.now().strftime('%H:%M:%S'), 'SCORED', code, origin, receipts[-1], flush=True)
    pd.concat(band_rows, ignore_index=True).to_csv(SCORES / 'stream_band_sse.csv', index=False)
    pd.concat(native_rows, ignore_index=True).to_csv(SCORES / 'stream_native.csv', index=False)
    (SCORES / 'scoring_receipt.json').write_text(json.dumps(dict(scored_at=datetime.now().astimezone().isoformat(), manifest_sha256=seal_info['manifest_sha256'],
                                                                 windows=receipts), indent=2), encoding='utf8')
    print('SCORING_DONE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['seal', 'score']); a = p.parse_args()
    {'seal': seal, 'score': score}[a.stage]()
