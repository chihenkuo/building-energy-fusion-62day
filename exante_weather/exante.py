"""Ex-ante weather scenario X (rules fixed in CHANGES.md): GEFS forecast for days 0-10, linear transition to an
ERA5-based climatology until day 14, climatology afterwards. Only weather files and pre-origin observations are used.

build(dataset, origin) writes a panel folder `panels/<dataset>/<origin>/exante_weather/` with the same layout as the
frozen panels (so the foundation models and TOWT can read it) and returns a weather-quality table.
"""
import os, sys, json, shutil, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; R = HERE.parents[1]
W = HERE.parent / 'T1B_exante_weather/out'
sys.path.insert(0, str(HERE.parent / 'T1C_towt')); sys.path.insert(0, str(R / 'stage4_time_series'))
from run_towt import panel as panel_path
BNC_ROSTER = HERE.parent / 'T1A_unseen/bnc/roster.json'
SITES = pd.read_csv(W / 'sites.csv').set_index('site')
USABLE = {'ok', 'corrected', 'proposed'}
HOURS = 1488
_cache = {}


def gefs():
    if 'g' not in _cache:
        g = pd.read_parquet(W / 'gefs_site_forecasts.parquet'); g = g[g.member == 'c00'].copy(); g['origin'] = g.origin_local.astype(str)
        _cache['g'] = g
    return _cache['g']


def era5(site):
    if ('e', site) not in _cache:
        e = pd.read_parquet(W / 'era5_site_hourly.parquet', filters=[('site', '==', site)])
        e.index = e.time_utc.dt.tz_localize(None) + pd.Timedelta(hours=int(SITES.loc[site, 'std_utc_offset_h']))      # local standard clock
        _cache[('e', site)] = e[['temperature_2m', 'dew_point_2m']].rename(columns={'temperature_2m': 't', 'dew_point_2m': 'dew'}).sort_index()
    return _cache[('e', site)]


def usable(site):
    return site in SITES.index and SITES.loc[site, 'coordinate_status'] in USABLE and site in set(gefs().site)


def day365(idx):
    doy = idx.dayofyear.to_numpy().copy(); leap = idx.is_leap_year
    doy[leap & (doy > 59)] -= 1                     # 29 February shares the slot of 28 February
    return doy - 1


def climatology(site, var, origin):
    """ERA5 mean by day of year and hour, years 2011 .. origin.year - 1, circular 15-day smoothing; returns (365, 24)."""
    e = era5(site)[var]; e = e[(e.index.year >= 2011) & (e.index.year < origin.year)]
    assert e.index.year.nunique() >= 5, f'too few climatology years for {site}'
    t = pd.DataFrame({'d': day365(e.index), 'h': e.index.hour, 'v': e.to_numpy()}).groupby(['d', 'h']).v.mean().unstack('h').reindex(range(365)).to_numpy()
    padded = np.concatenate([t[-7:], t, t[:7]], axis=0)
    return np.stack([np.nanmean(padded[i:i + 15], axis=0) for i in range(365)])


def series_x(site, var, origin, station):
    """Scenario-X series of `var` ('t' or 'dew') for the 1,488 forecast hours; `station` = pre-origin observations (local clock)."""
    origin = pd.Timestamp(origin); fut = pd.date_range(origin, periods=HOURS, freq='h'); off = int(SITES.loc[site, 'std_utc_offset_h'])
    station = station[station.index < origin].dropna()
    g = gefs(); g = g[(g.site == site) & (g.origin == str(origin.date()))]
    source = 'operational' if (g.source == 'operational').any() else 'reforecast_v12'
    g = g[g.source == source].sort_values('valid_time_utc')
    col = {'t': 't2m_c', 'dew': 'dew2m_c'}[var]
    raw = pd.Series(g[col].to_numpy(), index=(g.valid_time_utc.dt.tz_localize(None) + pd.Timedelta(hours=off)).to_numpy())
    hourly = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq='h')).interpolate('time')
    both = pd.concat([station, hourly], axis=1, join='inner').dropna()               # forecast hours valid before the origin
    d = float((both.iloc[:, 0] - both.iloc[:, 1]).mean()) if len(both) >= 6 else 0.0
    fc = hourly.reindex(fut).to_numpy() + d
    clim = climatology(site, var, origin)
    e = era5(site)[var]; last = station[station.index >= origin - pd.Timedelta(days=365)]
    j = pd.concat([last, e], axis=1, join='inner').dropna(); diff = j.iloc[:, 0] - j.iloc[:, 1]
    a = diff.groupby(diff.index.hour).mean().reindex(range(24)).fillna(diff.mean() if len(diff) else 0.0).to_numpy()
    cl = clim[day365(fut), fut.hour] + a[fut.hour]
    h = np.arange(HOURS, dtype='float64'); w = np.clip((336.0 - h) / 96.0, 0.0, 1.0)      # 1 until day 10, 0 from day 14
    w = np.where(np.isfinite(fc), w, 0.0)
    x = w * np.where(np.isfinite(fc), fc, 0.0) + (1 - w) * cl
    return x, dict(site=site, var=var, source=source, pre_origin_overlap_hours=len(both), forecast_offset=d, station_minus_era5=float(np.mean(a)),
                   climatology_years=f'2011-{origin.year - 1}')


def site_names(dataset):
    if dataset == 'bdg2017':
        return {int(k): s for s, k in SITES.site_id_kaggle.dropna().items()}
    if dataset == 'BNC':
        return {int(c): s for s, c in json.loads(BNC_ROSTER.read_text(encoding='utf8'))['sites'].items()}
    return None                                    # single-city portfolios: every "site" is one building's own thermometer


def build(dataset, origin):
    src_obs = panel_path(dataset, origin, 'observed_weather'); src_proxy = panel_path(dataset, origin, 'past_weather_proxy')
    m = json.loads((src_proxy / 'manifest.json').read_text(encoding='utf-8-sig')); sites = m['sites']; hh = int(m['history_hours'])
    start = pd.Timestamp(m['history_start']); o = pd.Timestamp(m['origin']); times = pd.date_range(start, periods=hh + HOURS, freq='h')
    obs = np.load(src_obs / 'calendar_weather.npy'); x = np.load(src_proxy / 'calendar_weather.npy').copy()
    assert np.array_equal(obs[:, :hh], x[:, :hh]) and x.shape[1] == hh + HOURS
    names = site_names(dataset); city = {'cofactor2021': 'Drammen', 'C22': 'Drammen', 'OSL': 'Oslo'}.get(dataset); info = []; quality = []
    for i, s in enumerate(sites):
        name = names[int(s)] if names else city
        for var, c, cm in [('t', 6, 8), ('dew', 7, 9)]:
            hist_ok = obs[i, :hh, cm] == 0
            if var == 'dew' and names is None:
                continue                            # COFACTOR / Oslo recipes use air temperature only
            if not usable(name) or hist_ok.sum() < 24:
                info.append(dict(site_index=int(s), site=name, var=var, source='28-day proxy (no usable coordinate or no history)')); continue
            station = pd.Series(np.where(hist_ok, obs[i, :hh, c], np.nan), index=times[:hh])
            v, meta = series_x(name, var, o, station); x[i, hh:, c] = v.astype('float32'); x[i, hh:, cm] = 0
            info.append(dict(site_index=int(s), **meta))
        if x[i, hh:, 9].max() == 0 and x[i, hh:, 8].max() == 0 and names is not None:
            x[i, hh:, 7] = np.minimum(x[i, hh:, 7], x[i, hh:, 6])               # dew point not above air temperature
        fo = obs[i, hh:, 8] == 0
        for label, arr in [('proxy', np.load(src_proxy / 'calendar_weather.npy', mmap_mode='r')[i, hh:, 6]), ('exante', x[i, hh:, 6])]:
            for band, lo, hi in [('d1_7', 0, 168), ('d8_14', 168, 336), ('d15_28', 336, 672), ('d29_62', 672, 1488)]:
                k = fo[lo:hi]
                if k.any():
                    quality.append(dict(dataset=dataset, origin=origin, site_index=int(s), site=name, scenario=label, band=band,
                                        mae=float(np.abs(np.asarray(arr[lo:hi])[k] - obs[i, hh + lo:hh + hi, 6][k]).mean()),
                                        bias=float((np.asarray(arr[lo:hi])[k] - obs[i, hh + lo:hh + hi, 6][k]).mean()), n=int(k.sum())))
    dest = HERE / 'panels' / dataset / origin / 'exante_weather'; dest.mkdir(parents=True, exist_ok=False)
    np.save(dest / 'calendar_weather.npy', x, allow_pickle=False)
    for f in ['past_log.npy', 'past_mask.npy', 'past_row_ids.npy', 'catalog.parquet', 'future_mapping.parquet']:
        shutil.copy2(src_proxy / f, dest / f)
    wsrc = src_proxy / 'weather.parquet'
    if dataset == 'bdg2017' and origin == '2017-01-01':                         # the January run keeps its weather tables with the metadata
        wsrc = R / 'independent_january_preparation_v1/bdg2017_01_metadata/past_weather_proxy/weather.parquet'
    if wsrc.exists():                                                            # BDG recipes: full covariate table for the 67 features
        wx = pd.read_parquet(wsrc); wx = wx.sort_values(['site_id', 'timestamp']).reset_index(drop=True)
        for i, s in enumerate(sites):
            rows = (wx.site_id == s) & (wx.timestamp >= o); t = wx.loc[rows, 'timestamp']; k = ((t - o) / pd.Timedelta(hours=1)).to_numpy().astype(int)
            for c, cm, colname in [(6, 8, 'air_temperature'), (7, 9, 'dew_temperature')]:
                wx.loc[rows, colname] = np.where(x[i, hh + k, cm] == 0, x[i, hh + k, c].astype('float64'), np.nan)
        # future hours that the proxy table lacks are added so that every forecast hour of a usable site carries scenario X
        wx.to_parquet(dest / 'weather.parquet', index=False)
    m2 = dict(m); m2.update(weather_scenario='exante_weather', built_at=datetime.now().astimezone().isoformat(), scenario_sources=info,
              source_files_sha256={f: hashlib.sha256((W / f).read_bytes()).hexdigest() for f in ['gefs_site_forecasts.parquet', 'era5_site_hourly.parquet', 'sites.csv']})
    (dest / 'manifest.json').write_text(json.dumps(m2, indent=2, default=str), encoding='utf8')
    return pd.DataFrame(quality), pd.DataFrame(info)


if __name__ == '__main__':
    plan = {'cofactor2021': ['2021-01-01', '2021-04-01', '2021-07-01', '2021-10-01'], 'bdg2017': ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01'],
            'C22': ['2022-01-01'], 'OSL': ['2022-01-01', '2022-04-01', '2022-07-01', '2022-10-01'], 'BNC': ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']}
    only = sys.argv[1:]; q, inf = [], []
    for ds, origins in plan.items():
        if only and ds not in only:
            continue
        for o in origins:
            a, b = build(ds, o); q.append(a); inf.append(b.assign(dataset=ds, origin=o)); print(datetime.now().strftime('%H:%M:%S'), 'BUILT', ds, o, flush=True)
    (HERE / 'outputs').mkdir(exist_ok=True); tag = '_'.join(only) if only else 'all'
    pd.concat(q).to_csv(HERE / 'outputs' / f'weather_quality_{tag}.csv', index=False); pd.concat(inf).to_csv(HERE / 'outputs' / f'scenario_sources_{tag}.csv', index=False)
