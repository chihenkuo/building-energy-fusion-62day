"""Time-of-week-and-temperature (TOWT) baseline model after LBNL RMV2.0 (`towt_baseline.R`), hourly, vectorised.

Rules are fixed in CHANGES.md. Input is a prepared panel folder (same layout for every data set):
  manifest.json (origin, history_start, history_hours, sites), catalog.parquet (series_index, site_id),
  past_log.npy / past_mask.npy (log1p history), calendar_weather.npy (per site: column 6 air temperature, column 8 its
  missing flag; history followed by the 1,488 forecast hours).
Output: array (streams, 1488) of native-unit forecasts; NaN for streams without enough history.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

KNOTS = (np.array([40., 55., 65., 80., 90.]) - 32) * 5 / 9
TAU = 14.0; BASELINE = 8760; MIN_ROWS = 672; H = 1488


def basis(t, knots):
    cols = [np.minimum(t, knots[0])]
    for i in range(len(knots) - 1):
        cols.append(np.clip(t - knots[i], 0, knots[i + 1] - knots[i]))
    cols.append(np.maximum(t - knots[-1], 0))
    return np.column_stack(cols)


def occupied_levels(tow, load, temp):
    f = temp * 9 / 5 + 32
    X = np.column_stack([np.ones(len(f)), np.minimum(f - 50, 0), np.maximum(f - 65, 0)])
    beta, *_ = np.linalg.lstsq(X, load, rcond=None); res = load - X @ beta
    n = np.bincount(tow, minlength=168); pos = np.bincount(tow, weights=(res > 0).astype(float), minlength=168)
    occ = (pos > 0.65 * n) & (n > 0)
    return occ if occ.sum() > 2 else np.zeros(168, dtype=bool)


def weighted_fit_predict(tow, X, y, w, tow_f, X_f):
    """Weighted least squares of y on time-of-week levels plus X (no intercept), via within-level centring."""
    sw = np.bincount(tow, weights=w, minlength=168); present = sw > 0; safe = np.where(present, sw, 1.0)
    ybar = np.bincount(tow, weights=w * y, minlength=168) / safe
    xbar = np.column_stack([np.bincount(tow, weights=w * X[:, j], minlength=168) / safe for j in range(X.shape[1])])
    Xc = X - xbar[tow]; yc = y - ybar[tow]
    A = (Xc * w[:, None]).T @ Xc; b = (Xc * w[:, None]).T @ yc
    beta = np.linalg.lstsq(A, b, rcond=1e-10)[0]
    alpha = ybar - xbar @ beta
    pred = alpha[tow_f] + X_f @ beta
    pred[~present[tow_f]] = np.nan
    return pred


def towt_stream(load, temp, tow, hours, temp_f, tow_f, hours_f):
    """load/temp/tow/hours: complete training cases (hours = hours relative to the origin, negative)."""
    knots = KNOTS.copy()
    while len(knots) > 1 and (temp > knots[-1]).sum() < 20:
        knots = knots[:-1]
    while len(knots) > 1 and (temp < knots[0]).sum() < 20:
        knots = knots[1:]
    X = basis(temp, knots); Xf = basis(temp_f, knots); occ = occupied_levels(tow, load, temp)
    days = hours / 24.0; days_f = hours_f / 24.0; span = days.max() - days.min()
    centres = np.linspace(days.min(), days.max(), max(1, int(np.ceil(span / TAU))) + 1)
    num = np.zeros(len(tow_f)); den = np.zeros(len(tow_f)); bad = np.zeros(len(tow_f), dtype=bool)
    for c in centres:
        w = TAU ** 2 / (TAU ** 2 + (days - c) ** 2); pred = np.full(len(tow_f), np.nan)
        for flag in (True, False):
            tr = occ[tow] == flag; te = occ[tow_f] == flag
            if te.any():
                pred[te] = weighted_fit_predict(tow[tr], X[tr], load[tr], w[tr], tow_f[te], Xf[te]) if tr.any() else np.nan
        pred = np.where(np.isfinite(pred), np.maximum(pred, 0), np.nan)
        wf = TAU ** 2 / (TAU ** 2 + (days_f - c) ** 2)
        bad |= ~np.isfinite(pred); num += np.where(np.isfinite(pred), pred, 0) * wf; den += wf
    out = num / den; out[bad] = np.nan              # one missing centre makes the hour missing, as in the source
    return out


def forecast_panel(panel):
    panel = Path(panel); m = json.loads((panel / 'manifest.json').read_text(encoding='utf-8-sig'))
    cat = pd.read_parquet(panel / 'catalog.parquet').sort_values('series_index')
    y = np.load(panel / 'past_log.npy', mmap_mode='r'); mask = np.load(panel / 'past_mask.npy', mmap_mode='r')
    exog = np.load(panel / 'calendar_weather.npy', mmap_mode='r'); site = {s: i for i, s in enumerate(m['sites'])}
    hh = int(m['history_hours']); origin = pd.Timestamp(m['origin']); n0 = max(0, hh - BASELINE)
    t_hist = pd.date_range(origin - pd.Timedelta(hours=hh - n0), periods=hh - n0, freq='h'); t_fut = pd.date_range(origin, periods=H, freq='h')
    tow_h = (t_hist.dayofweek * 24 + t_hist.hour).to_numpy(); tow_f = (t_fut.dayofweek * 24 + t_fut.hour).to_numpy()
    hours_h = np.arange(-(hh - n0), 0, dtype='float64'); hours_f = np.arange(H, dtype='float64')
    out = np.full((len(cat), H), np.nan); info = dict(streams=len(cat), fitted=0, too_short=0, hours_filled=0)
    for r in cat.itertuples():
        i = int(r.series_index); e = exog[site[r.site_id]]
        load = np.expm1(np.asarray(y[i, n0:hh], dtype='float64')); ok = np.asarray(mask[i, n0:hh]).copy()
        temp = np.asarray(e[n0:hh, 6], dtype='float64'); ok &= np.asarray(e[n0:hh, 8]) == 0
        if ok.sum() < MIN_ROWS:
            info['too_short'] += 1; continue
        tf = np.asarray(e[hh:hh + H, 6], dtype='float64'); miss = np.asarray(e[hh:hh + H, 8]) != 0
        hod_temp = np.array([temp[ok & (t_hist.hour.to_numpy() == h)].mean() if (ok & (t_hist.hour.to_numpy() == h)).any() else temp[ok].mean() for h in range(24)])
        if miss.all():
            tf = hod_temp[t_fut.hour.to_numpy()]
        elif miss.any():
            tf = np.interp(hours_f, hours_f[~miss], tf[~miss])
        p = towt_stream(load[ok], temp[ok], tow_h[ok], hours_h[ok], tf, tow_f, hours_f)
        gap = ~np.isfinite(p)
        if gap.any():
            hod = np.array([load[ok & (t_hist.hour.to_numpy() == h)].mean() if (ok & (t_hist.hour.to_numpy() == h)).any() else load[ok].mean() for h in range(24)])
            p[gap] = hod[t_fut.hour.to_numpy()[gap]]; info['hours_filled'] += int(gap.sum())
        out[i] = p; info['fitted'] += 1
    return out, info


if __name__ == '__main__':
    import argparse, time
    a = argparse.ArgumentParser(); a.add_argument('panel'); a.add_argument('out'); a = a.parse_args()
    t0 = time.perf_counter(); p, info = forecast_panel(a.panel); np.save(a.out, p)
    print(info, 'seconds', round(time.perf_counter() - t0, 1), flush=True)
