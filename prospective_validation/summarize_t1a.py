"""T1-A summary from the per-stream aggregates written by score_t1a.py (no target is decoded here).

Contrast family, endpoints, clusters and strata are those fixed in PROTOCOL.md. `--selftest` reproduces the paired
intervals of the submitted analysis (BDG2 2017) with the bootstrap implemented below, as a check of the code.
"""
import sys, json, argparse, itertools
from pathlib import Path
import numpy as np
import pandas as pd

E = Path(__file__).resolve().parent
S = E / 'scores'
KEYS = ['building_id', 'meter', 'site_id']
CONTRASTS = [('E4', 'L'), ('E3', 'L'), ('L+S', 'L'), ('L4', 'L'), ('HA14', 'L'), ('HA14', 'E4'), ('HA14', 'L4'), ('H4', 'L4'), ('E4', 'L+S')]
METHODS = ['L', 'S', 'C', 'T', 'H', 'L+S', 'E3', 'E4', 'L4', 'H4', 'HA14', 'W', 'E4n', 'E5n', 'E3w', 'E4g', 'E5g']
NATIVE_CONTRASTS = [('E5n', 'E4'), ('E4n', 'E4'), ('W', 'L'), ('E3w', 'L+S'), ('E4g', 'E4'), ('E5g', 'E4')]      # T1-C family (RMSLE of log1p native forecasts)
CLUSTER = {'C22': 'building_id', 'OSL': 'building_id', 'BNC': 'site_id'}
DOCUMENTED = {2, 3, 4, 13}             # Fox, Rat, Bear, Hog: BDG-2 electricity listed in public pretraining corpora
B, SEED = 10000, 20261010


def matrices(g, cluster, cand, ctrl, origins, ids):
    """origins x clusters x [n, sse_control, sse_candidate]; clusters without observations stay zero."""
    out = np.zeros((len(origins), len(ids), 3))
    for i, o in enumerate(origins):
        a = g[(g.origin == o) & (g.method == ctrl)].groupby(cluster)[['n', 'sse']].sum().reindex(ids, fill_value=0)
        b = g[(g.origin == o) & (g.method == cand)].groupby(cluster)[['n', 'sse']].sum().reindex(ids, fill_value=0)
        assert np.array_equal(a.n.to_numpy(), b.n.to_numpy()), 'Candidate/control populations differ'
        out[i] = np.column_stack([a.n, a.sse, b.sse])
    return out


def metrics(sums):
    if (sums[:, 0] <= 0).any():
        return None
    ref = float(np.sqrt(sums[:, 1] / sums[:, 0]).mean()); cand = float(np.sqrt(sums[:, 2] / sums[:, 0]).mean())
    return ref, cand, ref - cand, 100 * (1 - cand / ref)


def paired(g, cluster, cand, ctrl, origins, family, ids=None):
    """Paired cluster percentile bootstrap with Bonferroni tails (same algorithm as paired_cluster_intervals_v1)."""
    ids = sorted(g[cluster].unique().tolist()) if ids is None else ids
    m = matrices(g, cluster, cand, ctrl, origins, ids); point = metrics(m.sum(axis=1))
    out = dict(contrast=f'{cand} vs {ctrl}', clusters=len(ids), control_rmsle=point[0], candidate_rmsle=point[1], gain_pct=point[3], lo=np.nan, hi=np.nan, signflip_p=np.nan)
    if len(ids) < 2:
        return out
    rng = np.random.default_rng(SEED); draws = []; empty = 0
    for _ in range(B):
        r = metrics(m[:, rng.integers(0, len(ids), len(ids))].sum(axis=1))
        if r is None:
            empty += 1
        else:
            draws.append(r[3])
    tail = 0.05 / (2 * family)
    if empty == 0:
        out['lo'], out['hi'] = np.quantile(draws, [tail, 1 - tail], method='linear').tolist()
    # sign-flip test over clusters: exchange candidate and control inside a cluster (all origins together)
    k = len(ids); obs = point[2]
    if k <= 16:
        flips = np.array(list(itertools.product([False, True], repeat=k)))
    else:
        flips = np.random.default_rng(SEED).integers(0, 2, size=(100000, k)).astype(bool)
    stats = np.empty(len(flips))
    for j, f in enumerate(flips):
        x = m.copy(); x[:, f, 1], x[:, f, 2] = m[:, f, 2], m[:, f, 1]; stats[j] = metrics(x.sum(axis=1))[2]
    out['signflip_p'] = float((np.abs(stats) >= abs(obs) - 1e-15).mean()) if k <= 16 else float(((np.abs(stats) >= abs(obs) - 1e-15).sum() + 1) / (len(flips) + 1))
    return out


def rmsle_table(g, origins):
    s = g[g.origin.isin(origins)].groupby(['method', 'origin'])[['n', 'sse']].sum()
    return np.sqrt(s.sse / s.n).groupby('method').mean()


def selftest():
    R = E.parent; g = pd.read_csv(R / 'outputs/grouped_errors_r1.csv')
    g = g[(g.scenario == 'observed') & (g.dataset == 'bdg2017')].rename(columns={'model': 'method'})
    g['method'] = g.method.map({'equal4': 'E4', 'direct_lgb127': 'L', 'half_hurdle_equal4': 'H4'}).fillna(g.method)
    origins = ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']
    r = paired(g, 'site_id', 'E4', 'L', origins, family=5); ref = pd.read_csv(R / 'outputs/A_B_paired_intervals.csv')
    q = ref[(ref.weather == 'observed') & (ref.dataset == 'bdg2017') & (ref.endpoint == 'four-origin') & (ref.contrast == 'E4 vs L')].iloc[0]
    print('mine', round(r['gain_pct'], 6), round(r['lo'], 6), round(r['hi'], 6), '| reference', round(q.gain_pct, 6), round(q.lo, 6), round(q.hi, 6), '| sign-flip p', r['signflip_p'])
    assert abs(r['gain_pct'] - q.gain_pct) < 1e-9 and abs(r['lo'] - q.lo) < 1e-9 and abs(r['hi'] - q.hi) < 1e-9
    print('SELFTEST PASS')


def main():
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 500)
    band = pd.read_csv(S / 'stream_band_sse.csv'); nat = pd.read_csv(S / 'stream_native.csv')
    g = band.groupby(['code', 'origin', 'weather', 'method'] + KEYS, as_index=False)[['n', 'sse']].sum()
    lines = []; rows = []; strata_rows = []; rm_rows = []
    def show(title, frame):
        lines.append(f'=== {title} ===\n{frame.to_string()}\n')
    for code in ['C22', 'OSL', 'BNC']:
        gc = g[g.code == code]; origins = sorted(gc.origin.unique()); cluster = CLUSTER[code]
        for weather in ['observed_weather', 'past_weather_proxy', 'exante_weather']:
            gw = gc[gc.weather == weather]; scopes = {'four-origin': origins, 'January': origins[:1]} if len(origins) > 1 else {'January': origins}
            for scope, oo in scopes.items():
                t = rmsle_table(gw, oo)
                rm_rows.append(dict(code=code, weather=weather, endpoint=scope, **{m: t.get(m, np.nan) for m in t.index}))
                for cand, ctrl in CONTRASTS:
                    r = paired(gw, cluster, cand, ctrl, oo, family=len(CONTRASTS)); rows.append(dict(code=code, weather=weather, endpoint=scope, cluster=cluster, **r))
                    if code == 'BNC':
                        r2 = paired(gw, 'building_id', cand, ctrl, oo, family=len(CONTRASTS)); rows.append(dict(code=code, weather=weather, endpoint=scope, cluster='building_id (sensitivity)', **r2))
                for cand, ctrl in NATIVE_CONTRASTS:
                    r = paired(gw, cluster, cand, ctrl, oo, family=len(NATIVE_CONTRASTS)); rows.append(dict(code=code, weather=weather, endpoint=scope, cluster=cluster + ' (T1-C family)', **r))
            # horizon bands, four-origin mean
            bw = band[(band.code == code) & (band.weather == weather)].groupby(['method', 'origin', 'band'])[['n', 'sse']].sum()
            hb = np.sqrt(bw.sse / bw.n).groupby(['method', 'band']).mean().unstack('band')[['d1_7', 'd8_28', 'd29_62']]
            show(f'{code} {weather}: horizon bands (equal-origin mean RMSLE)', hb.loc[[m for m in METHODS if m in hb.index]].round(4))
        if code == 'BNC':
            elig = pd.concat([pd.read_parquet(E / f'bnc/outputs_{o}/panel/observed_weather/catalog.parquet')[['building_id', 'meter', 'sequence_eligible']].assign(origin=o) for o in origins])
            gs = gc.merge(elig, on=['building_id', 'meter', 'origin'], validate='many_to_one')
            masks = {'electricity': gs.meter == 0, 'chilled water': gs.meter == 1, 'steam': gs.meter == 2, 'hot water': gs.meter == 3,
                     'new sites (Mouse, Shrew, Swan)': gs.site_id >= 16, 'sites in competition data': gs.site_id < 16,
                     'electricity, documented sites': (gs.meter == 0) & gs.site_id.isin(DOCUMENTED), 'electricity, other sites': (gs.meter == 0) & ~gs.site_id.isin(DOCUMENTED),
                     'eligible at origin': gs.sequence_eligible, 'fallback at origin': ~gs.sequence_eligible}
            for weather in ['observed_weather', 'past_weather_proxy', 'exante_weather']:
                for name, mk in masks.items():
                    q = gs[mk & (gs.weather == weather)]
                    if q.empty:
                        continue
                    oo = sorted(q.origin.unique()); t = rmsle_table(q, oo)
                    row = dict(weather=weather, stratum=name, streams=q[['building_id', 'meter']].drop_duplicates().shape[0], origins=len(oo), **{m: t.get(m, np.nan) for m in METHODS})
                    for cand, ctrl in [('E4', 'L'), ('E3', 'L'), ('L+S', 'L'), ('HA14', 'L')]:
                        try:
                            r = paired(q, 'site_id', cand, ctrl, oo, family=4)
                            row[f'{cand} vs {ctrl}'] = f"{r['gain_pct']:.1f} [{r['lo']:.1f}, {r['hi']:.1f}]"
                        except AssertionError:
                            row[f'{cand} vs {ctrl}'] = 'n/a'
                    strata_rows.append(row)
            seeds = gc[gc.method.str.startswith('L_seed')]
            if len(seeds):
                sr = seeds.groupby(['weather', 'method', 'origin'])[['n', 'sse']].sum(); sr = np.sqrt(sr.sse / sr.n).groupby(['weather', 'method']).mean().unstack('method')
                show('BNC: LightGBM by seed (equal-origin mean RMSLE)', sr.round(4))
    rm = pd.DataFrame(rm_rows); iv = pd.DataFrame(rows)
    rm.to_csv(S / 'T1A_rmsle.csv', index=False); iv.to_csv(S / 'T1A_contrasts.csv', index=False)
    show('RMSLE (equal-origin mean)', rm.set_index(['code', 'weather', 'endpoint'])[[m for m in METHODS if m in rm]].round(4))
    show('Paired contrasts (gain %, Bonferroni over 9; sign-flip p)', iv.set_index(['code', 'weather', 'endpoint', 'cluster', 'contrast'])[['clusters', 'control_rmsle', 'candidate_rmsle', 'gain_pct', 'lo', 'hi', 'signflip_p']].round(4))
    if strata_rows:
        st = pd.DataFrame(strata_rows); st.to_csv(S / 'T1A_bnc_strata.csv', index=False); show('BNC strata', st.set_index(['weather', 'stratum']).round(4))
    # energy end points (streams with at least 168 observed hours and positive mean)
    nat = nat[nat.method.isin(METHODS)].copy(); nat['ybar'] = nat.y / nat.n; ok = (nat.n >= 168) & (nat.ybar > 0)
    nat['cv'] = np.where(ok, 100 * np.sqrt(nat.res2 / nat.n) / nat.ybar, np.nan); nat['nmbe'] = np.where(ok, 100 * nat.res / (nat.n * nat.ybar), np.nan)
    nat['g14'] = (nat.cv <= 30) & (nat.nmbe.abs() <= 10); nat['within10'] = nat.nmbe.abs() <= 10
    en = nat[ok].groupby(['code', 'weather', 'method', 'origin']).agg(streams=('n', 'size'), g14=('g14', 'mean'), within10=('within10', 'mean'), nmbe_median=('nmbe', 'median'),
                                                                     cv_median=('cv', 'median')).reset_index()
    tot = nat.groupby(['code', 'weather', 'method', 'origin'])[['y', 'yhat']].sum().reset_index(); tot['bias_pct'] = 100 * (tot.yhat / tot.y - 1)
    en = en.merge(tot[['code', 'weather', 'method', 'origin', 'bias_pct']], on=['code', 'weather', 'method', 'origin'])
    for c in ['g14', 'within10']:
        en[c] *= 100
    en['abs_bias_pct'] = en.bias_pct.abs()          # signed portfolio biases of different origins can cancel
    em = en.groupby(['code', 'weather', 'method'])[['streams', 'g14', 'within10', 'nmbe_median', 'cv_median', 'bias_pct', 'abs_bias_pct']].mean()
    em.to_csv(S / 'T1A_energy.csv'); show('Energy end points (mean over origins)', em.round(1))
    (S / 'T1A_summary.txt').write_text('\n'.join(lines), encoding='utf8'); print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--selftest', action='store_true'); a = p.parse_args()
    selftest() if a.selftest else main()
