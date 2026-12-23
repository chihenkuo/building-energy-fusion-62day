"""Small, I/O-free forward-validation contracts. No actual execution adapter."""
from dataclasses import dataclass
import copy
import hashlib
import json
import numpy as np
import pandas as pd

FORWARD_SHA = 'dad198c77e721e7a72b2df7edab5f0916f9068037a6ef09c60e86279bf157e90'
CAPACITY_SHA = '7971c72ec81bb656e1618b373d7f3d384651a4c58f4029a017a123e1c6490e9b'
WEATHER_SHA = '377a9df3e2e0c16219174be5f149ef53b75e802aa73f3f14805428f53eac6f03'
SEEDS = (20261009, 20261010, 20261011)
CAP, PATIENCE, ES_LIMIT = 9999, 60, 300000
ANCHOR = 'full_meter_lgb_standard_clock_context_cap9999'
BLEND = 'fixed_half_lgb_xgb_family_winners'
ORIGINS = ('2016-06-01', '2016-07-01', '2016-08-01')

class ContractError(ValueError): pass
class IncompleteStudy(ContractError): pass

def need(condition, message):
    if not condition: raise ContractError(message)

def digest(blob): return hashlib.sha256(blob).hexdigest()

def fixed_parameters(name, cfg):
    """Same mapping as frozen capacity runner parameters(); no runner import."""
    roster = [{'name': ANCHOR, 'backend': 'lgb', 'capacity': 127}] + cfg['candidates']
    found = [x for x in roster if x['name'] == name]
    need(len(found) == 1, 'Family is outside the frozen bounded capacity roster')
    c = found[0]; p = copy.deepcopy(cfg[c['backend'] + '_parameters'])
    p['num_leaves' if c['backend'] == 'lgb' else 'max_depth'] = c['capacity']
    return c['backend'], p

@dataclass(frozen=True)
class Binding:
    release_sha256: str
    audit_sha256: str
    lgb: str
    xgb: str
    primary: str
    reference: str
    unique_families: tuple
    recipes: dict

def bind_candidates(release_blob, expected_release_sha256, audit_blob, capacity_blob):
    """Read only supplied JSON bytes; root must externally pin the release hash.

    Existing capacity audit chooses winners/recommends primary. This consumes
    those identities; it does not introduce another selection procedure.
    """
    if release_blob is None or not expected_release_sha256:
        raise PermissionError('Root completed-capacity audit binding is required')
    need(digest(release_blob) == expected_release_sha256, 'Root release hash mismatch')
    need(digest(capacity_blob) == CAPACITY_SHA, 'Capacity protocol hash mismatch')
    r, a, cfg = (json.loads(x) for x in (release_blob, audit_blob, capacity_blob))
    need(r['status'] == 'admitted_for_forward_development_binding', 'Wrong root binding status')
    need(r['capacity_output_audit_sha256'] == digest(audit_blob), 'Completed audit hash mismatch')
    need(a['status'] == 'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT', 'Capacity output audit must pass')
    need(all(a['checks'].get(k) is True for k in (
        'raw_targets_and_metadata_allrows_exact',
        'common_clean_IDs_and_meter_partition', 'all20_models_curve_best_rounds_save_best_checked',
        'all_part_predictions_clipped_and_pooled_exact', 'independent_metrics_rankings_and_only_fixed_blend',
        'all_bound_references_and_promotion_guards_recomputed', 'all_input_hashes_rechecked_before_output')),
        'Completed capacity audit checks missing')
    need((a['rows'], a['early_rows'], a['non_ES_rows']) == (3460272, 300000, 3160272), 'Wrong audit evaluation scope')
    need(r['forward_protocol_sha256'] == FORWARD_SHA and r['capacity_protocol_sha256'] == CAPACITY_SHA,
         'Forward/capacity recipe is not pinned')
    need(r['weather_context_sha256'] == WEATHER_SHA, 'Date-aware weather helper is not pinned')
    need(r['frozen_before_any_rolling_scores'] is True, 'Primary must be frozen before rolling')
    need(r['family_winners'] == a['family_winners'], 'Candidate identity changed after completed audit')
    lgb, xgb = (a['family_winners'][k] for k in ('lgb', 'xgb'))
    primary = a['prospective_primary_recommendation']['model']
    need(r['primary_model'] == primary and primary in (lgb, xgb, BLEND), 'Primary identity changed/outside fixed pool')
    unique = tuple(dict.fromkeys((lgb, xgb, ANCHOR)))
    need(set(r['recipes']) == set(unique), 'Only selected LGB/XGB and fixed LGB127 reference are allowed')
    for name in unique:
        backend, params = fixed_parameters(name, cfg); rec = r['recipes'][name]
        need(rec['backend'] == backend and rec['parameters'] == params, 'Frozen parameters changed')
        need(rec['feature_count'] == 67, 'Only the existing full-clock67 representation is admitted')
        need(len(rec['feature_recipe_sha256']) == 64 and all(c in '0123456789abcdef' for c in rec['feature_recipe_sha256']), 'Feature recipe hash required')
    need(r['recipes'][lgb]['backend'] == 'lgb' and r['recipes'][xgb]['backend'] == 'xgb', 'Backend role swapped')
    need(len({r['recipes'][n]['feature_recipe_sha256'] for n in unique}) == 1, 'Feature recipe must match between all families/reference')
    return Binding(expected_release_sha256, digest(audit_blob), lgb, xgb, primary, ANCHOR, unique, copy.deepcopy(r['recipes']))

def reference_identity(binding):
    return binding.primary == binding.reference or (
        binding.primary in binding.recipes and binding.recipes[binding.primary] == binding.recipes[binding.reference])

def es_sample_ids(ids):
    ids = np.asarray(ids)
    need(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer), 'ES IDs must be a one-dimensional integer array')
    ids = np.sort(ids.astype('int64'))
    need(len(np.unique(ids)) == len(ids), 'Duplicate ES IDs')
    if len(ids) > ES_LIMIT:
        ids = np.sort(np.random.Generator(np.random.PCG64(SEEDS[0])).choice(ids, ES_LIMIT, replace=False))
    return ids

def origin_window(origin):
    need(origin in ORIGINS, 'Only the three declared rolling origins; no final-test/2017 access')
    start = pd.Timestamp(origin)
    return start, start - pd.Timedelta(days=28), start + pd.Timedelta(days=62)

def split_metadata(metadata, origin):
    """Metadata projection only. No target/prediction columns are accepted."""
    allowed = {'original_row_id', 'building_id', 'meter', 'site_id', 'timestamp'}
    need(set(metadata.columns) == allowed, 'Pass only the exact metadata projection')
    m = metadata.copy(); start, es_start, score_end = origin_window(origin)
    need(not m.isna().any().any(), 'Missing metadata keys')
    need(pd.api.types.is_datetime64_any_dtype(m.timestamp) and m.timestamp.dt.tz is None, 'Use naive datetime study coordinate')
    need(m.timestamp.eq(m.timestamp.dt.floor('h')).all(), 'Only hourly observations')
    need(m.original_row_id.is_unique, 'Duplicate original row ID')
    for k in ['original_row_id', 'building_id', 'meter', 'site_id']:
        need(pd.api.types.is_integer_dtype(m[k]) and m[k].ge(0).all(), 'Invalid integer metadata key')
    need(m.meter.isin(range(4)).all(), 'Invalid meter')
    clean = ~(m.building_id.eq(1099) | (m.meter.eq(0) & m.building_id.le(104) & m.timestamp.lt('2016-05-20')))
    pre = m.timestamp.ge('2016-01-01') & m.timestamp.lt(start)
    masks = {'inner_fit': pre & m.timestamp.lt(es_start) & clean,
             'full_refit': pre & clean,
             'inner_es_raw': m.timestamp.ge(es_start) & m.timestamp.lt(start),
             'score_raw': m.timestamp.ge(start) & m.timestamp.lt(score_end)}
    result = {k: m.loc[v].sort_values('original_row_id').reset_index(drop=True) for k, v in masks.items()}
    chosen = es_sample_ids(result['inner_es_raw'].original_row_id.to_numpy())
    result['inner_es'] = result['inner_es_raw'].loc[result['inner_es_raw'].original_row_id.isin(chosen)].reset_index(drop=True)
    need(set(result['inner_fit'].original_row_id).isdisjoint(result['inner_es'].original_row_id), 'Inner fit/ES overlap')
    need(set(result['full_refit'].original_row_id).isdisjoint(result['score_raw'].original_row_id), 'Full refit/score overlap')
    result['_origin'] = origin
    return result

@dataclass(frozen=True)
class RoundChoice:
    family: str
    meter: int
    origin: str
    rounds: int
    evaluated_rounds: int
    source: str
    prior_origins: tuple = ()

def freeze_rounds(family, meter, origin, *, train_rows, es_rows, curve=None, prior=()):
    origin_window(origin)
    need(meter in range(4), 'Unknown meter')
    if train_rows <= 0: raise IncompleteStudy('No inner-fitting rows for a planned meter')
    if es_rows == 0:
        need(curve is None, 'Empty ES cannot supply a curve')
        need(all(x.origin in ORIGINS for x in prior), 'Undeclared previous origin')
        eligible = [x for x in prior if x.family == family and x.meter == meter and x.origin < origin]
        need(len({x.origin for x in eligible}) == len(eligible), 'Duplicate earlier-origin round receipt')
        values = sorted(x.rounds for x in eligible)
        need(all(1 <= x <= CAP for x in values), 'Invalid prior frozen rounds')
        n = len(values)
        rounds = 800 if not n else (values[(n-1)//2] + values[n//2] + 1) // 2
        return RoundChoice(family, meter, origin, rounds, 0, 'earlier_origin_median_half_up' if n else 'default800', tuple(sorted(x.origin for x in eligible)))
    need(es_rows > 0 and curve is not None, 'Nonempty ES requires a completed selection curve')
    h = np.asarray(curve, dtype='float64')
    need(h.ndim == 1 and 0 < len(h) <= CAP and np.isfinite(h).all() and (h >= 0).all(), 'Invalid ES curve')
    best = int(np.argmin(h)) + 1
    need(len(h) == CAP or len(h) == best + PATIENCE, 'Incomplete or non-ES60 selector curve')
    return RoundChoice(family, meter, origin, best, len(h), 'earliest_minimum_ES60_cap9999')

def estimator_spec(binding, family, origin, meter, *, phase, seed, splits, rounds=None, eval_set=None):
    need(family in binding.unique_families, 'Unbound family')
    start, es_start, _ = origin_window(origin); need(meter in range(4), 'Unknown meter')
    need(splits.get('_origin') == origin, 'Split origin does not match fit origin')
    need(seed in SEEDS and phase in ('round_selector', 'full_refit'), 'Undeclared seed/fit phase')
    rec = binding.recipes[family]; params = copy.deepcopy(rec['parameters']); backend = rec['backend']
    train = splits['inner_fit' if phase == 'round_selector' else 'full_refit']
    cutoff = es_start if phase == 'round_selector' else start
    need(train.timestamp.ge('2016-01-01').all() and train.timestamp.lt(cutoff).all(), 'Fit rows cross the phase time boundary')
    need(not (train.building_id.eq(1099) | (train.meter.eq(0) & train.building_id.le(104) & train.timestamp.lt('2016-05-20'))).any(), 'Legacy training exclusion violated')
    es_frame = splits['inner_es']
    need(es_frame.timestamp.ge(es_start).all() and es_frame.timestamp.lt(start).all(), 'ES must be strictly pre-origin')
    count = int(train.meter.eq(meter).sum())
    if count == 0: raise IncompleteStudy('No fitting rows for a planned meter')
    if phase == 'round_selector':
        need(seed == SEEDS[0] and rounds is None and eval_set is None, 'Only fixed selector seed and designated inner ES')
        n = CAP; es = int(splits['inner_es'].meter.eq(meter).sum())
        if es == 0: raise IncompleteStudy('No ES rows: freeze the declared fallback without fitting a selector')
    else:
        need(eval_set is None, 'Full-history fixed-round refit must not receive an eval_set')
        need(isinstance(rounds, RoundChoice) and (rounds.family, rounds.meter, rounds.origin) == (family, meter, origin), 'Round receipt identity mismatch')
        n = rounds.rounds; need(isinstance(n, int) and 1 <= n <= CAP, 'Invalid frozen refit rounds')
        es = 0
    params['random_state' if backend == 'lgb' else 'seed'] = seed
    if backend == 'lgb': params['n_estimators'] = n
    return {'backend': backend, 'api': 'LGBMRegressor.fit' if backend == 'lgb' else 'xgboost.train',
            'family': family, 'meter': meter, 'origin': origin, 'phase': phase, 'parameters': params,
            'num_boost_round': n, 'train_rows': count, 'inner_es_rows': es,
            'early_stopping_rounds': PATIENCE if phase == 'round_selector' else None,
            'eval_set_role': 'prior_28day_inner_es_only' if phase == 'round_selector' else None,
            'feature_state_fit_role': 'inner_fit_only' if phase == 'round_selector' else 'all_eligible_preorigin',
            'actual_execution_supported': False}

def mean_seeds(predictions, *, stage='three_seed'):
    need(stage in ('first_seed', 'three_seed'), 'Undeclared seed stage')
    seeds = SEEDS[:1] if stage == 'first_seed' else SEEDS
    need(set(predictions) == set(seeds), 'Require the complete declared seed stage; no partial-seed ranking')
    arrays = [np.asarray(predictions[s], dtype='float64') for s in seeds]
    need(all(x.ndim == 1 and x.shape == arrays[0].shape and np.isfinite(x).all() for x in arrays), 'Seed predictions are invalid/misaligned')
    return np.mean([np.maximum(x, 0) for x in arrays], axis=0)

def fixed_blend(lgb_mean, xgb_mean):
    a, b = np.asarray(lgb_mean, dtype='float64'), np.asarray(xgb_mean, dtype='float64')
    need(a.ndim == 1 and a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all() and (a >= 0).all() and (b >= 0).all(), 'Blend requires aligned clipped-log family means')
    return .5 * a + .5 * b

def grouped_aggregate(groups, multiplicities=None, *, cluster='building_id'):
    """Consume scorer-produced per-origin/building/meter/system SSE/counts.

    No target transformation or general evaluator is duplicated here. One
    multiplicity map applies across every origin and model in a bootstrap draw.
    """
    required = {'origin', 'building_id', 'site_id', 'meter', 'system', 'n', 'sse'}
    need(set(groups.columns) == required and not groups.isna().any().any(), 'Invalid grouped scorer projection')
    need(set(groups.origin) == set(ORIGINS), 'All three complete origins are required')
    need(all(set(frame.meter) == set(range(4)) for _, frame in groups.groupby('origin')), 'Each origin must retain all four planned meters')
    need(np.isfinite(groups.sse).all() and groups.sse.ge(0).all() and groups.n.gt(0).all() and pd.api.types.is_integer_dtype(groups.n), 'Invalid grouped SSE/counts')
    keys = ['origin', 'building_id', 'meter']
    need(not groups.duplicated(keys + ['system']).any(), 'Duplicate scorer group')
    need(cluster in ('building_id', 'site_id'), 'Only whole-building/site resampling')
    common = None
    for _, frame in groups.groupby('system'):
        check = frame.sort_values(keys)[keys + ['site_id', 'n']].reset_index(drop=True)
        if common is None: common = check
        else: need(check.equals(common), 'Systems must cover the same groups/counts; no partial family scoring')
    g = groups.copy()
    if multiplicities is None: g['weight'] = 1
    else:
        need(set(multiplicities) == set(g[cluster].unique()), 'One shared complete cluster draw is required')
        need(all(isinstance(v, (int, np.integer)) and v >= 0 for v in multiplicities.values()), 'Invalid cluster multiplicity')
        need(sum(multiplicities.values()) == len(multiplicities), 'Bootstrap draw must retain the declared number of clusters')
        g['weight'] = g[cluster].map(multiplicities)
    output = {}
    for system, frame in g.groupby('system'):
        origins = {}
        for origin, f in frame.groupby('origin'):
            den = float((f.n * f.weight).sum())
            need(den > 0 and f.weight.sum() > 0, 'Resample has no observations at one origin; retain as incomplete')
            origins[origin] = {'rmsle': float(np.sqrt((f.sse * f.weight).sum() / den)),
                               'macro': float((np.sqrt(f.sse / f.n) * f.weight).sum() / f.weight.sum())}
        output[system] = {'origins': origins, 'equal_origin_rmsle': float(np.mean([x['rmsle'] for x in origins.values()])),
                          'equal_origin_macro': float(np.mean([x['macro'] for x in origins.values()]))}
    return output

def cluster_draws(cluster_ids):
    ids = np.unique(np.asarray(cluster_ids))
    need(len(ids) > 0, 'Empty cluster roster')
    rng = np.random.Generator(np.random.PCG64(SEEDS[0]))
    for _ in range(2000):
        counts = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        yield dict(zip(ids.tolist(), counts.tolist()))

def execute_real_data(*args, **kwargs):
    raise PermissionError('Draft core only: no actual loader/preparation/fit/scorer or final-test unlock is implemented')
