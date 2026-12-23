"""Independent completed capacity-search arithmetic. No candidate implementation imports."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse, datetime, gc, hashlib, json, traceback
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2); pa.set_io_thread_count(2)

HERE = Path(__file__).resolve().parent
STAGE3, RESEARCH = HERE.parent, HERE.parent.parent
SEARCH, OLD, CAP = STAGE3 / 'capacity_search', STAGE3 / 'full_data_v1', STAGE3 / 'extended_cap_control'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
NATIVE, CLOCK = 'full_meter_lgb_native', 'full_meter_lgb_standard_clock_context'
ANCHOR = CLOCK + '_cap9999'
BLEND = 'fixed_half_lgb_xgb_family_winners'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, obj):
    with Path(path).open('x', encoding='utf-8') as f: json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def local_tag(value):
    if not value or Path(value).name != value or value in ('.', '..'): raise ValueError('New local tag required')
    return value


def check_sources():
    cfg = read(HERE / 'audit_config.json')
    assert sha(SEARCH / 'run_capacity_search.py') == cfg['expected_runner_sha256']
    assert sha(SEARCH / 'protocol.json') == cfg['expected_protocol_sha256']
    protocol = read(SEARCH / 'protocol.json')
    assert protocol['anchor'] == ANCHOR
    expected = [('full_clock_xgb8', 'xgb', 8), ('full_clock_lgb63', 'lgb', 63),
                ('full_clock_xgb6', 'xgb', 6), ('full_clock_lgb255', 'lgb', 255), ('full_clock_xgb10', 'xgb', 10)]
    assert [(c['name'], c['backend'], c['capacity']) for c in protocol['candidates']] == expected
    return cfg, protocol


def rmsle(y, p):
    y, p = np.asarray(y, dtype='float64'), np.asarray(p, dtype='float64')
    return float(np.sqrt(np.mean((y - np.maximum(p, 0)) ** 2))) if len(y) else None


def scores(meta, y, p, early):
    y, p, early = np.asarray(y, dtype='float64'), np.asarray(p, dtype='float64'), np.asarray(early, dtype=bool)
    assert len(meta) == len(y) == len(p) == len(early)
    assert np.isfinite(y).all() and np.isfinite(p).all() and (p >= 0).all()
    keys = meta.building_id.to_numpy(dtype='int64') * 4 + meta.meter.to_numpy()
    _, group = np.unique(keys, return_inverse=True)
    sq = (y - p) ** 2
    macro = float(np.sqrt(np.bincount(group, weights=sq) / np.bincount(group)).mean())
    full = {'n': len(y), 'rmsle': rmsle(y, p), 'mae_log': float(np.mean(np.abs(y - p))),
            'by_meter': {str(m): rmsle(y[meta.meter.eq(m)], p[meta.meter.eq(m)]) for m in sorted(meta.meter.unique())},
            'zero_rmsle': rmsle(y[y == 0], p[y == 0]), 'positive_rmsle': rmsle(y[y > 0], p[y > 0]),
            'macro_building_meter_rmsle': macro}
    return {'full': full, 'non_es': {'n': int((~early).sum()), 'rmsle': rmsle(y[~early], p[~early])},
            'es': {'n': int(early.sum()), 'rmsle': rmsle(y[early], p[early])}}


def compare_numbers(actual, saved, tol):
    """Require every independently calculated field; saved records may carry extra metadata."""
    for key, value in actual.items():
        assert key in saved, key
        if isinstance(value, dict): compare_numbers(value, saved[key], tol)
        elif value is None: assert saved[key] is None, key
        elif isinstance(value, (int, np.integer)): assert value == saved[key], key
        else: assert abs(value - saved[key]) <= tol, (key, value, saved[key])


def family_winner(records, backend, tol):
    choices = [r for r in records if r['backend'] == backend]
    minimum = min(r['scores']['non_es']['rmsle'] for r in choices)
    return min([r for r in choices if r['scores']['non_es']['rmsle'] <= minimum + tol],
               key=lambda r: (r['capacity'], r['model']))


def primary_choice(lgb, xgb, blend, tol):
    choices = [lgb, xgb, blend]
    minimum = min(r['scores']['non_es']['rmsle'] for r in choices)
    eligible = [r for r in choices if r['scores']['non_es']['rmsle'] <= minimum + tol]
    priority = {lgb['model']: 0, xgb['model']: 1, blend['model']: 2}
    return min(eligible, key=lambda r: priority[r['model']])


def numeric_guard(candidate, reference):
    c, r = candidate['scores']['full'], reference['scores']['full']
    gain = 1 - c['rmsle'] / r['rmsle']
    macro = c['macro_building_meter_rmsle'] / r['macro_building_meter_rmsle'] - 1
    meters = {str(m): c['by_meter'][str(m)] / r['by_meter'][str(m)] - 1 for m in range(4)}
    return {'full_relative_gain': gain, 'macro_relative_harm': macro,
            'maximum_meter_relative_harm': max(meters.values()), 'meter_relative_harm': meters,
            'numeric_screen_pass': gain >= .01 and macro <= 0 and max(meters.values()) <= .02}


def bootstrap(groups, base_sq, candidate_sq, *, repeats, seed):
    _, code = np.unique(groups, return_inverse=True)
    base = np.bincount(code, weights=base_sq); candidate = np.bincount(code, weights=candidate_sq)
    rng = np.random.default_rng(seed); ratios = []
    for _ in range(repeats):
        take = rng.integers(0, len(base), len(base))
        denominator = base[take].sum()
        assert denominator > 0
        ratios.append(100 * (1 - np.sqrt(candidate[take].sum() / denominator)))
    return {'clusters': len(base), 'replicates': repeats,
            'relative_improvement_pct_95_interval': np.quantile(ratios, [.025, .975]).tolist()}


def align(frame, raw):
    assert len(frame) == len(raw)
    for name in META: np.testing.assert_array_equal(frame[name].to_numpy(), raw[name].to_numpy())


def gate(path):
    if not path: raise PermissionError('Root completed-output release required before actual data reads')
    cfg, protocol = check_sources(); release_path = Path(path).resolve(); release = read(release_path)
    assert release['status'] == 'admitted_for_completed_capacity_output_audit' and release['allow_prediction_read'] is True
    assert release['auditor_sha256'] == sha(Path(__file__)) and release['audit_config_sha256'] == sha(HERE / 'audit_config.json')
    run, prepared = SEARCH / local_tag(release['run_tag']), SEARCH / local_tag(release['prepared_tag'])
    assert sha(run / 'manifest.json') == release['completed_manifest_sha256']
    manifest = read(run / 'manifest.json')
    family_names = [ANCHOR] + [c['name'] for c in protocol['candidates']]
    assert manifest['status'] == 'completed' and manifest['source_hashes_unchanged']
    assert manifest['completed_families'] == family_names
    assert manifest['new_completed_boosters'] == [[c['name'], m] for c in protocol['candidates'] for m in range(4)]
    fit_path = Path(release['search_fit_release_path']).resolve()
    assert sha(fit_path) == release['search_fit_release_sha256']
    fit = read(fit_path)
    assert fit['status'] == 'admitted_for_capacity_search_fit' and fit['allow_model_fit'] is True
    assert sha(prepared / 'manifest.json') == fit['prepared_manifest_sha256'] == release['prepared_manifest_sha256']
    pm = read(prepared / 'manifest.json'); assert pm['status'] == 'completed_preparation'
    anchor = Path(fit['anchor_run']).resolve(); assert anchor.parent == CAP.resolve()
    assert sha(anchor / 'manifest.json') == fit['anchor_manifest_sha256']
    am, om = read(anchor / 'manifest.json'), read(OLD / 'manifest.json')
    assert am['status'] == om['status'] == 'completed'
    assert set(am['completed_refits']) == {ANCHOR, NATIVE + '_cap9999'}
    assert am['saved_prediction_reconstruction_passed'] and len(om['completed_models']) == 8
    refs = [(OLD, NATIVE, NATIVE), (OLD, CLOCK, CLOCK),
            (anchor, NATIVE + '_cap9999', NATIVE + '_cap9999'), (anchor, ANCHOR, ANCHOR)]
    faithful = fit.get('faithful_rank1_reference')
    if faithful:
        assert faithful['status'] == 'completed_and_audited' and faithful['audit_passed'] is True
        fm = Path(faithful['manifest_path']).resolve()
        assert fm.parent.parent == (STAGE3 / 'rank1_categorical_v2').resolve()
        for key in ('predictions', 'manifest', 'audit'): assert sha(faithful[key + '_path']) == faithful[key + '_sha256']
        assert read(fm)['status'] == 'completed'
        assert read(faithful['audit_path'])['status'] == 'PASS_COMPLETED_CATEGORY_OUTPUT_AUDIT'
        assert Path(faithful['predictions_path']).resolve() == fm.parent / 'dev_predictions.parquet'
        refs.append((fm.parent, faithful['reference_name'], faithful['prediction_column']))
    else: assert fit.get('faithful_reference_absence_reason')
    snapshots = {}
    def anchor_file(path, expected=None):
        path = Path(path).resolve(); value = sha(path) if expected is None else expected
        if str(path) in snapshots: assert snapshots[str(path)] == value
        snapshots[str(path)] = value
    for p in (release_path, fit_path, Path(__file__), HERE / 'audit_config.json', run / 'manifest.json', prepared / 'manifest.json'):
        anchor_file(p)
    for bundle in (manifest, pm, am, om):
        for p, value in bundle['source_sha256'].items(): anchor_file(p, value)
    for base, bundle in ((run, manifest), (prepared, pm)):
        for name, value in bundle['artifacts_sha256'].items(): anchor_file(base / name, value)
    assert read(run / 'freeze_before_fit.json') == manifest['source_sha256']
    for folder, _, _ in refs:
        rm = read(folder / 'manifest.json')
        anchor_file(folder / 'manifest.json')
        for p, value in rm['source_sha256'].items(): anchor_file(p, value)
        anchor_file(folder / 'dev_predictions.parquet', rm['predictions_sha256'])
        for name in ('results.json', 'train_row_ids.npy', 'early_stop_row_ids.npy'): anchor_file(folder / name)
    for c in protocol['candidates']:
        folder = run / c['name']; cm = read(folder / 'manifest.json')
        assert cm['status'] == 'completed' and cm['completed_meters'] == [0, 1, 2, 3] and cm['candidate'] == c
        anchor_file(folder / 'manifest.json')
        anchor_file(folder / 'dev_predictions.parquet', cm['predictions_sha256'])
        for meter in range(4):
            model = folder / f'meter{meter}.{ "txt" if c["backend"] == "lgb" else "json"}'
            anchor_file(model, cm['model_sha256'][str(meter)])
    anchor_file(run / 'dev_predictions.parquet', manifest['predictions_sha256'])
    anchor_file(RESEARCH / 'data_cache/dev_month07_08.parquet')
    anchor_file(RESEARCH / 'data_cache/train_month01_06.parquet')
    anchor_file(STAGE3 / 'preparation/full_clean_train_row_ids.npy')
    anchor_file(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy')
    anchor_file(fit['anchor_audit_path'], fit['anchor_audit_sha256'])
    assert read(fit['anchor_audit_path'])['status'] == 'PASS_COMPLETED_OUTPUT_ARITHMETIC_AUDIT'
    if faithful:
        anchor_file(faithful['audit_path'], faithful['audit_sha256'])
    for p, value in snapshots.items(): assert sha(p) == value, p
    return cfg, protocol, release, run, prepared, refs, snapshots


def curve_summary(history, info):
    assert np.isfinite(history).all() and len(history) > 0
    best = int(np.argmin(history)) + 1
    assert best == info['best_iteration_one_based'] and len(history) == info['evaluated_rounds']
    assert bool(info['hit_cap']) == (len(history) == 9999)
    assert len(history) <= 9999 and (info['hit_cap'] or len(history) == best + 60)
    return best


def inspect_model(path, backend, info, curve, contract):
    history = curve['valid_0' if backend == 'lgb' else 'early']['rmsle_clipped']
    best = curve_summary(history, info)
    if backend == 'lgb':
        trees = 0; names = None
        with path.open(encoding='utf-8') as f:
            for line in f:
                if line.startswith('Tree='): trees += 1
                if line.startswith('feature_names='): names = line.rstrip().split('=', 1)[1].split(' ')
        assert trees == best and names == contract['columns']
    else:
        # Structural load only: no energy fit or prediction replay.
        import xgboost as xgb
        assert xgb.__version__ == '2.0.3'
        model = xgb.Booster(params={'nthread': 2}); model.load_model(bytearray(path.read_bytes()))
        assert model.num_boosted_rounds() == best and int(model.attr('best_iteration')) + 1 == best
        assert model.feature_names == contract['columns']
        assert model.feature_types == ['c' if c in contract['categoricals'] else 'q' for c in contract['columns']]
        trees = model.num_boosted_rounds(); del model; gc.collect()
    return {'best_round': best, 'evaluated_rounds': len(history), 'saved_rounds': trees,
            'save_best_no_patience_tail': True, 'cap_binding': bool(info['hit_cap'])}


def perform(dest, gate_result):
    cfg, protocol, release, run, prepared, refs, snapshots = gate_result
    raw = pd.read_parquet(RESEARCH / 'data_cache/dev_month07_08.parquet', columns=META + ['meter_reading'])
    ids = raw.original_row_id.to_numpy(); y = np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    assert np.isfinite(y).all() and (y >= 0).all()
    assert len(raw) == cfg['rows'] and raw.original_row_id.is_unique
    assert raw.timestamp.min() == pd.Timestamp('2016-07-01') and raw.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    full_ids = np.load(STAGE3 / 'preparation/full_clean_train_row_ids.npy')
    assert len(full_ids) == cfg['train_rows'] and np.all(np.diff(full_ids) > 0)
    np.testing.assert_array_equal(np.load(prepared / 'train_row_ids.npy'), full_ids)
    np.testing.assert_array_equal(np.load(prepared / 'dev_row_ids.npy'), ids)
    early_ids = np.load(RESEARCH / 'experiments/meter_models_v1/early_stop_row_ids.npy')
    early = np.isin(ids, early_ids)
    assert early.sum() == cfg['early_rows'] and (~early).sum() == cfg['selection_rows']
    np.testing.assert_array_equal(ids[early], early_ids)
    for filename, expected in [('early_stop_row_ids.npy', early_ids), ('selection_row_ids.npy', ids[~early]), ('early_mask.npy', early)]:
        np.testing.assert_array_equal(np.load(prepared / filename), expected)
    trainmeta = pd.read_parquet(RESEARCH / 'data_cache/train_month01_06.parquet', columns=['original_row_id', 'meter'])
    positions = pd.Index(trainmeta.original_row_id).get_indexer(full_ids); assert (positions >= 0).all()
    trainmeters = trainmeta.meter.to_numpy()[positions]; del trainmeta, positions; gc.collect()
    output = pd.read_parquet(run / 'dev_predictions.parquet'); align(output, raw)
    np.testing.assert_array_equal(output.target_log.to_numpy(), y)
    expected_columns = META + ['target_log', ANCHOR] + [c['name'] for c in protocol['candidates']] + [BLEND]
    assert list(output.columns) == expected_columns
    values = {name: output[name].to_numpy(dtype='float64') for name in expected_columns[len(META) + 1:]}
    candidates = [{'name': ANCHOR, 'backend': 'lgb', 'capacity': 127}] + protocol['candidates']
    records, model_checks = [], []
    for c in candidates:
        name = c['name']; score = scores(raw, y, values[name], early)
        records.append({'model': name, 'backend': c['backend'], 'capacity': c['capacity'], 'scores': score})
        if name == ANCHOR: continue
        folder = run / name; cm = read(folder / 'manifest.json')
        assert cm['prepared_manifest_sha256'] == sha(prepared / 'manifest.json')
        compare_numbers(score, cm['scores'], cfg['score_tolerance'])
        params = dict(protocol[c['backend'] + '_parameters'])
        params['num_leaves' if c['backend'] == 'lgb' else 'max_depth'] = c['capacity']
        assert cm['parameters'] == read(folder / 'parameters_before_fit.json') == params
        family = pd.read_parquet(folder / 'dev_predictions.parquet'); align(family, raw)
        np.testing.assert_array_equal(family.target_log.to_numpy(), y)
        np.testing.assert_array_equal(family[name].to_numpy(), values[name])
        details = read(folder / 'meter_results.json'); assert [r['meter'] for r in details] == [0, 1, 2, 3]
        for meter, info in enumerate(details):
            assert info['model'] == name and info['backend'] == c['backend']
            vi = np.flatnonzero(raw.meter.to_numpy() == meter)
            train_meter_ids = np.load(prepared / f'train_meter{meter}_row_ids.npy')
            np.testing.assert_array_equal(train_meter_ids, full_ids[trainmeters == meter])
            assert info['train_rows'] == len(train_meter_ids)
            np.testing.assert_array_equal(np.load(prepared / f'dev_meter{meter}_row_ids.npy'), ids[vi])
            el = np.flatnonzero(early[vi])
            np.testing.assert_array_equal(np.load(prepared / f'early_meter{meter}_local_positions.npy'), el)
            np.testing.assert_array_equal(np.load(prepared / f'early_meter{meter}_row_ids.npy'), ids[vi][el])
            assert info['early_rows'] == len(el)
            part = pd.read_parquet(folder / f'dev_meter{meter}_predictions.parquet'); align(part, raw.iloc[vi])
            np.testing.assert_array_equal(part.target_log.to_numpy(), y[vi])
            raw_pred = part.raw_prediction.to_numpy(dtype='float64'); assert np.isfinite(raw_pred).all()
            clipped = np.maximum(raw_pred, 0).astype('float32')
            np.testing.assert_array_equal(part[name].to_numpy(), clipped)
            np.testing.assert_array_equal(values[name][vi], clipped)
            compare_numbers(scores(raw.iloc[vi], y[vi], clipped, early[vi]), info['scores'], cfg['score_tolerance'])
            curve = read(folder / f'meter{meter}_training_curve.json')
            contract = read(prepared / f'meter{meter}_feature_contract.json'); assert len(contract['columns']) == 67
            mp = folder / f'meter{meter}.{ "txt" if c["backend"] == "lgb" else "json"}'
            assert sha(mp) == info['model_sha256']
            check = inspect_model(mp, c['backend'], info, curve, contract)
            history = curve['valid_0' if c['backend'] == 'lgb' else 'early']['rmsle_clipped']
            es_score = rmsle(y[vi][el], raw_pred[el])
            assert abs(es_score - history[check['best_round'] - 1]) <= (5.1e-7 if c['backend'] == 'xgb' else 2e-10)
            model_checks.append({'model': name, 'meter': meter, **check, 'independent_ES_score': es_score})
            del part, raw_pred, clipped; gc.collect()
        del family; gc.collect()
    assert len(model_checks) == 20
    saved = read(run / 'all_family_scores.json'); assert [r['model'] for r in saved] == [r['model'] for r in records]
    for actual, expected in zip(records, saved):
        assert (actual['backend'], actual['capacity']) == (expected['backend'], expected['capacity'])
        compare_numbers(actual['scores'], expected['scores'], cfg['score_tolerance'])
    assert sorted(r['capacity'] for r in records if r['backend'] == 'lgb') == [63, 127, 255]
    assert sorted(r['capacity'] for r in records if r['backend'] == 'xgb') == [6, 8, 10]
    winners = {b: family_winner(records, b, cfg['capacity_tie_tolerance']) for b in ('lgb', 'xgb')}
    before = read(run / 'family_winners_before_secondary.json'); assert before['weights'] == [.5, .5]
    for b in winners:
        assert before['winners'][b]['model'] == winners[b]['model']
        compare_numbers(winners[b]['scores'], before['winners'][b]['scores'], cfg['score_tolerance'])
    expected_blend = .5 * values[winners['lgb']['model']] + .5 * values[winners['xgb']['model']]
    np.testing.assert_array_equal(values[BLEND], expected_blend)
    secondary = {'model': BLEND, 'scores': scores(raw, y, values[BLEND], early)}
    secondary_saved = read(run / 'secondary_result.json'); assert secondary_saved['model'] == BLEND and secondary_saved['status'] == 'secondary_only'
    compare_numbers(secondary['scores'], secondary_saved['scores'], cfg['score_tolerance'])
    references = []
    for folder, name, column in refs:
        np.testing.assert_array_equal(np.load(folder / 'train_row_ids.npy'), full_ids)
        np.testing.assert_array_equal(np.load(folder / 'early_stop_row_ids.npy'), early_ids)
        f = pd.read_parquet(folder / 'dev_predictions.parquet', columns=META + ['target_log', column]); align(f, raw)
        np.testing.assert_array_equal(f.target_log.to_numpy(), y)
        p = f[column].to_numpy(dtype='float64')
        if name in values: np.testing.assert_array_equal(values[name], p)
        else: values[name] = p
        references.append({'model': name, 'scores': scores(raw, y, p, early)})
        original_result = next(r for r in read(folder / 'results.json') if r['model'] == column)
        assert abs(references[-1]['scores']['full']['rmsle'] - original_result['rmsle']) <= cfg['score_tolerance']
        del f; gc.collect()
    ref_saved = read(run / 'fixed_reference_scores.json'); assert [r['model'] for r in references] == [r['model'] for r in ref_saved]
    for actual, expected in zip(references, ref_saved): compare_numbers(actual['scores'], expected['scores'], cfg['score_tolerance'])
    strongest = min(references, key=lambda r: (r['scores']['full']['rmsle'], r['model']))
    decision = read(run / 'search_decision.json')
    assert decision['family_search_winners'] == {b: r['model'] for b, r in winners.items()}
    for part, field in [('full', 'full_score_ranking'), ('non_es', 'non_es_score_ranking')]:
        assert decision[field] == [r['model'] for r in sorted(records, key=lambda r: r['scores'][part]['rmsle'])]
    assert decision['promotion_reference']['model'] == strongest['model']
    assert decision['strongest_comparator_review_complete'] == (len(refs) == 5)
    assert decision['automatic_promotion'] is False and decision['reused_development_not_holdout'] is True
    guards = []
    for candidate, saved_guard in zip([winners['lgb'], winners['xgb'], secondary], decision['screen_only']):
        assert saved_guard['model'] == candidate['model'] and saved_guard['promoted'] is False
        computed = numeric_guard(candidate, strongest)
        for k in ('full_relative_gain', 'macro_relative_harm', 'maximum_meter_relative_harm'):
            assert abs(computed[k] - saved_guard[k]) <= cfg['score_tolerance']
        assert computed['numeric_screen_pass'] == saved_guard['numeric_screen_pass']
        guards.append({'model': candidate['model'], **computed, 'promoted': False})
    assert len(decision['screen_only']) == 3
    pairs = decision['paired_outcomes_against_all_references']
    assert len(pairs) == 7 * len(references)
    for candidate in records + [secondary]:
        for reference in references:
            saved_pair = [r for r in pairs if r['candidate'] == candidate['model'] and r['reference'] == reference['model']]
            assert len(saved_pair) == 1
            g = numeric_guard(candidate, reference)
            compare_numbers({k: g[k] for k in ('full_relative_gain', 'macro_relative_harm', 'meter_relative_harm')}, saved_pair[0], cfg['score_tolerance'])
    primary = primary_choice(winners['lgb'], winners['xgb'], secondary, cfg['capacity_tie_tolerance'])
    ci_candidates = list(dict.fromkeys([primary['model'], BLEND])); comparisons = []
    squared = {n: (values[n] - y) ** 2 for n in set(ci_candidates + [r['model'] for r in references])}
    for candidate in ci_candidates:
        for ref in references:
            reference = ref['model']; b, c = squared[reference], squared[candidate]
            comparisons.append({'candidate': candidate, 'reference': reference,
                'relative_improvement_pct': 100 * (1 - np.sqrt(c.mean() / b.mean())),
                'building_cluster': bootstrap(raw.building_id.to_numpy(), b, c, repeats=cfg['bootstrap_replicates'], seed=cfg['bootstrap_seed']),
                'site_cluster': bootstrap(raw.site_id.to_numpy(), b, c, repeats=cfg['bootstrap_replicates'], seed=cfg['bootstrap_seed'])})
    masks = {'all': np.ones(len(raw), dtype=bool), 'non_ES': ~early, 'ES': early, 'zero': y == 0, 'positive': y > 0,
             'July': raw.timestamp.dt.month.eq(7).to_numpy(), 'August': raw.timestamp.dt.month.eq(8).to_numpy()}
    masks.update({f'meter_{m}': raw.meter.eq(m).to_numpy() for m in range(4)})
    metric_rows, strata_rows = [], []
    for name, pred in values.items():
        score = scores(raw, y, pred, early)
        metric_rows.append({'model': name, **{k: v for k, v in score['full'].items() if not isinstance(v, dict)}, 'non_ES_rmsle': score['non_es']['rmsle']})
        sq = (pred - y) ** 2
        for label, mask in masks.items():
            strata_rows.append({'model': name, 'stratum': label, 'n': int(mask.sum()),
                'rmsle': float(np.sqrt(sq[mask].mean())) if mask.any() else None, 'squared_log_error_sum': float(sq[mask].sum())})
    for path, value in snapshots.items(): assert sha(path) == value, path
    report = {'status': 'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT', 'rows': len(raw), 'early_rows': int(early.sum()), 'non_ES_rows': int((~early).sum()),
        'model_metrics': metric_rows, 'family_winners': {b: r['model'] for b, r in winners.items()},
        'prospective_primary_recommendation': {'model': primary['model'], 'rule': cfg['primary_rule'], 'admitted': False, 'not_a_capacity_runner_decision': True},
        'strongest_fixed_reference': strongest['model'], 'verified_runner_numerical_guards': guards,
        'faithful_reference_bound': len(refs) == 5, 'checks': {'raw_targets_and_metadata_allrows_exact': True,
            'common_clean_IDs_and_meter_partition': True, 'all20_models_curve_best_rounds_save_best_checked': True,
            'all_part_predictions_clipped_and_pooled_exact': True, 'independent_metrics_rankings_and_only_fixed_blend': True,
            'all_bound_references_and_promotion_guards_recomputed': True, 'all_input_hashes_rechecked_before_output': True},
        'provenance_limit': cfg['provenance_limit'], 'uncertainty_scope': cfg['ci_scope'], 'claim_scope': cfg['claims'],
        'model_replay': 'None; training runner handled serialization roundtrips. This audit checks saved arithmetic, structures and complete curves.',
        'input_snapshot_sha256': sha(dest / 'input_snapshot.json'), 'audit_sha256': sha(Path(__file__)), 'config_sha256': sha(HERE / 'audit_config.json'),
        'energy_model_fits': 0, 'sealed_labels_decoded': False, 'automatic_promotion': False}
    dump(dest / 'audit.json', report); dump(dest / 'checked_models.json', model_checks); dump(dest / 'comparisons.json', comparisons)
    dump(dest / 'decision.json', {'verified_runner_family_winners': report['family_winners'], 'strongest_fixed_reference': strongest['model'],
        'verified_runner_numerical_guards': guards, 'prospective_forward_primary_recommendation': report['prospective_primary_recommendation'],
        'automatically_promoted': False, 'novelty_claim': False, 'SOTA_claim': False, 'test_unlock': False})
    pd.DataFrame(metric_rows).to_csv(dest / 'metrics.csv', index=False); pd.DataFrame(strata_rows).to_csv(dest / 'strata.csv', index=False)
    print(json.dumps({'status': report['status'], 'output': str(dest), 'prospective_primary_recommendation': primary['model'], 'family_winners': report['family_winners']}))


def synthetic_checks():
    cfg, _ = check_sources()
    meta = pd.DataFrame({'building_id': [2, 2, 9, 9], 'meter': [0, 0, 1, 1]})
    y, p, es = np.array([0., 2., 1., 4.]), np.array([1., 2., 3., 3.]), np.array([True, False, False, True])
    actual = scores(meta, y, p, es)
    assert abs(actual['full']['rmsle'] - np.sqrt(1.5)) < 1e-15
    assert abs(actual['full']['macro_building_meter_rmsle'] - (np.sqrt(.5) + np.sqrt(2.5)) / 2) < 1e-15
    assert actual['non_es']['rmsle'] == np.sqrt(2) and rmsle([0., 2.], [-3., 1.]) == np.sqrt(.5)
    records = [{'model': str(c), 'backend': 'lgb', 'capacity': c, 'scores': {'non_es': {'rmsle': v}}} for c, v in [(255, .9), (127, .9000002), (63, .9000009)]]
    assert family_winner(records, 'lgb', 1e-6)['capacity'] == 63
    l, x, b = [{'model': name, 'scores': {'non_es': {'rmsle': v}}} for name, v in [('l', .9), ('x', .8999998), ('b', .8999997)]]
    assert primary_choice(l, x, b, 1e-6)['model'] == 'l'
    b['scores']['non_es']['rmsle'] = .899
    assert primary_choice(l, x, b, 1e-6)['model'] == 'b'
    np.testing.assert_array_equal(.5 * np.array([0., 2.]) + .5 * np.array([2., 4.]), [1., 3.])
    boot = bootstrap([1, 1, 2, 2], np.array([1., 4., 1., 4.]), np.array([.25, 1., .25, 1.]), repeats=20, seed=7)
    np.testing.assert_array_equal(boot['relative_improvement_pct_95_interval'], [50., 50.])
    assert curve_summary([3., 2., 1.] + [1.] + [2.] * 59,
        {'best_iteration_one_based': 3, 'evaluated_rounds': 63, 'hit_cap': False}) == 3
    assert curve_summary(np.arange(9999, 0, -1),
        {'best_iteration_one_based': 9999, 'evaluated_rounds': 9999, 'hit_cap': True}) == 9999
    base = {'scores': {'full': {'rmsle': 1., 'macro_building_meter_rmsle': 1., 'by_meter': {str(m): 1. for m in range(4)}}}}
    candidate = {'scores': {'full': {'rmsle': .98, 'macro_building_meter_rmsle': .99, 'by_meter': {str(m): 1. for m in range(4)}}}}
    assert numeric_guard(candidate, base)['numeric_screen_pass']
    candidate['scores']['full']['by_meter']['1'] = 1.03
    assert not numeric_guard(candidate, base)['numeric_screen_pass']
    raw = pd.DataFrame({**meta, 'original_row_id': [0, 1, 2, 3], 'site_id': [0, 0, 1, 1], 'timestamp': pd.date_range('2016-07-01', periods=4, freq='h')})
    try: align(raw.iloc[::-1], raw)
    except AssertionError: pass
    else: raise AssertionError('Row permutation accepted')
    try: gate(None)
    except PermissionError: pass
    else: raise AssertionError('Missing release accepted')
    return {'status': 'PASS_SOURCE_AND_SCALAR_SYNTHETIC_ONLY', 'checks': {'independent_micro_macro_nonES_scalar': True,
        'clipped_native_metric_scalar': True, 'family_simpler_capacity_tie': True, 'primary_single_family_and_blend_rules': True,
        'fixed_half_algebra': True, 'paired_cluster_constant_ratio_oracle': True, 'row_shuffle_rejected': True, 'missing_release_rejected': True,
        'first_minimum_patience_and_cap_rounds': True, 'numeric_guard_pass_and_meter_harm_rejection': True},
        'auditor_sha256': sha(Path(__file__)), 'config_sha256': sha(HERE / 'audit_config.json'),
        'candidate_predictions_read': False, 'real_rows_read': 0, 'toy_energy_fits': 0, 'sealed_labels_decoded': False}


def main():
    ap = argparse.ArgumentParser(); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-code', action='store_true'); mode.add_argument('--audit', action='store_true')
    ap.add_argument('--receipt'); ap.add_argument('--release'); ap.add_argument('--tag'); args = ap.parse_args()
    if args.check_code:
        result = synthetic_checks()
        if args.receipt: dump(HERE / local_tag(args.receipt), result)
        print(json.dumps(result)); return
    checked = gate(args.release)
    dest = HERE / local_tag(args.tag)
    if dest.exists(): raise FileExistsError(f'Preserving existing audit {dest}')
    dest.mkdir(); dump(dest / 'input_snapshot.json', checked[-1])
    dump(dest / 'invocation.json', {'release': str(Path(args.release).resolve()), 'release_sha256': sha(args.release), 'started': datetime.datetime.now().isoformat()})
    try: perform(dest, checked)
    except Exception as error:
        dump(dest / 'failure.json', {'error': repr(error), 'traceback': traceback.format_exc()}); raise


if __name__ == '__main__': main()
