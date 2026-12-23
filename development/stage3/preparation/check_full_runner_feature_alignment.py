"""Independently exercise production feature/subset AST with synthetic rows only."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'run_full_data.py'
RESEARCH = HERE.parents[1]
WEATHER_SOURCE = RESEARCH / 'stage2/weather_context/run_weather_context.py'
FEATURE_SOURCE = RESEARCH / 'experiments/run_screen.py'
PROTOCOL = HERE.parent / 'full_data_protocol.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def forbidden_read(*args, **kwargs):
    raise AssertionError('This synthetic test must not read any Parquet or NumPy dataset.')


def main():
    paths = [SOURCE, WEATHER_SOURCE, FEATURE_SOURCE, PROTOCOL]
    frozen = {str(p): sha(p) for p in paths}
    pd.read_parquet = forbidden_read
    np.load = forbidden_read
    real_read_csv = pd.read_csv
    allowed_metadata = (RESEARCH.parent / 'building_metadata.csv').resolve()
    csv_reads = []

    def guarded_csv(path, *args, **kwargs):
        assert Path(path).resolve() == allowed_metadata
        csv_reads.append(str(allowed_metadata))
        return real_read_csv(path, *args, **kwargs)

    pd.read_csv = guarded_csv
    spec = importlib.util.spec_from_file_location('full_runner_under_review', SOURCE)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.lgb.LGBMRegressor.fit = forbidden_read

    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    family_loop = next(n for n in run.body if isinstance(n, ast.For)
                       and isinstance(n.target, ast.Name) and n.target.id == 'family')
    meter_loop = next(n for n in family_loop.body if isinstance(n, ast.For)
                      and isinstance(n.target, ast.Name) and n.target.id == 'meter')
    names = {'tr', 'va', 'es', 'local_early', 'tt', 'vv'}
    selected = []
    for node in meter_loop.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names
                                               for t in node.targets):
            selected.append(copy.deepcopy(node))
        if isinstance(node, ast.If) and 'full_meter_lgb_native' in ast.unparse(node.test):
            selected.append(copy.deepcopy(node))
    assert len(selected) == 7, [ast.unparse(n) for n in selected]
    production = compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                         str(SOURCE), 'exec')

    weather_times = pd.date_range('2016-01-15', '2016-01-26', freq='h').append(
        pd.date_range('2016-08-25', '2016-09-01 08:00', freq='h'))
    weather_columns = ['air_temperature', 'cloud_coverage', 'dew_temperature',
                       'precip_depth_1_hr', 'sea_level_pressure', 'wind_direction', 'wind_speed']
    blocks = []
    for site in (0, 1):
        block = pd.DataFrame({'timestamp': weather_times, 'site_id': site})
        for j, col in enumerate(weather_columns):
            block[col] = np.arange(len(block), dtype=float) * .05 + j * 10 + site * 100
        blocks.append(block)
    raw_weather = pd.concat(blocks, ignore_index=True)
    aligned = raw_weather.copy()
    aligned.timestamp += pd.to_timedelta(aligned.site_id.map(
        dict(enumerate(runner.STANDARD_OFFSETS))), unit='h')
    context = runner.make_weather_context(aligned)

    def synthetic_rows(n, start, first_id):
        frame = pd.DataFrame({
            'original_row_id': first_id + np.arange(n) * 3,
            'timestamp': pd.Timestamp(start) + pd.to_timedelta(np.arange(n) // 4, unit='h'),
            'building_id': np.arange(n), 'meter': np.arange(n) % 4,
            'site_id': (np.arange(n) // 4) % 2,
            'primary_use': ['Office'] * n,
            'square_feet': 1000. + np.arange(n) * 17,
            'year_built': [2000.] * n, 'floor_count': [2.] * n,
            'meter_reading': 200. + np.arange(n) * 11})
        for col in weather_columns:
            frame[col] = -9999.
        # Deliberately nonconsecutive, nonmonotone labels; row order remains fixed.
        frame.index = 100000 + np.arange(n)[::-1] * 13
        return frame

    train = synthetic_rows(48, '2016-01-22', 500)
    dev = synthetic_rows(32, '2016-08-31 16:00', 5000)
    early_positions = np.array([0, 5, 10, 15, 16, 21, 26, 31])
    early = np.isin(np.arange(len(dev)), early_positions)
    vy = np.log1p(dev.meter_reading.to_numpy(dtype='float32'))
    before_train = train.copy(deep=True)
    before_dev = dev.copy(deep=True)
    records = []
    for family in runner.FAMILIES:
        if family == 'full_meter_lgb_native':
            global_train = runner.enrich(runner.features(train), train)
            global_dev = runner.enrich(runner.features(dev), dev)
        else:
            global_train = runner.attach(train, context, aligned)
            global_dev = runner.attach(dev, context, aligned)
        assert len(global_dev.columns) == (37 if family == 'full_meter_lgb_native' else 67)
        for meter in range(4):
            scope = dict(runner.__dict__)
            scope.update(train=train, dev=dev, early=early, family=family,
                         meter=meter, context=context, aligned=aligned)
            exec(production, scope)
            tr, va, es, local = [scope[k] for k in ['tr', 'va', 'es', 'local_early']]
            tx, vx = scope['tx'], scope['vx']
            expected_ids = dev.original_row_id.to_numpy()[es]
            actual_ids = scope['vv'].original_row_id.to_numpy()[local]
            np.testing.assert_array_equal(actual_ids, expected_ids)
            np.testing.assert_array_equal(vy[va][local], vy[es])
            pd.testing.assert_frame_equal(tx.reset_index(drop=True),
                global_train.loc[tr].reset_index(drop=True))
            pd.testing.assert_frame_equal(vx.reset_index(drop=True),
                global_dev.loc[va].reset_index(drop=True))
            pd.testing.assert_frame_equal(vx.loc[local].reset_index(drop=True),
                global_dev.loc[es].reset_index(drop=True))
            # Independent lineage marker survives feature dropping / weather merges.
            np.testing.assert_allclose(vx.loc[local].square_feet.to_numpy(),
                np.log1p(dev.square_feet.to_numpy()[es]).astype('float32'), rtol=0, atol=0)
            assert not {'meter_reading', 'target_log', 'original_row_id', 'timestamp'}.intersection(vx)
            records.append({'family': family, 'meter': meter, 'features': len(vx.columns),
                            'early_rows': int(es.sum()),
                            'exact_early_ids_in_order': actual_ids.tolist(),
                            'global_and_local_feature_construction_equal': True,
                            'early_features_and_synthetic_labels_aligned': True})
        changed = dev.copy()
        changed['meter_reading'] = -123456.
        changed_x = (runner.enrich(runner.features(changed), changed)
                     if family == 'full_meter_lgb_native'
                     else runner.attach(changed, context, aligned))
        pd.testing.assert_frame_equal(global_dev, changed_x)
    pd.testing.assert_frame_equal(train, before_train)
    pd.testing.assert_frame_equal(dev, before_dev)
    for p, digest in frozen.items():
        assert sha(Path(p)) == digest, p
    result = {'status': 'passed', 'reviewed_source_sha256': frozen,
              'synthetic_rows': {'train': len(train), 'dev': len(dev)},
              'families_tested': list(runner.FAMILIES), 'per_meter_checks': records,
              'actual_energy_target_columns_read': [], 'parquet_files_read': [],
              'numpy_dataset_files_read': [], 'models_fitted': 0,
              'allowed_csv_reads': sorted(set(csv_reads)),
              'production_feature_subset_ast_exercised': [ast.unparse(n) for n in selected],
              'nonconsecutive_nonmonotone_dataframe_indices': True,
              'target_perturbation_does_not_change_features': True,
              'source_files_unchanged_during_check': True,
              'python': sys.executable, 'numpy': np.__version__, 'pandas': pd.__version__}
    (HERE / 'full_runner_feature_alignment_check.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('production_feature_subset_ast_exercised', 'per_meter_checks')},
                     ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
