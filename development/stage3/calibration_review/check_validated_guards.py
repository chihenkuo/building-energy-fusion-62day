"""Independent synthetic guard/application test; no production data/state opened."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'calibration'
sys.path.insert(0, str(SOURCE))
import calibration as core
import validated_guard as guard
import apply_july_validated as application


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def main():
    sources = [SOURCE / name for name in ['calibration.py', 'validated_guard.py',
        'apply_july_validated.py', 'evaluate_validated.py', 'guard_release_v1.json']]
    before = {str(p): guard.sha(p) for p in sources}
    root = HERE / 'synthetic_guard_fixture_v1'
    assert not root.exists(), 'Preserve each run; use a new fixture name to repeat.'
    folder = root / 'stage3/calibration'
    july = folder / 'run_v1/july_frozen'
    july.mkdir(parents=True)
    history = pd.DataFrame({'original_row_id': [1, 2], 'building_id': [10, 10],
        'meter': [0, 0], 'site_id': [0, 0], 'timestamp': pd.to_datetime(['2016-04-10','2016-05-10']),
        'origin_month': [4, 5], 'eligible': [True, True], 'target_log': [2., 3.],
        core.BASE_COLUMN: [1., 1.]})
    state, ids = core.fit_state(history, '2016-07-01')
    (july / 'state.json').write_bytes(core.canonical(state))
    np.save(july / 'fit_row_ids.npy', ids)
    (root / 'source_marker.txt').write_text('synthetic original source', encoding='utf-8')
    (root / 'wrapper_marker.txt').write_text('synthetic wrapper source', encoding='utf-8')
    registry = {'source_sha256': {'source_marker.txt': guard.sha(root / 'source_marker.txt')}}
    dump(folder / 'registry_v1.json', registry)
    freeze = {'registry_sha256': guard.sha(folder / 'registry_v1.json'),
        'state_sha256': guard.sha(july / 'state.json'),
        'fit_ids_file_sha256': guard.sha(july / 'fit_row_ids.npy'),
        'source_sha256': registry['source_sha256'], 'transfer_warning': 'synthetic only'}
    dump(july / 'freeze.json', freeze)
    dump(folder / 'run_v1/manifest.json', {'status': 'prepared_not_evaluated',
        'july_freeze_sha256': guard.sha(july / 'freeze.json')})
    release = {**{k: freeze[k] for k in ['registry_sha256','state_sha256','fit_ids_file_sha256']},
        'july_freeze_sha256': guard.sha(july / 'freeze.json'),
        'guard_source_sha256': {'wrapper_marker.txt': guard.sha(root / 'wrapper_marker.txt')}}
    dump(folder / 'guard_release_v1.json', release)
    guard.HERE, guard.RESEARCH, guard.RELEASE = folder, root, folder / 'guard_release_v1.json'
    checked = guard.load_verified()
    expected_release = checked['release_sha256']
    failures = {}
    for relative in ['source_marker.txt', 'wrapper_marker.txt',
        'stage3/calibration/registry_v1.json', 'stage3/calibration/run_v1/july_frozen/freeze.json',
        'stage3/calibration/run_v1/july_frozen/state.json',
        'stage3/calibration/run_v1/july_frozen/fit_row_ids.npy',
        'stage3/calibration/guard_release_v1.json']:
        p = root / relative
        saved = p.read_bytes()
        p.write_bytes(saved + b'\n')
        try:
            guard.load_verified(expected_release)
        except AssertionError:
            failures[relative] = 'rejected'
        else:
            raise AssertionError('Changed frozen member was accepted: ' + relative)
        finally:
            p.write_bytes(saved)
    manifest_path = folder / 'run_v1/manifest.json'
    original = manifest_path.read_bytes()
    manifest = json.loads(original); manifest['july_freeze_sha256'] = '0'*64
    dump(manifest_path, manifest)
    try:
        guard.load_verified(expected_release)
    except AssertionError:
        failures['run_manifest_anchor'] = 'rejected'
    else:
        raise AssertionError('Incorrect run anchor accepted')
    finally:
        manifest_path.write_bytes(original)
    whitelist = {}
    for name in ['target_log', 'meter_reading', 'y', 'full_meter_lgb_clock']:
        try:
            application.apply_file(root / 'MUST_NOT_OPEN.parquet', name, root / 'MUST_NOT_WRITE')
        except ValueError:
            whitelist[name] = 'rejected_before_input_open'
        else:
            raise AssertionError('Unregistered base accepted')
    frame = pd.DataFrame({'original_row_id': [101, 102, 103], 'building_id': [10, 99, 10],
        'meter': [0, 0, 0], 'site_id': [0, 0, 0],
        'timestamp': pd.to_datetime(['2016-07-01', '2016-08-01', '2016-08-31']),
        'full_meter_lgb_native': [0., 1., 2.], 'target_log': [1234., -9999., np.nan]})
    input1 = root / 'synthetic_input1.parquet'; frame.to_parquet(input1, index=False)
    real_read = pd.read_parquet
    reads = []
    def controlled_read(path, columns=None, **kwargs):
        assert Path(path).resolve().is_relative_to(root.resolve())
        assert columns == core.META + ['full_meter_lgb_native']
        reads.append({'synthetic_input': str(path), 'columns': columns})
        return real_read(path, columns=columns, **kwargs)
    application.pd.read_parquet = controlled_read
    result1 = application.apply_file(input1, 'full_meter_lgb_native', root / 'application1')
    frame['target_log'] = [-2e6, 1e6, 3e6]
    input2 = root / 'synthetic_input2.parquet'; frame.to_parquet(input2, index=False)
    result2 = application.apply_file(input2, 'full_meter_lgb_native', root / 'application2')
    application.pd.read_parquet = real_read
    assert result1['input_projection_sha256'] == result2['input_projection_sha256']
    out1 = real_read(root / 'application1/predictions_without_targets.parquet')
    out2 = real_read(root / 'application2/predictions_without_targets.parquet')
    pd.testing.assert_frame_equal(out1, out2)
    assert 'target_log' not in out1 and result1['target_columns_decoded'] == []
    np.testing.assert_array_equal(out1.original_row_id, frame.original_row_id)
    delta = core.corrections(state, frame[core.META])
    np.testing.assert_array_equal(out1[['C1','C2','C3']],
        np.maximum(frame.full_meter_lgb_native.to_numpy()[:, None] + delta, 0.))
    assert before == {str(p): guard.sha(p) for p in sources}
    result = {'status': 'passed', 'production_data_or_calibration_states_opened': [],
        'production_sources_unchanged_sha256': before,
        'positive_bundle_check': True, 'negative_bundle_checks': failures,
        'unregistered_base_columns': whitelist, 'synthetic_application_reads': reads,
        'synthetic_target_poison_invariant_predictions_and_projection_hash': True,
        'corrected_logs_and_original_ids_exact': True, 'decoded_target_columns': [],
        'scope': 'Imported production functions against synthetic files only; no actual future model input or energy targets read.'}
    dump(HERE / 'validated_guard_synthetic_check.json', result)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
