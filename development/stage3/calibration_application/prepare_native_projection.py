"""Make an immutable target-free projection of the completed native family only."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'full_data_v1'
NAME = 'full_meter_lgb_native'
META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


if __name__ == '__main__':
    dest = HERE / 'native_projection_v1'
    if dest.exists():
        raise RuntimeError('Refusing to overwrite immutable projection')
    meter_results = json.loads((SOURCE / 'meter_results.json').read_text(encoding='utf-8'))
    native_results = [r for r in meter_results if r['family'] == NAME]
    assert {r['meter'] for r in native_results} == {0, 1, 2, 3}
    parts = []
    lineage = []
    for meter in range(4):
        path = SOURCE / f'{NAME}_meter{meter}_predictions.parquet'
        frame = pd.read_parquet(path, columns=META + [NAME])
        assert frame.meter.eq(meter).all() and frame.original_row_id.is_unique
        record = next(r for r in native_results if r['meter'] == meter)
        assert len(frame) == record['n']
        model_path = SOURCE / f'{NAME}_meter{meter}.txt'
        assert sha(model_path) == record['model_sha256']
        lineage.append({'path': str(path), 'rows': len(frame), 'projected_columns': META + [NAME],
                        'projection_pandas_hash_sha256': hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype='<u8').tobytes()).hexdigest(),
                        'model_sha256': record['model_sha256']})
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    np.testing.assert_array_equal(data.original_row_id, np.load(SOURCE / 'dev_row_ids.npy'))
    assert len(data) == 3460272 and data.original_row_id.is_unique
    assert data.timestamp.min() == pd.Timestamp('2016-07-01')
    assert data.timestamp.max() == pd.Timestamp('2016-08-31 23:00')
    assert np.isfinite(data[NAME]).all() and (data[NAME] >= 0).all()
    assert not any('target' in c or c == 'meter_reading' for c in data.columns)
    dest.mkdir(parents=True)
    data.to_parquet(dest / 'predictions_without_targets.parquet', index=False)
    manifest = {'status': 'PASS', 'rows': len(data), 'columns': data.columns.tolist(),
                'scope': 'Immutable projection of completed native family; clock family may still run. No combined live file read.',
                'target_columns_read': [], 'source_parts': lineage,
                'script_sha256': sha(Path(__file__)), 'prediction_sha256': sha(dest / 'predictions_without_targets.parquet')}
    (dest / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
