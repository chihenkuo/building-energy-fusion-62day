"""Verify actual eligibility rosters without decoding any energy target."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import pyarrow as pa
from eligibility import ARMS, META, validation_mask
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
RUN = RESEARCH / 'stage3/forward_validation_runner/runs/run_v1'
EXPECTED = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    receipt = RUN / 'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    assert sha(receipt) == EXPECTED
    r = json.loads(receipt.read_text(encoding='utf-8-sig'))
    pins = {str(receipt): EXPECTED}
    for name in ('protocol_v1.json', 'eligibility.py', 'check_eligibility.py', 'eligibility_checks_v1.json', 'preflight_metadata.py'):
        pins[str(HERE / name)] = sha(HERE / name)
    checks = json.loads((HERE / 'eligibility_checks_v1.json').read_text())
    assert all(checks['checks'].values())
    rows = []
    for origin, stage in [('2016-06-01', 'first_seed'), ('2016-07-01', 'pilot_july'), ('2016-08-01', 'first_seed')]:
        directory = RUN / stage / origin / 'prepared'
        mp = directory / 'manifest.json'
        pins[str(mp)] = r['input_sha256'][str(mp)]
        assert sha(mp) == pins[str(mp)]
        manifest = json.loads(mp.read_text(encoding='utf-8-sig'))
        frames = {}
        for role in ('inner_fit', 'inner_es'):
            artifact = manifest['roles'][role]['metadata']
            p = directory / artifact['path']
            pins[str(p)] = artifact['sha256']
            assert sha(p) == pins[str(p)]
            frames[role] = pd.read_parquet(p, columns=META, filters=[('meter', '==', 0)])
        es = frames['inner_es']
        for arm in ARMS:
            take = validation_mask(frames['inner_fit'], es, origin, arm)
            ids = es.loc[take, 'original_row_id'].to_numpy(dtype='<i8')
            rows.append(dict(origin=origin, arm=arm, original_rows=len(es), selected_rows=int(take.sum()),
                removed_rows=int((~take).sum()), original_site0_rows=int(es.site_id.eq(0).sum()),
                selected_site0_rows=int(es.loc[take].site_id.eq(0).sum()),
                selected_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                selected_ids_encoding='Original ordered row IDs, little-endian signed int64 bytes'))
    assert all(sha(p) == h for p, h in pins.items())
    report = dict(status='PASS_ACTUAL_METADATA_PREFLIGHT_NO_FITS', input_sha256=pins, rosters=rows,
        project_target_reads=0, model_fits=0, runner_implemented=False, queued=False,
        initial_synthetic_issue='Pandas 3 read-only boolean array fixed by an explicit private copy before mask intersection; all 8 synthetic checks then passed.')
    with (HERE / 'metadata_preflight_v1.json').open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'status': report['status'], 'rosters': rows}, ensure_ascii=False))

if __name__ == '__main__':
    main()
