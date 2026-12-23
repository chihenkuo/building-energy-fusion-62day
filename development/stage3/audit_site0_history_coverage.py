"""Metadata-only follow-up to completed June development localization."""
import hashlib
import json
from pathlib import Path
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'stage3/forward_validation_runner/runs/run_v1'
OUT = ROOT / 'stage3/june_electricity_localization_v1'
EXPECTED = '65f3ceebdc7e29e5d33030214a5d7edda72e150401b5262e929ac96441d5e35d'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    receipt = RUN / 'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    assert sha(receipt) == EXPECTED
    r = json.loads(receipt.read_text(encoding='utf-8-sig'))
    pins = {str(receipt): EXPECTED}
    paths = []
    for origin, stage in [('2016-06-01', 'first_seed'), ('2016-07-01', 'pilot_july'), ('2016-08-01', 'first_seed')]:
        directory = RUN / stage / origin / 'prepared'
        manifest = directory / 'manifest.json'
        pins[str(manifest)] = r['input_sha256'][str(manifest)]
        assert sha(manifest) == pins[str(manifest)]
        m = json.loads(manifest.read_text(encoding='utf-8-sig'))
        for role in ('inner_fit', 'inner_es', 'full_refit'):
            part = m['roles'][role]['metadata']
            path = directory / part['path']
            pins[str(path)] = part['sha256']
            paths.append((origin, role, path))
    assert all(sha(p) == h for p, h in pins.items())
    rows = []
    for origin, role, path in paths:
        frame = pd.read_parquet(path, columns=['building_id', 'meter', 'site_id', 'timestamp'],
            filters=[('meter', '==', 0), ('site_id', '==', 0)])
        assert frame.timestamp.lt(origin).all()
        rows.append(dict(origin=origin, role=role, rows=len(frame), buildings=int(frame.building_id.nunique()),
            first=str(frame.timestamp.min()), last=str(frame.timestamp.max()),
            pre_may20_rows=int(frame.timestamp.lt('2016-05-20').sum())))
    assert rows[0]['rows'] == 0
    assert all(x['pre_may20_rows'] == 0 for x in rows if x['role'] != 'inner_es')
    sites = pd.read_csv(OUT / 'by_site.csv')
    site0 = sites.loc[sites.site_id.eq(0)].iloc[0]
    cross = pd.read_csv(OUT / 'site_target_weather.csv')
    joint = cross.loc[cross.site_id.eq(0) & cross.target_state.eq('positive') & cross.weather_support.eq('above')].iloc[0]
    assert all(sha(p) == h for p, h in pins.items())
    result = dict(status='PASS_METADATA_ONLY_SITE0_COVERAGE_AUDIT', input_sha256=pins,
        script_sha256=sha(__file__), coverage=rows,
        site0_fraction_of_electricity_net_excess_sse=float(site0.excess_sse / sites.excess_sse.sum()),
        site0_fraction_of_electricity_rows=float(site0.n / sites.n.sum()),
        site0_positive_above_support_rows=int(joint.n),
        site0_positive_above_support_excess_sse=float(joint.excess_sse),
        new_target_reads=False, model_fits=0, sealed_test_reads=False,
        interpretation=[
            'June inner training contains no clean site0 electricity rows. Full refit subsequently contains 104 buildings and only May20-May31 history. Inner validation covers 105 buildings and includes pre-May20 raw rows by the existing raw-validation policy.',
            'This is a known-protocol population/support mismatch between early-stopping training and full refit, not proof of a software bug or leakage.',
            'July and August inner training already contain site0 electricity history; the June condition is materially different.',
            'The same site0 positive above-weather-support intersection accounts for the concentrated excess error, but site, limited history, cleaning policy, units and weather shift remain confounded.',
            'No observations may be removed from scoring to repair the failed primary. Any support-aware training or stopping correction requires a new controlled development experiment and subsequent untouched assessment.',
            'This evidence updates the earlier July-only assessment: lack of a July weather-support failure does not exclude a June site-specific failure. It still does not justify an untested hard routing rule.'
        ])
    destination = OUT / 'history_coverage_audit.json'
    with destination.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'interpretation')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
