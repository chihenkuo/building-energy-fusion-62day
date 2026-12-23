"""Describe audited development errors; no targets, predictions or fits are read."""
from pathlib import Path
import csv
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'capacity_search_output_audit/audit_v1'
BASE = 'full_meter_lgb_standard_clock_context_cap9999'
CANDIDATE = 'fixed_half_lgb_xgb_family_winners'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    audit_path = SOURCE / 'audit.json'
    assert sha(audit_path) == '367355755fc75c4bb11f0648ef1264c3b5e55834aeba892e5a53b3006dc00488'
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    assert audit['status'] == 'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT'
    with (SOURCE / 'strata.csv').open(encoding='utf8', newline='') as stream:
        records = list(csv.DictReader(stream))
    indexed = {(x['model'], x['stratum']): x for x in records}
    assert len(indexed) == len(records)
    strata = ['all', 'non_ES', 'ES', 'zero', 'positive', 'July', 'August'] + [f'meter_{m}' for m in range(4)]
    rows = []
    for stratum in strata:
        b, c = indexed[BASE, stratum], indexed[CANDIDATE, stratum]
        assert int(b['n']) == int(c['n']) > 0
        n = int(b['n'])
        bs, cs = [float(x['squared_log_error_sum']) for x in (b, c)]
        br, cr = [float(x['rmsle']) for x in (b, c)]
        assert all(math.isfinite(v) and v >= 0 for v in (bs, cs, br, cr))
        assert math.isclose(br, math.sqrt(bs/n), abs_tol=1e-12)
        assert math.isclose(cr, math.sqrt(cs/n), abs_tol=1e-12)
        rows.append(dict(stratum=stratum, n=n, baseline_rmsle=br, candidate_rmsle=cr,
                         rmsle_improvement_pct=100*(1-cr/br), baseline_sse=bs,
                         candidate_sse=cs, signed_sse_reduction=bs-cs))
    by = {x['stratum']: x for x in rows}
    for partition in [('zero', 'positive'), ('July', 'August'), ('ES', 'non_ES'), tuple(f'meter_{m}' for m in range(4))]:
        assert sum(by[k]['n'] for k in partition) == by['all']['n']
        for key in ('baseline_sse', 'candidate_sse', 'signed_sse_reduction'):
            assert math.isclose(sum(by[k][key] for k in partition), by['all'][key], rel_tol=1e-10, abs_tol=1e-6)
    total = by['all']['signed_sse_reduction']
    for row in rows:
        row['signed_fraction_of_total_sse_reduction'] = row['signed_sse_reduction']/total if total else None
    source_paths = [audit_path, SOURCE/'strata.csv', SOURCE/'comparisons.json', Path(__file__)]
    report = dict(status='AUDITED_DEVELOPMENT_STRATA_ARITHMETIC_VERIFIED', baseline=BASE, candidate=CANDIDATE,
                  source_sha256={str(p): sha(p) for p in source_paths}, strata=rows,
                  zero_row_fraction=by['zero']['n']/by['all']['n'],
                  zero_sse_fraction_baseline=by['zero']['baseline_sse']/by['all']['baseline_sse'],
                  zero_sse_fraction_candidate=by['zero']['candidate_sse']/by['all']['candidate_sse'],
                  limitations=['Exposed development only; no new validation or novel mechanism.',
                               'Signed squared-log-error accounting is not causal attribution or physical energy savings.',
                               'Fractions from overlapping partitions must not be added together.',
                               'Zero/positive strata use observed targets for evaluation only; they are not an available routing rule.'],
                  model_fits=0, raw_targets_read=0, predictions_read=0, changes_to_frozen_primary=False)
    destination = HERE/'capacity_result_analysis_v1'
    destination.mkdir(exist_ok=False)
    (destination/'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    with (destination/'strata_comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256', 'limitations')}))


if __name__ == '__main__':
    main()
