"""Descriptive squared-error decomposition of an already scored fixed half blend."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyse(receipt, expected, output):
    receipt, output = Path(receipt), Path(output)
    assert sha(receipt) == expected
    r = json.loads(receipt.read_text(encoding='utf-8-sig'))
    assert r['complete'] and all(r['checks'].values())
    assert r['primary'] == 'fixed_half_lgb_xgb_family_winners'
    scorer = next(Path(p) for p in r['source_sha256'] if p.endswith('score_forward.py'))
    assert sha(scorer) == r['source_sha256'][str(scorer)]
    # The reviewed scorer forms the half blend in clipped log-prediction space.
    assert "systems[BLEND]=.5*systems[identity['lgb']]+.5*systems[identity['xgb']]" in scorer.read_text(encoding='utf8')
    data = {(x['origin'], x['system'], x['stratum']): x for x in r['strata']}
    assert len(data) == len(r['strata'])
    rows = []
    for origin in r['origins']:
        strata = sorted(k[2] for k in data if k[:2] == (origin, r['primary']))
        for stratum in strata:
            a, b, blend, ref = [data[origin, s, stratum] for s in
                ('full_clock_lgb255', 'full_clock_xgb10', r['primary'], r['reference'])]
            n = a['rows']
            assert all(x['rows'] == n for x in (b, blend, ref))
            if not n:
                continue
            sa, sb, sm, sr = [x['squared_log_error_sum'] for x in (a, b, blend, ref)]
            ma, mb, mm = [x['mean_signed_log_residual_prediction_minus_observed'] for x in (a, b, blend)]
            assert math.isclose(mm, (ma + mb) / 2, rel_tol=1e-9, abs_tol=1e-10)
            # sum((a-b)^2) = 2*(SSE_a+SSE_b)-4*SSE_half.
            disagreement = 2 * (sa + sb) - 4 * sm
            assert disagreement >= -1e-8 * max(1, sa, sb)
            disagreement = max(0, disagreement)
            cross = 2 * sm - (sa + sb) / 2
            va, vb = sa / n - ma * ma, sb / n - mb * mb
            assert va >= -1e-9 and vb >= -1e-9
            corr = (cross / n - ma * mb) / math.sqrt(va * vb) if va > 0 and vb > 0 else None
            assert corr is None or -1 - 1e-8 <= corr <= 1 + 1e-8
            family_term = sr - (sa + sb) / 2
            averaging_term = disagreement / 4
            assert math.isclose(family_term + averaging_term, sr - sm, rel_tol=1e-8, abs_tol=1e-6)
            rows.append(dict(origin=origin, stratum=stratum, rows=n,
                reference_rmsle=ref['rmsle'], lgb_rmsle=a['rmsle'], xgb_rmsle=b['rmsle'], blend_rmsle=blend['rmsle'],
                centered_component_residual_correlation=corr,
                rms_log_prediction_disagreement=math.sqrt(disagreement / n),
                sse_reduction_reference_to_component_mean=family_term,
                sse_reduction_component_mean_to_half_blend=averaging_term,
                sse_reduction_reference_to_half_blend=sr-sm,
                averaging_fraction_of_net_sse_gain=averaging_term/(sr-sm) if sr != sm else None,
                blend_improvement_over_better_component_pct=100*(1-blend['rmsle']/min(a['rmsle'], b['rmsle']))
                    if min(a['rmsle'], b['rmsle']) > 0 else None))
    assert sha(receipt) == expected
    output.mkdir(exist_ok=False)
    with (output/'decomposition.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = dict(status='PASS_FIXED_BLEND_AGGREGATE_DECOMPOSITION', source_receipt=str(receipt.resolve()),
        source_sha256=expected, script_sha256=sha(__file__), scorer_sha256=sha(scorer),
        stage=r['stage'], scientific_gate=r['scientific_gate'], model_fits=0,
        raw_target_reads=False, prediction_file_reads=False,
        formula='SSE_ref - SSE_half = [SSE_ref - (SSE_lgb+SSE_xgb)/2] + sum((pred_lgb-pred_xgb)^2)/4',
        limitations=[
            'Exact descriptive accounting in log-prediction space; neither term is a causal or novel mechanism attribution.',
            'The component mean is mean squared error, not mean RMSLE.',
            'Residual correlation is centered Pearson correlation, reconstructed from aggregate moments.',
            'Stratum-specific better component is a retrospective comparator, not a deployable selection rule.',
            'Overlapping strata cannot be summed; net gain fractions can exceed one or be negative.',
            'No weights, model selection, running protocol, or held-out data were changed.',
            'A single previously inspected development origin does not establish generalization or literature superiority.'
        ], headline=[x for x in rows if x['stratum'] in ('all','zero','positive','meter_0','meter_1','meter_2','meter_3')])
    (output/'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps({'status':report['status'], 'headline':report['headline']}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--receipt', required=True); p.add_argument('--sha256', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(); analyse(args.receipt, args.sha256, args.output)
