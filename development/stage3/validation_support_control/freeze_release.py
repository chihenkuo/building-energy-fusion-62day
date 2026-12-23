"""Freeze the checked control implementation; does not start or queue any fits."""
import argparse
import json
from pathlib import Path
import run_control as runner

HERE = Path(__file__).resolve().parent


def freeze(output):
    _,preflight,origins,pins,input_checks = runner.check_inputs()
    checks = [
        (HERE/'eligibility_checks_v1.json','PASS_VALIDATION_SUPPORT_ELIGIBILITY_SYNTHETIC_CHECKS'),
        (HERE/'estimator_checks_v2/checks.json','PASS_VALIDATION_SUPPORT_ESTIMATOR_API_DOUBLE_CHECKS'),
        (HERE/'scoring_lane_checks_v1.json','PASS_VALIDATION_SUPPORT_SCORING_AND_LANE_CHECKS')]
    # The original eligibility check uses a concise status string; its exact
    # immutable bytes have already been authenticated by the metadata preflight.
    reports = []
    for p,status in checks:
        r = runner.read(p)
        if p.name != 'eligibility_checks_v1.json': runner.core.need(r['status'] == status,'Unexpected check mode')
        runner.core.need(r['checks'] and all(x is True for x in r['checks'].values()),'Failed or absent implementation checks')
        for source,digest in r.get('source_sha256',{}).items():
            runner.core.need(runner.prep.file_sha(source) == digest,'Check report is stale: '+source)
            pins[source] = digest
        pins[str(p)] = runner.prep.file_sha(p)
        reports.append({'path':str(p),'sha256':pins[str(p)],'status':r['status'],'checks':len(r['checks'])})
    for name in ('estimator.py','run_control.py','score_control.py','eligibility.py','check_estimator.py',
                 'check_scoring_and_lane.py','freeze_release.py','continue_control.ps1','protocol_v1.json'):
        p = HERE/name; pins[str(p)] = runner.prep.file_sha(p)
    metric_path = HERE.parent/'forward_validation_scoring/score_forward.py'
    runner.core.need(runner.prep.file_sha(metric_path) == 'b25b098f1421a52561e9c8602eb527d1f36e644aeea0175e51fd12d4e177439e','Changed independent metric helper')
    pins[str(metric_path)] = runner.prep.file_sha(metric_path)
    runner.prep.verify_pins(pins,[Path(p) for p in pins])
    release = {'status':'FROZEN_VALIDATION_SUPPORT_CONTROL_RELEASE','source_sha256':pins,
        'maximum_real_fits':24,'outer_scoring_after_all_predictions':True,'final_test_authorized':False,
        'input_checks':input_checks,'check_reports':reports,'eligibility_rosters':preflight['rosters'],
        'origins':origins,'real_model_fits_started_by_release':0,'queued_by_release':False,
        'predecessor_required':'COMPLETE_FIXED_DEVELOPMENT_CONTROLS and no live fitting workers/supervisors',
        'real_backend_boundary':'API-double checks only for this adapter; real backend integration will first occur in the declared fits. Any failure stops without automatic restart.',
        'interpretation':'Exploratory conventional validation-policy ablation. No automatic candidate promotion or novelty claim.'}
    runner.est.dump(output,release)
    return {'status':release['status'],'release':str(output),'sha256':runner.prep.file_sha(output),
            'checks':sum(x['checks'] for x in reports),'real_model_fits':0,'queued':False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output',required=True)
    print(json.dumps(freeze(Path(p.parse_args().output).resolve())))
