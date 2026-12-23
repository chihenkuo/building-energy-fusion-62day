"""Freeze the descriptive pipeline after synthetic checks; no real targets."""
from pathlib import Path
from datetime import datetime
import hashlib,json
H=Path(__file__).resolve().parent


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def main():
    checks=['postscore_energy_diagnostics_checks_v1.json','postscore_energy_runner_checks_v1.json']
    for name in checks:
        q=read(H/name);assert q['status'].startswith('PASS_') and q['model_fits']==0
        assert all(sha(p)==d for p,d in q['pins'].items())
    commitment=read(H/'primary_method_commitment_v1.json')
    assert sha(H/'primary_method_commitment_v1.json')=='a594f65b2c9f915fab13932e209c84abecc29cf8b4ff8904769c53e9cde58399'
    assert commitment['candidate']=='half_hurdle_equal4'
    import final_score_runner_v2 as scorer
    files=['postscore_energy_diagnostics_v1.py','postscore_energy_runner_v1.py',
           'check_postscore_energy_diagnostics_v1.py','check_postscore_energy_runner_v1.py',
           'freeze_postscore_energy_diagnostics_v1.py','primary_method_commitment_v1.json']+checks+scorer.MODULES
    policy=dict(status='FROZEN_DESCRIPTIVE_DIAGNOSTICS_BEFORE_INDEPENDENT_SCORING',
        created_at=datetime.now().astimezone().isoformat(),primary_method_commitment=str((H/'primary_method_commitment_v1.json').resolve()),
        pins={str((H/n).resolve()):sha(H/n) for n in files},
        application_metrics=['hourly_native_mae_rmse_bias','complete24hour_daily_total_mae_rmse_bias',
                             'complete24hour_daily_max_interval_mae_rmse_bias'],
        model_roster=commitment['models'],separate_native_units_by_meter=True,
        missing_day_policy='Only exactly24observed targets; all incomplete days and all-missing streams retained in coverage.',
        forecast_policy='Inverse fixed log predictions; no new calibration, correction, model or weighting.',
        statistical_policy='Descriptive secondary diagnostics; no new significance tests.',
        source_access_gate='Complete final_score_runner_v2 report and all48 primary forecasts must be authenticated and reverified before any diagnostic target reading.',
        scope='Prepared and synthetically verified, not executed on real independent outcomes. Existing permitted earlier-year/history reads are not undone; this is not preregistration.',
        independent_accuracy_computed=False,real_diagnostics_complete=False,model_selection_performed=False)
    path=H/'postscore_energy_diagnostics_release_v1.json'
    with path.open('x',encoding='utf8') as f:json.dump(policy,f,indent=2,ensure_ascii=False,allow_nan=False)
    print('FROZEN_DESCRIPTIVE_ENERGY_PIPELINE',sha(path),flush=True)


if __name__=='__main__':main()
