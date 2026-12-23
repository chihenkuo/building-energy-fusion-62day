"""Finalize review evidence from source and metadata/test receipts only."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
EXP=HERE.parent/'cutoff_history_experiment'
PREP=HERE.parent/'cutoff_history_preparation/run_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    result=HERE/'independent_review.json';assert not result.exists()
    feature=read(HERE/'feature_oracle_result.json')
    runner=read(HERE/'runner_synthetic_result.json')
    metadata=read(EXP/'metadata_preflight_v2/metadata_preflight.json')
    cfg=read(EXP/'runner_config.json');pm=read(PREP/'manifest.json');support=read(PREP/'support_summary.json')
    assert feature['status']=='passed' and all(feature['checks'].values())
    assert runner['status']=='passed_synthetic_only' and all(runner['checks'].values())
    for receipt in [feature,runner]:
        for path,digest in receipt['source_sha256'].items():assert sha(Path(path))==digest,path
    assert metadata['status']=='PASS_METADATA_ONLY_NOT_ADMITTED'
    assert metadata['script_sha256']==sha(EXP/'run_history_experiment.py')
    assert metadata['config_sha256']==sha(EXP/'runner_config.json')
    assert metadata['immutable_preparation_manifest_sha256']==sha(PREP/'manifest.json')
    assert metadata['train_rows']==pm['train_rows']==9543337
    assert metadata['dev_rows']==pm['dev_rows']==3460272 and metadata['early_rows']==300000
    assert metadata['target_columns_decoded']==[] and metadata['base_models_fitted']==0
    assert metadata['real_snapshots_generated'] is False and metadata['actual_history_feature_matrix_checked'] is False
    assert cfg['expected_feature_counts']=={'cutoff_direct':39,'cutoff_level':50,'cutoff_state':56}
    assert cfg['parameters']['metric']=='None' and cfg['parameters']['n_jobs']==2 and cfg['early_stopping_rounds']==60
    for field,total in [('train_rows',9543337),('dev_rows',3460272),('early_rows',300000)]:
        assert sum(m[field] for m in metadata['by_meter'].values())==total
    for part in ['train','dev']:
        assert sum(m[f'empty_history_{part}_rows'] for m in metadata['by_meter'].values())==support[part]['actual_pair_history_empty_rows']
    paths=[HERE/'independent_review.md',Path(__file__),HERE/'feature_oracle_result.json',HERE/'runner_synthetic_result.json',
        EXP/'history_features.py',EXP/'run_history_experiment.py',EXP/'runner_config.json',EXP/'proposed_protocol.json',
        EXP/'synthetic_history_checks.py',EXP/'synthetic_history_checks.json',EXP/'history_feature_synthetic_freeze.json',
        EXP/'metadata_preflight_v2/metadata_preflight.json',EXP/'metadata_preflight_v2/admission_requirements.json',
        PREP/'manifest.json',PREP/'support_summary.json']
    payload=dict(status='PASS_SOURCE_SYNTHETIC_METADATA_ACTUAL_FEATURE_PREFLIGHT_PENDING',
        blocking_source_findings=[],fits_admitted_by_this_review=False,actual_feature_generation_executed=False,
        production_energy_target_or_prediction_files_read_in_this_review=[],
        actual_feature_gate='Requires root authorization, completed actual feature receipt, immutable matrix/ID/source parity before each fit.',
        feature_counts=cfg['expected_feature_counts'],metadata_rows={'train':9543337,'dev':3460272,'early':300000},
        source_sha256={str(p.resolve()):sha(p) for p in paths},
        remaining_analysis='Macro, month, horizon and history-support scoring required before any promotion.',
        interpretation='Descriptive state evidence and standard cutoff-frozen feature engineering do not establish novelty or model improvement.')
    result.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':payload['status'],'review_json_sha256':sha(result),'review_md_sha256':sha(HERE/'independent_review.md')}))
if __name__=='__main__':main()
