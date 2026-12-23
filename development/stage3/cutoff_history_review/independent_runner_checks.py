"""Small synthetic runner/schema/alignment/authorization tests; no cache access."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import hashlib,importlib.util,json,sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
FOLDER=HERE.parent/'cutoff_history_experiment'
RUNNER=FOLDER/'run_history_experiment.py'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2),encoding='utf-8')
def reject(fn,types,*args):
    try:fn(*args)
    except types:return True
    raise AssertionError('Expected rejection did not occur')

def main():
    out=HERE/'runner_synthetic_result.json';assert not out.exists()
    before=sha(RUNNER)
    sys.path.insert(0,str(FOLDER))
    spec=importlib.util.spec_from_file_location('independent_history_runner',RUNNER)
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    cfg=json.loads((FOLDER/'runner_config.json').read_text(encoding='utf-8'))
    build,attach=runner.history_api(cfg)
    # The only file read by features is non-target building_metadata.csv for category vocabulary.
    # Any accidental parquet access in the tests is prohibited.
    old_parquet=pd.read_parquet
    def deny_parquet(*args,**kwargs):raise AssertionError('Synthetic runner test attempted cache I/O')
    pd.read_parquet=deny_parquet
    rows=[]
    for m in range(4):
        for j,t in enumerate(['2016-06-30 22:00','2016-06-30 23:00']):
            rows.append(dict(original_row_id=100+2*m+j,building_id=10+m,meter=m,site_id=0,
                timestamp=pd.Timestamp(t),meter_reading=float(m+j)))
    history=pd.DataFrame(rows)
    roster=history[['building_id','meter']].drop_duplicates()
    origins={i:f'2016-{i+1:02d}-01' for i in range(7)}
    snapshots=build(history,roster,origins)
    future=[]
    for j in range(8):
        m=j%4
        future.append(dict(original_row_id=700+j,building_id=10+m,meter=m,site_id=0,
            timestamp=pd.Timestamp('2016-07-01') if j<4 else pd.Timestamp('2016-08-31 23:00'),
            meter_reading=float(j+1),primary_use='Office',square_feet=1000.,year_built=1980.,floor_count=2.,
            air_temperature=25.,cloud_coverage=np.nan,dew_temperature=15.,precip_depth_1_hr=0.,
            sea_level_pressure=1000.,wind_direction=180.,wind_speed=2.))
    frame=pd.DataFrame(future,index=[11,3,20,6,8,22,0,1])
    origin=np.full(8,6,dtype=np.int8);horizon=np.array([0]*4+[1487]*4,dtype=np.int16)
    matrices={}
    for family in cfg['arms']:
        x,e=runner.make_matrix(frame,origin,horizon,snapshots,family,cfg,attach)
        assert len(x.columns)==cfg['expected_feature_counts'][family]
        assert x.index.equals(frame.index)
        matrices[family]=x
        poisoned=frame.copy();poisoned['meter_reading']=[np.nan,-1,np.inf,-np.inf,1e30,0,99,1]
        xx,ee=runner.make_matrix(poisoned,origin,horizon,snapshots,family,cfg,attach)
        pd.testing.assert_frame_equal(x,xx);pd.testing.assert_frame_equal(e,ee)
    pd.testing.assert_frame_equal(matrices['cutoff_direct'],matrices['cutoff_state'].iloc[:,:39])
    pd.testing.assert_frame_equal(matrices['cutoff_level'],matrices['cutoff_state'].iloc[:,:50])
    history_columns=cfg['level_columns']+cfg['state_columns']
    for m in range(4):
        np.testing.assert_allclose(matrices['cutoff_state'].iloc[m][history_columns].to_numpy(dtype=float),
            matrices['cutoff_state'].iloc[m+4][history_columns].to_numpy(dtype=float),rtol=0,atol=0,equal_nan=True)
    row_ids=frame.original_row_id.to_numpy()
    early_ids=row_ids[[7,0,5,2]]
    early=pd.Index(row_ids).get_indexer(early_ids)
    synthetic_targets=np.arange(8,dtype=float)+.1
    for m in range(4):
        vi=np.flatnonzero(frame.meter.to_numpy()==m)
        eg=early[frame.meter.to_numpy()[early]==m]
        el=np.searchsorted(vi,eg)
        assert np.array_equal(vi[el],eg)
        assert np.array_equal(frame.iloc[vi].iloc[el].original_row_id.to_numpy(),row_ids[eg])
        assert np.array_equal(synthetic_targets[vi][el],synthetic_targets[eg])
        for family in cfg['arms']:
            x,_=runner.make_matrix(frame.iloc[vi],origin[vi],horizon[vi],snapshots,family,cfg,attach)
            pd.testing.assert_frame_equal(x,matrices[family].iloc[vi])
            pd.testing.assert_frame_equal(x.iloc[el],matrices[family].iloc[eg])
    # CLI denial must occur before creating any directory or loading a cache.
    old_argv=sys.argv;old_new=runner.new_directory
    def deny_directory(*args):raise AssertionError('Unauthorized CLI reached directory creation')
    runner.new_directory=deny_directory
    for flags in [['--prepare-snapshots'],['--family','cutoff_direct','--snapshots-tag','never'],
                  ['--family','cutoff_level','--snapshots-tag','never'],['--family','cutoff_state','--snapshots-tag','never']]:
        sys.argv=[str(RUNNER),*flags,'--tag','independent_unauthorized_test']
        reject(runner.main,PermissionError)
    sys.argv=old_argv;runner.new_directory=old_new
    # Isolated admission fixtures do not create an admission for the real experiment.
    fixture=HERE/'synthetic_admission_fixtures';fixture.mkdir()
    marker=fixture/'synthetic_source.txt';marker.write_text('synthetic fixture only',encoding='utf-8')
    receipt=fixture/'receipt.json';admission=fixture/'admission.json'
    rr=dict(status='passed_synthetic_only',production_data_files_read=[],base_models_fitted=0,
        real_target_feature_generation=False,checks={'oracle':True},source_sha256={marker.name:sha(marker)})
    dump(receipt,rr)
    aa=dict(status=cfg['admission_status_required'],allowed_families=cfg['arms'],
        source_sha256={str(marker.resolve()):sha(marker)},synthetic_test_receipt=str(receipt.resolve()),
        synthetic_test_receipt_sha256=sha(receipt),synthetic_tests_passed=True,metadata_preflight_reviewed=True,
        state_evidence_and_prior_art_reviewed=True,test_source_sha256={str(marker.resolve()):sha(marker)})
    dump(admission,aa)
    old_sources=runner.source_paths;runner.source_paths=lambda:[marker]
    runner.admission_check(admission,cfg,'cutoff_state')
    marker.write_text('changed fixture',encoding='utf-8');reject(runner.admission_check,AssertionError,admission,cfg)
    marker.write_text('synthetic fixture only',encoding='utf-8')
    rr['checks']['oracle']=False;dump(receipt,rr);aa['synthetic_test_receipt_sha256']=sha(receipt);dump(admission,aa)
    reject(runner.admission_check,AssertionError,admission,cfg)
    rr['checks']['oracle']=True;rr['production_data_files_read']=['forbidden.csv'];dump(receipt,rr)
    aa['synthetic_test_receipt_sha256']=sha(receipt);dump(admission,aa)
    reject(runner.admission_check,AssertionError,admission,cfg)
    runner.source_paths=old_sources;pd.read_parquet=old_parquet
    assert sha(RUNNER)==before,'Runner changed during test'
    result=dict(status='passed_synthetic_only',production_energy_files_read=[],base_models_fitted=0,
        non_target_metadata_read='building_metadata.csv (native categorical vocabulary only)',
        source_sha256={str(p):sha(p) for p in [RUNNER,FOLDER/'runner_config.json',FOLDER/'history_features.py',Path(__file__)]},
        checks=dict(actual_39_50_56_synthetic_matrices=True,independent_arm_prefix_equality=True,
            future_target_poison_ignored=True,july1_history_identical_for_july_and_august=True,
            nonmonotonic_index_preserved=True,per_meter_and_unsorted_early_ids_matrix_label_alignment=True,
            unauthorized_cli_before_directory_or_cache=True,admission_correct_fixture_accepted=True,
            changed_source_false_synthetic_check_and_production_read_receipt_rejected=True))
    dump(out,result)
    print(json.dumps({'status':result['status'],'runner_sha256':before,'checks':len(result['checks'])}))

if __name__=='__main__':main()
