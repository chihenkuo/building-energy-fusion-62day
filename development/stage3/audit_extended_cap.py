"""Independent metrics and paired diagnostics for the two completed cap controls."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
OLD=HERE/'full_data_v1'
FAMILIES=['full_meter_lgb_native','full_meter_lgb_standard_clock_context']
META=['original_row_id','building_id','meter','site_id','timestamp']
BOOTSTRAP_SHA='7be287356d5ef20ca78c89b53d7a9c481971a5f5c5dbe2c78b736b59380b2e10'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-tag',required=True)
    parser.add_argument('--tag',required=True)
    args=parser.parse_args()
    assert all(Path(s).name==s and s not in ('.','..') for s in (args.run_tag,args.tag))
    run=HERE/'extended_cap_control'/args.run_tag
    dest=HERE/'extended_cap_audits'/args.tag
    assert not dest.exists(), 'Preserve prior audit'
    m=read(run/'manifest.json')
    assert m['status']=='completed' and len(m['completed_refits'])==2, 'Wait for both complete families'
    oldm=read(OLD/'manifest.json')
    assert oldm['status']=='completed'
    assert sha(run/'dev_predictions.parquet')==m['predictions_sha256']
    assert sha(OLD/'dev_predictions.parquet')==oldm['predictions_sha256']
    frozen=read(run/'freeze_before_fit.json')
    assert frozen==m['source_sha256'], 'Run manifest and pre-fit freeze disagree'
    for p,s in frozen.items(): assert sha(p)==s,p
    audit_inputs={str(run/'manifest.json'):sha(run/'manifest.json'),
                  str(run/'dev_predictions.parquet'):sha(run/'dev_predictions.parquet'),
                  str(OLD/'dev_predictions.parquet'):sha(OLD/'dev_predictions.parquet'),
                  str(RESEARCH/'data_cache/dev_month07_08.parquet'):sha(RESEARCH/'data_cache/dev_month07_08.parquet'),
                  str(Path(__file__).resolve()):sha(Path(__file__))}
    for p in [run/'freeze_before_fit.json',run/'results.json',run/'meter_results.json',
              *run.glob('*.npy'),*run.glob('*_meter1.txt'),*run.glob('*_meter1_predictions.parquet'),
              *[p for p in (run/'reused').iterdir() if p.is_file()]]:
        audit_inputs[str(p)]=sha(p)
    raw=pd.read_parquet(RESEARCH/'data_cache/dev_month07_08.parquet',columns=META+['meter_reading'])
    new=pd.read_parquet(run/'dev_predictions.parquet')
    old=pd.read_parquet(OLD/'dev_predictions.parquet')
    assert len(raw)==3460272 and raw.original_row_id.is_unique
    assert raw.timestamp.min()==pd.Timestamp('2016-07-01')
    assert raw.timestamp.max()==pd.Timestamp('2016-08-31 23:00')
    y=np.log1p(raw.meter_reading.to_numpy(dtype='float32')).astype('float64')
    for frame in (new,old):
        for col in META: np.testing.assert_array_equal(frame[col],raw[col])
        np.testing.assert_array_equal(frame.target_log,y)
    np.testing.assert_array_equal(np.load(run/'train_row_ids.npy'),np.load(HERE/'preparation/full_clean_train_row_ids.npy'))
    early=np.load(run/'early_stop_row_ids.npy')
    np.testing.assert_array_equal(early,np.load(RESEARCH/'experiments/meter_models_v1/early_stop_row_ids.npy'))
    assert len(early)==300000
    es=raw.original_row_id.isin(early).to_numpy()
    assert es.sum()==300000
    meters=raw.meter.to_numpy()
    key=(raw.building_id.astype('int64')*4+raw.meter.astype('int64')).to_numpy()
    idx1=np.flatnonzero(meters==1)
    results=read(run/'results.json')
    details=read(run/'meter_results.json')
    assert len(results)==len(details)==2
    squared={}
    model_rows=[]
    strata={'all':np.ones(len(raw),dtype=bool),'non_early_development':~es,
            'early_development':es,'recorded_zero':y==0,'recorded_positive':y>0,
            'july':raw.timestamp.dt.month.eq(7).to_numpy(),'august':raw.timestamp.dt.month.eq(8).to_numpy()}
    strata.update({f'meter_{meter}':meters==meter for meter in range(4)})
    for family in FAMILIES:
        name=family+'_cap9999'
        result=next(r for r in results if r['model']==name)
        detail=next(r for r in details if r['family']==name)
        assert sha(run/f'{name}_meter1.txt')==detail['model_sha256']
        part=pd.read_parquet(run/f'{name}_meter1_predictions.parquet')
        for col in META: np.testing.assert_array_equal(part[col],raw.iloc[idx1][col])
        np.testing.assert_array_equal(part.target_log,y[idx1])
        reconstructed=np.maximum(part.raw_prediction.to_numpy(dtype='float64'),0).astype('float32')
        np.testing.assert_array_equal(part[name],reconstructed)
        np.testing.assert_array_equal(new[name].to_numpy()[idx1],reconstructed)
        np.testing.assert_array_equal(new[name].to_numpy()[meters!=1],old[family].to_numpy()[meters!=1])
        for meter in (0,2,3):
            for suffix in ('.txt','_predictions.parquet'):
                filename=f'{family}_meter{meter}{suffix}'
                assert sha(run/'reused'/filename)==sha(OLD/filename)
        assert detail['first800_tree_structures_exact']
        assert detail['first800_raw_prediction_max_abs_difference']<=1e-10
        # Independent saved-output arithmetic; prefix tree equality is the runner's checked claim.
        assert detail['evaluated_rounds']>=detail['best_iteration']>=800
        for label,frame in ((family,old),(name,new)):
            p=frame[label].to_numpy(dtype='float64')
            assert np.isfinite(p).all() and (p>=0).all()
            sq=(p-y)**2
            squared[label]=sq
            rmsle=float(np.sqrt(sq.mean()))
            macro=float(np.sqrt(pd.DataFrame({'key':key,'sq':sq}).groupby('key').sq.mean()).mean())
            row={'model':label,'rmsle':rmsle,'macro_building_meter_rmsle':macro,
                 'strata':{s:{'n':int(mask.sum()),'rmsle':float(np.sqrt(sq[mask].mean())),
                              'sse':float(sq[mask].sum())} for s,mask in strata.items()}}
            model_rows.append(row)
            if label==name:
                assert abs(rmsle-result['rmsle'])<1e-12
                # The cap runner's inherited metrics do not save a macro score.
                # The macro above is independently derived here, not a saved-field validation.
                if 'macro_building_meter_rmsle' in result:
                    assert abs(macro-result['macro_building_meter_rmsle'])<1e-12
                for meter in range(4):
                    assert abs(row['strata'][f'meter_{meter}']['rmsle']-result['by_meter'][str(meter)])<1e-12
    bootstrap_path=RESEARCH/'stage2/audit_development.py'
    bootstrap_sha=sha(bootstrap_path)
    assert bootstrap_sha==BOOTSTRAP_SHA, 'Previously reviewed bootstrap source changed'
    sys.path.insert(0,str(bootstrap_path.parent))
    from audit_development import bootstrap_groups
    comparisons=[]
    for ref,candidate in [(f,f+'_cap9999') for f in FAMILIES]+[(FAMILIES[0]+'_cap9999',FAMILIES[1]+'_cap9999')]:
        b,c=squared[ref],squared[candidate]
        comparisons.append({'reference':ref,'candidate':candidate,
            'relative_rmsle_improvement_pct':100*(1-np.sqrt(c.mean()/b.mean())),
            'building_cluster_bootstrap':bootstrap_groups(raw.building_id.to_numpy(),b,c),
            'site_cluster_bootstrap':bootstrap_groups(raw.site_id.to_numpy(),b,c)})
    assert sha(bootstrap_path)==bootstrap_sha
    for p,s in frozen.items(): assert sha(p)==s,p
    for p,s in audit_inputs.items(): assert sha(p)==s,p
    report={'status':'PASS_COMPLETED_OUTPUT_ARITHMETIC_AUDIT',
            'scope':'Reused development, one seed. Selection-unadjusted descriptive intervals; no new test, novelty or SOTA inference.',
            'checks':{'all_raw_ids_metadata_native_targets':True,'all_finite_nonnegative_predictions':True,
                      'meter1_raw_clipping_and_pooled_partition':True,'six_old_models_and_prediction_files_byte_identical':True,
                      'pooled_and_meter_saved_metrics_independently_recomputed':True,
                      'macro_independently_computed_not_saved_by_runner':True,'frozen_sources_unchanged':True},
            'model_replay_scope':'This audit independently checks saved arithmetic and bytes. Old800 replay and new first800 tree equality were executed by the reviewed training runner; not repeated here.',
            'models':model_rows,'comparisons':comparisons,'new_meter_details':details,
            'audit_input_sha256':audit_inputs,'bootstrap_source_sha256':bootstrap_sha}
    dest.mkdir(parents=True)
    dump(dest/'audit.json',report)
    pd.DataFrame([{k:v for k,v in row.items() if k!='strata'} for row in model_rows]).to_csv(dest/'metrics.csv',index=False)
    print(json.dumps({'status':report['status'],'out':str(dest),'models':[{k:v for k,v in r.items() if k!='strata'} for r in model_rows]},indent=2))

if __name__=='__main__': main()
