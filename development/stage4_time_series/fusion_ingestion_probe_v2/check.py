"""Exercise frozen readers on one complete real inner case without any labels."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)
HERE=Path(__file__).resolve().parent;TS=HERE.parent;PARENT=TS/'learned_hybrid_v3'
sys.path[:0]=[str(PARENT),str(TS),str(TS/'hurdle_gate_v1')]
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    outer=sys.argv[1];offset=int(sys.argv[2])
    dest=HERE/f'main_{outer}_prior{offset}d';dest.mkdir(exist_ok=False)
    source_pins={str(Path(__file__)):sha(Path(__file__))}
    releases=[PARENT/'gate_release_v1.json',TS/'hurdle_gate_v1/release.json']
    for path in releases:
        r=read(path);source_pins[str(path)]=sha(path)
        for name in ['run_gate.py','gate.py','pipeline.py']:
            candidates=[Path(p) for p in r['pins'] if Path(p).name==name]
            for f in candidates:
                assert sha(f)==r['pins'][str(f)],str(f)
                source_pins[str(f)]=sha(f)
    parent=module('probe_parent',PARENT/'run_gate.py')
    hurdle=module('probe_hurdle',TS/'hurdle_gate_v1/pipeline.py')
    cases=read(PARENT/'preparation_completion_v1.json')['cases']
    case=next(c for c in cases if (c['dataset'],c['outer_origin'],c['offset_days'])==('main',outer,offset))
    panel=Path(case['panel']);prefix=f'main_{outer}_prior{offset}d'
    assert sha(panel/'manifest.json')==case['panel_manifest_sha256']
    source_pins[str(panel/'manifest.json')]=case['panel_manifest_sha256']
    artifact_pins=read(panel/'manifest.json')['artifact_pins']
    arrays={Path(case['history_path']).resolve(),(panel/'past_log.npy').resolve(),(panel/'past_mask.npy').resolve()}
    parquets={(panel/'catalog.parquet').resolve()}
    for p in arrays|parquets:
        expected=case['history_sha256'] if p.name=='history_forecasts.npz' else artifact_pins[str(p)]
        assert sha(p)==expected;source_pins[str(p)]=expected
    inventory=[];hurdle_dirs=[]
    for meter in range(4):
        folders=[(PARENT/'tree_runs'/f'{prefix}_meter{meter}','predictions.parquet')]
        folders += [(TS/'learned_hybrid_v1/foundation_runs'/f'{prefix}_{family}_meter{meter}','predictions_with_fallback_required.parquet') for family in ['Chronos2','TimesFM3']]
        hd=TS/'nested_hurdle_v1/runs'/f'{prefix}_meter{meter}';hurdle_dirs.append(hd)
        folders.append((hd,'predictions.parquet'))
        for folder,filename in folders:
            rp=folder/'result.json';receipt=read(rp)
            assert receipt['outer_targets_read'] is False and receipt['meter']==meter
            if 'family' in receipt:
                assert pd.Timestamp(receipt['origin'])==pd.Timestamp(case['inner_origin']) and receipt['final_test_read'] is False
                raw=folder/'result_worker_original.json';assert sha(raw)==receipt['original_worker_receipt_sha256']
                source_pins[str(raw)]=sha(raw)
            else:
                assert all(receipt['case'][k]==case[k] for k in ['dataset','outer_origin','offset_days'])
            source_pins[str(rp)]=sha(rp)
            p=folder/filename;assert sha(p)==receipt['prediction_sha256']
            source_pins[str(p)]=sha(p);parquets.add(p.resolve())
            if folder==hd:
                assert receipt['calibration_targets_read'] is False
                c=folder/'components.parquet';assert sha(c)==receipt['component_sha256']
                source_pins[str(c)]=sha(c);parquets.add(c.resolve())
            inventory.append(str(rp))
    assert len(inventory)==16
    real_load=np.load;real_parquet=pd.read_parquet;accesses=[]
    def guarded_load(path,*args,**kwargs):
        p=Path(path).resolve();assert p in arrays,'Unapproved array read: '+str(p)
        accesses.append(str(p));return real_load(path,*args,**kwargs)
    def guarded_parquet(path,*args,**kwargs):
        p=Path(path).resolve();assert p in parquets,'Unapproved parquet read: '+str(p)
        accesses.append(str(p));return real_parquet(path,*args,**kwargs)
    np.load=guarded_load;pd.read_parquet=guarded_parquet
    try:
        p,cat=parent.inner_experts(case)
        assert p.shape==(case['future_grid_rows'],4)
        eligible=np.repeat(cat.sequence_eligible.to_numpy(),1488)
        np.testing.assert_array_equal(p[~eligible],np.repeat(p[~eligible,:1],4,axis=1))
        pred=pd.concat([pd.read_parquet(d/'predictions.parquet') for d in hurdle_dirs]).sort_values('original_row_id').reset_index(drop=True)
        components=pd.concat([pd.read_parquet(d/'components.parquet') for d in hurdle_dirs]).sort_values('original_row_id').reset_index(drop=True)
        np.testing.assert_array_equal(pred.original_row_id,np.arange(len(p)))
        np.testing.assert_array_equal(components.original_row_id,pred.original_row_id)
        q,head=hurdle.head_summary(components,[20261009])
        np.testing.assert_array_equal(q,pred.prediction_log)
        selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
        state=parent.history_state(np.load(panel/'past_log.npy',mmap_mode='r')[selected,-672:],np.load(panel/'past_mask.npy',mmap_mode='r')[selected,-672:])
        rng=np.random.default_rng(20261010);loc=rng.integers(0,len(selected),8192);hours=rng.integers(0,1488,8192)
        indices=selected[loc]*1488+hours
        x4,n4=parent.features(state,loc,hours,p[indices])
        x5,n5=parent.features(state,loc,hours,np.column_stack([p[indices],q[indices]]))
        assert x4.shape==(8192,12) and x5.shape==(8192,13)
        assert np.isfinite(x4).all() and np.isfinite(x5).all() and np.isfinite(head).all()
        assert set(n4).issubset(n5)
        for i,name in enumerate(n4):np.testing.assert_array_equal(x4[:,i],x5[:,n5.index(name)])
    finally:
        np.load=real_load;pd.read_parquet=real_parquet
    for path,digest in source_pins.items():assert sha(Path(path))==digest,'Input changed during probe'
    result=dict(status='PASS_ONE_REAL_INNER_CASE_FOUR_EXPERT_INGESTION_HURDLE_REPLAY_AND_SHARED_FEATURES',
        case={k:case[k] for k in ['dataset','outer_origin','inner_origin','offset_days']},
        actual_completed_receipts=len(inventory),dense_forecast_rows=len(p),eligible_rows=int(eligible.sum()),fallback_rows=int((~eligible).sum()),
        sampled_feature_rows=8192,four_expert_features=n4,five_expert_features=n5,
        all_hurdle_rows_exactly_replayed=True,all_shared_feature_values_exactly_equal=True,
        allowed_reads=sorted(set(accesses)),source_pins=source_pins,
        calibration_targets_read=False,outer_targets_read=False,models_fitted=0,
        limitation='Only this completed main historical case is tested. Full inventory authentication and real gate fitting remain pending; no accuracy or external-case validation is inferred.')
    (dest/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['allowed_reads','source_pins','four_expert_features','five_expert_features']},ensure_ascii=False))
if __name__=='__main__':main()
