from pathlib import Path
from datetime import datetime
import json,hashlib
import numpy as np
import pandas as pd
from history_cleaning_v1 import clean_history,metadata_mask,contract,ROLES

H=Path(__file__).resolve().parent;R=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    meta=pd.DataFrame(dict(original_row_id=np.arange(7,dtype='int64')+(1<<48),
        building_id=[0,0,104,105,1099,200,201],meter=[0,0,0,0,0,0,0],site_id=[0,0,0,1,1,1,1],
        timestamp=pd.to_datetime(['2016-05-19','2016-05-20','2016-05-19','2016-05-19','2016-05-20','2016-05-21','2016-05-21'])))
    y=np.array([2.,0.,3.,4.,5.,np.nan,0.]);original=meta.copy(deep=True);native=y.copy()
    expected=np.array([False,True,False,True,False,False,True])
    rows=[]
    for role in ROLES:
        mask,receipt=clean_history(meta,y,dataset='bdg2017',cutoff='2016-06-01',role=role)
        np.testing.assert_array_equal(mask,expected);assert receipt['retained_zero_rows']==2;rows.append(receipt)
        mask,_=clean_history(meta,y,dataset='cofactor2021',cutoff='2021-01-01',role=role)
        np.testing.assert_array_equal(mask,~np.isnan(y))
    pd.testing.assert_frame_equal(meta,original);np.testing.assert_equal(y,native)
    rejected=[]
    def bad(name,frame=meta,values=y,**kwargs):
        args=dict(dataset='bdg2017',cutoff='2016-06-01',role='refit');args.update(kwargs)
        try:clean_history(frame,values,**args)
        except ValueError:rejected.append(name)
        else:raise AssertionError(name)
    bad('future_row',cutoff='2016-05-21')
    bad('unknown_role',role='score')
    bad('wrong_dataset',dataset='unknown')
    bad('misaligned_target_length',values=y[:-1])
    bad('negative_target',values=np.array([2.,0.,3.,4.,-1.,np.nan,0.]))
    bad('infinite_target',values=np.array([2.,0.,3.,4.,np.inf,np.nan,0.]))
    bad('extra_target_in_metadata',frame=meta.assign(target=y))
    f=meta.copy();f.loc[2,'site_id']=1;bad('changed_early_building_mapping',frame=f)
    f=meta.copy();f.loc[1,'original_row_id']=f.loc[0,'original_row_id'];bad('duplicate_id',frame=f)
    f=meta.copy();f.loc[1,'timestamp']=f.loc[0,'timestamp'];bad('duplicate_stream_hour',frame=f)
    bad('floating_identity_keys',frame=meta.assign(original_row_id=meta.original_row_id.astype(float)))
    bad('nonhourly_cutoff',cutoff='2016-06-01T00:30')
    # Use actual stored metadata, never the energy column, to reproduce the known
    # legacy mismatch using the proposed implementation instead of copied counts.
    audit=R/'stage4_time_series/core_fusion_review_v1/early_stopping_population_audit.json'
    prior=json.loads(audit.read_text(encoding='utf8'));actual=[];pins={str(audit):sha(audit)}
    for origin,part in [('2016-06-01','first_seed'),('2016-07-01','pilot_july'),('2016-08-01','first_seed')]:
        root=R/'stage3/forward_validation_runner/runs/run_v1'/part/origin/'prepared'
        m=json.loads((root/'manifest.json').read_text());spec=m['roles']['inner_es']['metadata'];p=root/spec['path']
        assert sha(p)==spec['sha256'];pins[str(p)]=sha(p)
        f=pd.read_parquet(p,columns=['original_row_id','building_id','meter','site_id','timestamp'])
        mask,counts=metadata_mask(f,dataset='bdg2017',cutoff=origin)
        old=next(x for x in prior['records'] if x['origin']==origin)
        assert counts['metadata_excluded_rows']==old['union_rows']
        assert counts['building1099_rows']==old['excluded_building1099_rows']
        assert counts['early_site0_electricity_rows']==old['early_site0_electricity_rows']
        actual.append(dict(origin=origin,metadata_rows=len(f),retained_metadata_rows=int(mask.sum()),**counts))
    for p in [H/'history_cleaning_v1.py',Path(__file__)]:pins[str(p)]=sha(p)
    return dict(status='PASS_COMMON_HISTORY_CLEANING_SYNTHETIC_AND_THREE_ACTUAL_METADATA_REPLAYS',
        checked_at=datetime.now().astimezone().isoformat(),contract=contract(),roles_checked=rows,
        rejected_cases=rejected,actual_metadata_replays=actual,source_pins=pins,
        real_target_values_read=False,reserved_targets_decoded=False,
        active_experiments_changed=False,final_protocol_frozen=False,
        limitation='Pure mask and metadata validation. A future runner must call it consistently before sampling and fitting; no final fit or score performed.')
if __name__=='__main__':
    r=run()
    with (H/'history_cleaning_checks_v1.json').open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    print(r['status']);print(json.dumps(r['actual_metadata_replays']))
