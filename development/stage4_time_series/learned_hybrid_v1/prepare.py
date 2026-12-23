"""Nested historical forecast panels. Outer targets are never opened.

Calibration outcomes are private sibling files, not part of model panels.
Every panel uses the full metadata grid, independently of future availability.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,argparse,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *
from history_baselines_v1 import predict_history
import pyarrow as pa

ORIGINS={'main':['2016-06-01','2016-07-01','2016-08-01'],
         'external':['2019-01-01','2019-04-01','2019-07-01','2019-10-01']}
OFFSETS=[90,62]

def bounds(start,outer,offset):
    start,outer=pd.Timestamp(start),pd.Timestamp(outer)
    need(offset in OFFSETS,'Unbound historical offset')
    inner=outer-pd.Timedelta(days=offset);end=inner+pd.Timedelta(hours=HORIZON)
    t=int((inner-start)/pd.Timedelta(hours=1))
    need(t>=CONTEXT+28*24,'Too little pre-fold history for tree fit and inner stopping')
    need(inner<end<=outer,'Calibration label reaches outer horizon')
    return inner,end,t

def checks():
    for ds,origins in ORIGINS.items():
        for outer in origins:
            for offset in OFFSETS:
                inner,end,t=bounds('2016-01-01' if ds=='main' else '2018-07-01',outer,offset)
                assert inner+pd.Timedelta(hours=1488)==end and end<=pd.Timestamp(outer)
    # Prefix copying does not admit future sentinel values.
    a=np.zeros((2,6000));a[:,3000:]=999
    assert np.max(a[:,:3000].copy())==0
    return {'status':'PASS14_TEMPORAL_BOUNDARIES_AND_PREFIX_SENTINEL','outer_targets_read':False}

def freeze():
    pins={str(p):sha(p) for p in [Path(__file__),HERE/'panel.py',HERE/'history_baselines_v1.py']}
    for ds,origins in ORIGINS.items():
        for outer in origins:
            path=HERE/('prepared_main' if ds=='main' else 'external_v1/prepared')/outer/'manifest.json'
            pins[str(path)]=sha(path);pins.update(read(path)['artifact_pins'])
    write(ROOT/'preparation_checks.json',checks());verify(pins)
    write(ROOT/'preparation_release_v1.json',{'status':'FROZEN_NESTED_HISTORICAL_PANEL_PREPARATION','origins':ORIGINS,
      'offset_days':OFFSETS,'horizon_hours':1488,'context_hours':672,'pins':pins,
      'created_at':datetime.datetime.now().astimezone().isoformat(),
      'purpose':'Generate genuinely pre-origin base forecasts for learning convex and conditional mixture weights. No gate score or fit is implied by preparation.',
      'boundary':'Each inner expert must train/select rounds strictly before its own inner origin. Calibration outcomes end on or before outer origin. Outer expert forecasts remain existing full-refit predictions.',
      'future_grid':'Full catalog x 1488 hours with synthetic per-fold row IDs, independent of target mask. Catalog is the declared project stream universe.',
      'private_outcomes':'Sibling calibration_targets.npz is excluded from foundation worker manifest. Missing and excluded readings have mask=false, never treated as zero.',
      'scope_caveats':['Two historical windows overlap by34days. They are not independent replications; gate sampling must balance origin and stream rather than claiming extra independent observations.',
       'ASHRAE calibration inherits the fixed historical cleaning mask. It cannot train gates on the excluded early site0 electricity readings.',
       'Foundation covariates retain the parent observed-weather-conditional setting; operational-weather control is a separate experiment.',
       'This is retrospective model development, not independent confirmation.'],
      'final_test_read':False})
    print('FROZEN',sha(ROOT/'preparation_release_v1.json'),flush=True)

def prepare(digest):
    need(sha(ROOT/'preparation_release_v1.json')==digest,'Changed release');r=read(ROOT/'preparation_release_v1.json');verify(r['pins'])
    dest=ROOT/'prepared';dest.mkdir(exist_ok=False);receipts=[]
    for ds,origins in ORIGINS.items():
        for outer in origins:
            parent=HERE/('prepared_main' if ds=='main' else 'external_v1/prepared')/outer
            m=read(parent/'manifest.json');catalog=pd.read_parquet(parent/'catalog.parquet')
            np.testing.assert_array_equal(catalog.series_index,np.arange(len(catalog)))
            y=np.load(parent/'past_log.npy',mmap_mode='r');mask=np.load(parent/'past_mask.npy',mmap_mode='r')
            ids=np.load(parent/'past_row_ids.npy',mmap_mode='r');exog=np.load(parent/'calendar_weather.npy',mmap_mode='r')
            for offset in OFFSETS:
                inner,end,t=bounds(m['history_start'],outer,offset)
                label=f'{outer}_prior{offset}d';case=dest/ds/label;panel=case/'panel';panel.mkdir(parents=True,exist_ok=False)
                need(t+HORIZON<=y.shape[1],'Calibration outcomes cross parent history')
                cat=catalog.copy();count=mask[:,t-CONTEXT:t].sum(1)
                cat['observed_hours_in_last28days']=count;cat['observed_hours_total']=mask[:,:t].sum(1);cat['sequence_eligible']=count>=168
                for name,a in [('past_log',y[:,:t]),('past_mask',mask[:,:t]),('past_row_ids',ids[:,:t]),('calendar_weather',exog[:,:t+HORIZON])]:np.save(panel/(name+'.npy'),a,allow_pickle=False)
                cat.to_parquet(panel/'catalog.parquet',index=False)
                n=len(cat);series=np.repeat(cat.series_index.to_numpy(dtype='int32'),HORIZON);h=np.tile(np.arange(HORIZON,dtype='int32'),n)
                future=pd.DataFrame({'original_row_id':np.arange(n*HORIZON,dtype='int64'),
                  'building_id':np.repeat(cat.building_id.to_numpy(),HORIZON),'meter':np.repeat(cat.meter.to_numpy(),HORIZON),
                  'site_id':np.repeat(cat.site_id.to_numpy(),HORIZON),'timestamp':np.tile(pd.date_range(inner,periods=HORIZON,freq='h').to_numpy(),n),
                  'series_index':series,'horizon_hour':h})
                future.to_parquet(panel/'future_mapping.parquet',index=False)
                np.savez(case/'calibration_targets.npz',target_log=np.asarray(y[:,t:t+HORIZON]),observed_mask=np.asarray(mask[:,t:t+HORIZON]),source_row_id=np.asarray(ids[:,t:t+HORIZON]))
                selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy()
                forecasts=predict_history(y[selected,t-CONTEXT:t],mask[selected,t-CONTEXT:t])
                np.savez(case/'history_forecasts.npz',series_index=selected,**forecasts)
                files={str(p):sha(p) for p in panel.iterdir() if p.is_file()}
                manifest={**m,'status':'COMPLETE_NESTED_CALIBRATION_PANEL','origin':str(inner),'history_hours':t,
                  'eligible_streams':int(cat.sequence_eligible.sum()),'fallback_streams':int((~cat.sequence_eligible).sum()),
                  'outer_rows':len(future),'fallback_outer_rows':int((~cat.sequence_eligible).sum()*HORIZON),
                  'observed_prior_hours':int(mask[:,:t].sum()),'true_zero_prior_hours':int(((y[:,:t]==0)&mask[:,:t]).sum()),
                  'missing_prior_hours':int((~mask[:,:t]).sum()),'artifact_pins':files,
                  'source_pins':{str(parent/'manifest.json'):sha(parent/'manifest.json')},
                  'enclosing_outer_origin':outer,'future_row_ids':'synthetic grid ids; source ids only in separate calibration outcome file',
                  'calibration_end_exclusive':str(end),'outer_target_values_stored':False,'model_fits':0}
                write(panel/'manifest.json',manifest)
                outcome=case/'calibration_targets.npz';history=case/'history_forecasts.npz'
                receipt={'dataset':ds,'outer_origin':outer,'offset_days':offset,'inner_origin':str(inner.date()),'inner_end_exclusive':str(end.date()),
                  'panel':str(panel),'panel_manifest_sha256':sha(panel/'manifest.json'),'history_path':str(history),'history_sha256':sha(history),
                  'private_calibration_targets':str(outcome),'calibration_targets_sha256':sha(outcome),'future_grid_rows':len(future),
                  'eligible_streams':int(cat.sequence_eligible.sum()),'observed_calibration_rows':int(mask[:,t:t+HORIZON].sum())}
                write(case/'receipt.json',receipt);receipts.append(receipt)
                print('PREPARED',ds,label,inner.date(),end.date(),'eligible',len(selected),flush=True)
    write(ROOT/'preparation_completion_v1.json',{'status':'COMPLETE14_NESTED_HISTORICAL_PANELS','release_sha256':digest,'cases':receipts,
      'foundation_jobs_to_run':96,'tree_expert_jobs_to_run':48,'tree_selector_and_refit_fits_to_run':96,'gate_fits_executed':0,'outer_targets_read':False,'final_test_read':False})

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('action',choices=['freeze','prepare']);a.add_argument('--sha256');x=a.parse_args()
    if x.action=='freeze':freeze()
    else:prepare(x.sha256)
