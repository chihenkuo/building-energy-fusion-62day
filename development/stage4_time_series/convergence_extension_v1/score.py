"""All-row scorer; fixed baseline fills exactly the predeclared ineligible streams."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import argparse,datetime
import pyarrow as pa
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
ROOT=Path(__file__).resolve().parent

ORIGINS=['2016-06-01','2016-07-01','2016-08-01']
FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT']
CACHE_RANGES={'train_month01_06.parquet':('2016-01-01','2016-07-01'),'dev_month07_08.parquet':('2016-07-01','2016-09-01'),'select_month09_10.parquet':('2016-09-01','2016-11-01')}

def summarize(meta,y,p,mask=None):
    if mask is None:mask=np.ones(len(y),dtype=bool)
    n=int(mask.sum())
    if not n:return {'rows':0,'rmsle':None,'macro_stream_rmsle':None,'sse':0.},None
    se=(p[mask]-y[mask])**2;need(np.isfinite(se).all(),'Nonfinite squared errors')
    g=meta.loc[mask,['building_id','meter','site_id']].copy();g['n']=1;g['sse']=se
    groups=g.groupby(['building_id','meter','site_id'],as_index=False)[['n','sse']].sum()
    return {'rows':n,'rmsle':float(np.sqrt(se.mean())),'macro_stream_rmsle':float(np.sqrt(groups.sse/groups.n).mean()),'sse':float(se.sum())},groups

def score(family,origin,dest):
    verify(read(ROOT/'release_v1.json')['pins'])
    completion=read(ROOT/'predictions_summary_v1.json')
    need(completion['status']=='COMPLETE_ALL_GATED_EXTENSION_PREDICTIONS','Extension incomplete')
    need(sha(ROOT/'eligibility_v1.json')==completion['eligibility_sha256'],'Changed prior gate')
    gate=read(ROOT/'eligibility_v1.json');verify(gate['source_pins'])
    selected={(x['origin'],x['family'],x['meter']) for x in gate['jobs']}
    for job in completion['results']:
        need(sha(Path(job['path'])/'result.json')==job['result_sha256'],'Changed new receipt')
    need(family in FAMILIES and origin in ORIGINS,'Final/sealed test not supported');need(not dest.exists(),'Existing score; no overwrite')
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    release=HERE/'release_v2.json';need(sha(release)=='c7c847ba99981295c73f42f47d524184a519edafebaadf51622599ce48a4bde7','Changed sequence release')
    packet=read(release);binding=RESEARCH/'stage3/local_calendar_temperature/release_v1.json'
    need(sha(binding)=='3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d','Changed reference inventory')
    ref=read(binding);panel=HERE/'prepared_main'/origin;manifest_path=panel/'manifest.json'
    need(sha(manifest_path)==packet['pins'][str(manifest_path.resolve())],'Changed panel manifest');manifest=read(manifest_path);verify(manifest['artifact_pins'])
    mapping=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
    frames=[];baseline=[];inputs={str(release.resolve()):sha(release),str(binding.resolve()):sha(binding)};fit_details=[]
    for meter in range(4):
        extended=(origin,family,meter) in selected
        out=(ROOT/'runs/run_v1' if extended else HERE/'runs/run_v2')/f'{origin}_{family}_meter{meter}';r=read(out/'result.json')
        if extended:need(r['details']['selector_max_steps']==1000 and r['details']['checkpoint_reload_prediction_verified'],'Wrong extension recipe')
        need(r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING' and r['family']==family and r['meter']==meter and not r['outer_target_values_read'],'Wrong/incomplete fit receipt')
        verify(r['artifact_pins']);p=out/'predictions_with_fallback_required.parquet';need(sha(p)==r['prediction_sha256'],'Changed sequence predictions')
        inputs[str((out/'result.json').resolve())]=sha(out/'result.json');inputs[str(p.resolve())]=sha(p);frames.append(pd.read_parquet(p));fit_details.append(r['details'])
        item=next(x for x in ref['references'] if x['origin']==origin and x['meter']==meter)
        need(sha(item['path'])==item['sha256'],'Changed fixed baseline predictions');inputs[item['path']]=item['sha256'];baseline.append(pd.read_parquet(item['path']))
    preds=pd.concat(frames,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    base=pd.concat(baseline,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(preds[META],mapping[META]);pd.testing.assert_frame_equal(base[META],mapping[META])
    need(preds.original_row_id.is_unique and len(preds)==manifest['outer_rows'],'Wrong all-row population')
    eligible=preds.sequence_eligible.to_numpy();need((~eligible).sum()==manifest['fallback_outer_rows'],'Fallback coverage differs')
    need(preds.loc[eligible,'prediction_log'].notna().all() and preds.loc[~eligible,'prediction_log'].isna().all(),'Undeclared missing predictions')
    b=base.prediction_log.to_numpy(dtype='float64');p=np.where(eligible,preds.prediction_log.to_numpy(dtype='float64'),b)
    need(np.isfinite(p).all() and np.isfinite(b).all() and (p>=0).all(),'Invalid predictions')
    # Decode development labels only after complete prediction identity checks.
    start=pd.Timestamp(origin);end=start+pd.Timedelta(hours=HORIZON);truth=[]
    for cache,(lo,hi) in CACHE_RANGES.items():
        if start>=pd.Timestamp(hi) or end<=pd.Timestamp(lo):continue
        path=RESEARCH/'data_cache'/cache;expected=ref['input_sha256'][str(path.resolve())];need(sha(path)==expected,'Changed target cache');inputs[str(path.resolve())]=expected
        truth.append(pd.read_parquet(path,columns=META+['meter_reading'],filters=[('timestamp','>=',start),('timestamp','<',end)]))
    raw=pd.concat(truth,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[META],mapping[META]);need(raw.timestamp.max()<pd.Timestamp('2016-11-01'),'Sealed target boundary crossed')
    native=raw.meter_reading.to_numpy();need(np.isfinite(native).all() and (native>=0).all(),'Invalid native targets')
    y=np.log1p(native.astype('float32')).astype('float64');y64=np.log1p(native.astype('float64'))
    dest.mkdir(parents=True);rows=[];metrics={}
    strata={'all':np.ones(len(y),dtype=bool),'sequence_eligible':eligible,'fallback':~eligible,'zero':native==0,'positive':native>0,
        **{f'meter{m}':raw.meter.eq(m).to_numpy() for m in range(4)},
        **{f'horizon_days{a+1}_{z}':((raw.timestamp-start)/pd.Timedelta(days=1)).between(a,z,inclusive='left').to_numpy() for a,z in [(0,7),(7,28),(28,62)]}}
    for system,values in [('sequence_plus_fixed_fallback',p),('fixed_LGB127',b)]:
        metrics[system],groups=summarize(raw,y,values);metrics[system]['float64_target_sensitivity_rmsle']=float(np.sqrt(np.mean((values-y64)**2)))
        groups.to_csv(dest/(system+'_groups.csv'),index=False)
        for label,mask in strata.items():s,_=summarize(raw,y,values,mask);rows.append({'system':system,'stratum':label,**s})
    pd.DataFrame(rows).to_csv(dest/'strata.csv',index=False)
    result={'status':'COMPLETE_ALLROW_DEVELOPMENT_SEQUENCE_SCORING','family':family,'origin':origin,'strategy':'Prior-validation-gated1000step budget','extended_meters':[m for m in range(4) if (origin,family,m) in selected],'metrics':metrics,
        'relative_rmsle_gain_vs_LGB127':1-metrics['sequence_plus_fixed_fallback']['rmsle']/metrics['fixed_LGB127']['rmsle'],
        'eligible_rows':int(eligible.sum()),'fallback_rows':int((~eligible).sum()),'fit_details':fit_details,'input_pins':inputs,
        'scorer_sha256':sha(Path(__file__)),'created_at':datetime.datetime.now().astimezone().isoformat(),
        'limitations':['Reused development origins, not an independent final test.','History-only and weather-conditional model inputs differ; retain this distinction.','Compact single configuration and seed; convergence caps must be examined.','Foundation pretraining provenance reviewed separately; no clean zero-shot claim by default.'],
        'final_test_read':False,'novelty_claim':False,'primary_promoted':False}
    write(dest/'summary.json',result);print({k:result[k] for k in ['family','origin','metrics','relative_rmsle_gain_vs_LGB127']},flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--family',choices=FAMILIES,required=True);a.add_argument('--origin',choices=ORIGINS,required=True);a.add_argument('--output',type=Path,required=True);x=a.parse_args();score(x.family,x.origin,x.output)
