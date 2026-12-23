"""Independent fixed five-model audit/scorer; run only after explicit completion."""
from __future__ import annotations
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='2'
import argparse,gc,hashlib,json,sys,time,traceback
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
META=['original_row_id','building_id','meter','site_id','timestamp']
CONFIG=HERE/'analysis_config.json'
FREEZE=HERE/'analysis_freeze_v1.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def log(message):print(datetime.now(timezone.utc).isoformat(),message,flush=True)

def pair_components(y,predictions,building,meter):
    y=np.asarray(y,dtype='float64');p=np.asarray(predictions,dtype='float64')
    if p.ndim==1:p=p[:,None]
    b=np.asarray(building,dtype='int64');m=np.asarray(meter,dtype='int64')
    assert y.ndim==1 and len(y)==len(p)==len(b)==len(m) and len(y)>0
    assert np.isfinite(y).all() and np.isfinite(p).all() and (y>=0).all()
    assert (b>=0).all() and np.isin(m,[0,1,2,3]).all()
    errors=(y[:,None]-np.maximum(p,0))**2
    keys=b*4+m
    return errors,keys

def score_mask(errors,keys,mask):
    """Independent micro and mean-per-pair metrics, with all arithmetic float64."""
    mask=np.asarray(mask,dtype=bool)
    assert len(mask)==len(keys)==len(errors)
    if not mask.any():return []
    k=keys[mask];counts=np.bincount(k);present=counts>0
    result=[]
    for j in range(errors.shape[1]):
        sse=np.bincount(k,weights=errors[mask,j],minlength=len(counts))
        pair_rms=np.sqrt(sse[present]/counts[present])
        total=float(sse.sum());n=int(mask.sum())
        result.append(dict(n=n,buildings=int(np.unique(k//4).size),building_meter_pairs=int(present.sum()),
            squared_log_error_sum=total,mse_log=total/n,pooled_rmsle=float(np.sqrt(total/n)),
            macro_building_meter_rmsle=float(pair_rms.mean())))
    return result

def cluster_bootstrap(errors,keys,replicates,seed):
    """Building-cluster counts shared across models; retains meter/time dependence."""
    buildings=np.unique(keys//4)
    pair_n=np.bincount(keys);pair_ids=np.flatnonzero(pair_n)
    pair_sse=np.column_stack([np.bincount(keys,weights=errors[:,j],minlength=len(pair_n)) for j in range(errors.shape[1])])
    building_n=np.bincount(keys//4)[buildings].astype('float64')
    building_sse=np.vstack([pair_sse[pair_ids[pair_ids//4==b]].sum(axis=0) for b in buildings])
    pair_rmse=np.sqrt(pair_sse[pair_ids]/pair_n[pair_ids,None])
    pair_building=pair_ids//4
    building_pair_n=np.array([(pair_building==b).sum() for b in buildings],dtype='float64')
    building_macro_sum=np.vstack([pair_rmse[pair_building==b].sum(axis=0) for b in buildings])
    rng=np.random.Generator(np.random.PCG64(seed))
    B=len(buildings)
    weights=rng.multinomial(B,np.full(B,1/B),size=replicates)
    assert np.all(weights.sum(axis=1)==B)
    pooled=np.sqrt((weights@building_sse)/(weights@building_n)[:,None])
    macro=(weights@building_macro_sum)/(weights@building_pair_n)[:,None]
    return buildings,weights,pooled,macro

def comparisons(metric_rows,models,pairs):
    lookup={r['model']:r for r in metric_rows};result=[]
    for candidate,reference in pairs:
        c,r=lookup[candidate],lookup[reference]
        out={'candidate':candidate,'reference':reference,'n':c['n']}
        assert c['n']==r['n']
        for metric in ['pooled_rmsle','macro_building_meter_rmsle']:
            out[metric+'_difference']=c[metric]-r[metric]
            out[metric+'_improvement_pct']=100*(r[metric]-c[metric])/r[metric] if r[metric] else None
        result.append(out)
    return result

def masks(metadata,y,history):
    n=len(metadata)
    result=[('all','all',np.ones(n,dtype=bool))]
    meters=metadata.meter.to_numpy();months=metadata.timestamp.dt.month.to_numpy()
    hours=((metadata.timestamp-pd.Timestamp('2016-07-01')).dt.total_seconds()/3600).to_numpy(dtype='int64')
    assert np.all((hours>=0)&(hours<1488))
    hmask={'days_01_07':hours<168,'days_08_30':(hours>=168)&(hours<720),'days_31_62':hours>=720}
    for m in range(4):result.append(('meter',str(m),meters==m))
    for month in [7,8]:result.append(('month',str(month),months==month))
    for label,mask in hmask.items():result.append(('horizon',label,mask))
    result.extend([('observed_target_zero_positive','observed_zero',y==0),('observed_target_zero_positive','observed_positive',y>0)])
    missing=history.history_missing.to_numpy()==1
    age=history.history_age_hours.to_numpy(dtype='float64')
    zero=history.history_latest_zero.to_numpy(dtype='float64')
    assert np.isnan(age[missing]).all() and np.isnan(zero[missing]).all()
    assert (age[~missing]>=1).all() and np.isin(zero[~missing],[0,1]).all()
    result.extend([('history_support','missing_history',missing),('history_support','fresh_at_most_24h',(~missing)&(age<=24)),
        ('history_support','stale_over_24h',(~missing)&(age>24)),('history_age','missing_history',missing),
        ('history_age','previous_hour',(~missing)&(age==1)),('history_age','gap_over1_to24h',(~missing)&(age>1)&(age<=24)),
        ('history_age','stale_over24_to168h',(~missing)&(age>24)&(age<=168)),('history_age','stale_over168h',(~missing)&(age>168)),
        ('prior_observed_state','unknown_history',missing),('prior_observed_state','observed_zero',(~missing)&(zero==1)),
        ('prior_observed_state','observed_positive',(~missing)&(zero==0))])
    for m in range(4):
        for label,mask in hmask.items():result.append(('meter_by_horizon',f'{m}:{label}',(meters==m)&mask))
    for partition in ['meter','month','horizon','observed_target_zero_positive','history_support','history_age','prior_observed_state','meter_by_horizon']:
        assert np.all(np.sum([mask.astype('int8') for group,label,mask in result if group==partition],axis=0)==1),partition
    return result

def checked_columns(path,required):
    names=pq.read_schema(path).names
    assert set(required).issubset(names),(str(path),required,names)
    return names

def equal_metadata(a,b):
    assert len(a)==len(b) and a.original_row_id.is_unique
    for c in META:np.testing.assert_array_equal(a[c].to_numpy(),b[c].to_numpy(),err_msg=c)

def fixed_sources():
    return [Path(__file__),CONFIG,HERE/'protocol.md',HERE/'synthetic_checks.py',HERE/'synthetic_checks.json']

def freeze_only():
    assert not FREEZE.exists(),'Preserve existing freeze'
    cfg=read(CONFIG);test=read(HERE/'synthetic_checks.json')
    assert test['status']=='passed_synthetic_only' and test['production_data_files_read']==[]
    assert test['scorer_sha256']==sha(Path(__file__)) and test['test_sha256']==sha(HERE/'synthetic_checks.py')
    assert all(test['checks'].values())
    exp=ROOT/cfg['candidate_root']
    assert sha(exp/'run_history_experiment.py')==cfg['reviewed_runner_sha256']
    assert sha(exp/'history_features.py')==cfg['reviewed_helper_sha256']
    dump(FREEZE,dict(status='frozen_before_any_candidate_prediction_or_score_read',created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={str(p.resolve()):sha(p) for p in fixed_sources()},candidate_prediction_files_read=[],
        production_targets_read=False,actual_scoring_executed=False,models=cfg['model_order'],threads=2,
        versions={'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pa.__version__,'python':sys.version}))
    log('SCORER FROZEN '+sha(FREEZE))

def verify_hashes(mapping):
    for filename,digest in mapping.items():assert sha(filename)==digest,filename

def validate_completion_and_inputs(cfg):
    """No prediction Parquet is decoded here; require every family complete first."""
    exp=ROOT/cfg['candidate_root'];base=ROOT/cfg['baseline_root'];prep=ROOT/'stage3/cutoff_history_preparation/run_v2'
    sm=read(exp/cfg['snapshot_tag']/'manifest.json')
    assert sm['status']=='completed_actual_feature_preflight' and sm['jul_aug_targets_read'] is False
    manifests={model:read(exp/tag/'manifest.json') for model,tag in cfg['candidate_tags'].items()}
    bm=read(base/'manifest.json')
    assert bm['status']=='completed' and all(m['status']=='completed' for m in manifests.values()),'All three arms and both baselines must complete first'
    assert bm['families']==cfg['baseline_models']
    assert set(bm['completed_models'])=={f'{m}_meter{k}' for m in cfg['baseline_models'] for k in range(4)}
    assert bm['full_training_rows']==cfg['expected_training_rows']
    rc=read(exp/'runner_config.json')
    assert rc['parameters']==bm['parameters']
    paths=[FREEZE,exp/'runner_config.json',exp/'proposed_protocol.json',exp/cfg['snapshot_tag']/'manifest.json',
        exp/cfg['snapshot_tag']/'actual_feature_preflight.json',exp/cfg['snapshot_tag']/'history_snapshots.parquet',
        base/'manifest.json',base/'results.json',base/'meter_results.json',base/'dev_predictions.parquet',
        base/'train_row_ids.npy',base/'early_stop_row_ids.npy',base/'dev_row_ids.npy',
        ROOT/'data_cache/dev_month07_08.parquet',ROOT/'data_cache/train_month01_06.parquet',ROOT/'stage3/preparation/full_clean_train_row_ids.npy',
        ROOT/'experiments/meter_models_v1/early_stop_row_ids.npy',prep/'manifest.json',prep/'dev_row_ids.npy',
        prep/'dev_horizon_hours.npy',prep/'dev_origin_index.npy',prep/'dev_eligible_prior_row_count.npy']
    ids=np.load(ROOT/'stage3/preparation/full_clean_train_row_ids.npy',allow_pickle=False)
    early=np.load(ROOT/'experiments/meter_models_v1/early_stop_row_ids.npy',allow_pickle=False)
    dev_ids=np.load(prep/'dev_row_ids.npy',allow_pickle=False)
    assert len(ids)==cfg['expected_training_rows'] and np.all(np.diff(ids)>0)
    assert len(dev_ids)==cfg['expected_development_rows'] and np.all(np.diff(dev_ids)>0)
    assert len(early)==cfg['expected_early_rows'] and len(np.unique(early))==len(early) and np.isin(early,dev_ids).all()
    np.testing.assert_array_equal(np.load(base/'train_row_ids.npy'),ids)
    np.testing.assert_array_equal(np.load(base/'early_stop_row_ids.npy'),early)
    np.testing.assert_array_equal(np.load(base/'dev_row_ids.npy'),dev_ids)
    # Independently rebuild each meter's exact fit IDs from metadata, not the saved
    # per-meter arrays themselves. No January-June energy target is decoded.
    train_meta=pd.read_parquet(ROOT/'data_cache/train_month01_06.parquet',columns=['original_row_id','meter'])
    assert train_meta.original_row_id.is_unique
    positions=pd.Index(train_meta.original_row_id).get_indexer(ids)
    assert (positions>=0).all()
    train_meter=train_meta.iloc[positions].meter.to_numpy()
    np.testing.assert_array_equal(train_meta.iloc[positions].original_row_id.to_numpy(),ids)
    assert np.isin(train_meter,[0,1,2,3]).all()
    expected_train_meter_ids={k:ids[train_meter==k] for k in range(4)}
    del train_meta,positions,train_meter
    for model,tag in cfg['candidate_tags'].items():
        d=exp/tag;m=manifests[model]
        assert m['model']==model and m['completed_meters']==[0,1,2,3]
        assert m['train_rows']==len(ids) and m['development_rows']==len(dev_ids) and m['early_rows']==len(early)
        assert m['parameters']==rc['parameters'] and m['snapshot_preparation']==str(exp/cfg['snapshot_tag'])
        assert m['source_freeze_rechecked_after_fit'] is True
        assert m['source_sha256'][str(exp/'run_history_experiment.py')]==cfg['reviewed_runner_sha256']
        assert m['source_sha256'][str(exp/'history_features.py')]==cfg['reviewed_helper_sha256']
        verify_hashes(m['source_sha256'])
        for name,reference in [('train_row_ids.npy',ids),('early_stop_row_ids.npy',early),('development_row_ids.npy',dev_ids)]:
            np.testing.assert_array_equal(np.load(d/name,allow_pickle=False),reference);paths.append(d/name)
        assert sha(d/'dev_predictions.parquet')==m['predictions_sha256']
        records=read(d/'meter_results.json');assert [r['meter'] for r in records]==[0,1,2,3]
        for rec in records:
            k=rec['meter'];mp=d/f'meter{k}.txt';assert sha(mp)==rec['model_sha256'];paths.append(mp)
            np.testing.assert_array_equal(np.load(d/f'train_meter{k}_row_ids.npy',allow_pickle=False),expected_train_meter_ids[k])
            assert rec['train_rows']==len(expected_train_meter_ids[k])
            schema=read(d/f'meter{k}_features.json');assert len(schema['names'])==cfg['expected_candidate_feature_counts'][model]
            assert schema['actual_preflight_matrix_hashes_matched'] is True
            paths.extend([d/f'meter{k}_features.json',d/f'train_meter{k}_row_ids.npy',d/f'early_meter{k}_row_ids.npy'])
        paths.extend([d/'manifest.json',d/'results.json',d/'meter_results.json',d/'dev_predictions.parquet'])
    verify_hashes(sm['source_sha256'])
    assert sha(exp/cfg['snapshot_tag']/'history_snapshots.parquet')==sm['snapshot_sha256']
    assert sha(exp/cfg['snapshot_tag']/'actual_feature_preflight.json')==sm['actual_preflight_sha256']
    actual=read(exp/cfg['snapshot_tag']/'actual_feature_preflight.json')
    assert actual['status']=='PASS_ACTUAL_FEATURE_ALIGNMENT'
    assert actual['all_fullclean_train_rows_checked']==len(ids) and actual['all_raw_dev_covariate_rows_checked']==len(dev_ids)
    verify_hashes(bm['source_sha256'])
    assert sha(base/'dev_predictions.parquet')==bm['predictions_sha256']
    bdetails=read(base/'meter_results.json')
    for rec in bdetails:
        p=base/f"{rec['family']}_meter{rec['meter']}.txt";assert sha(p)==rec['model_sha256'];paths.append(p)
    checked_columns(base/'dev_predictions.parquet',META+['target_log']+cfg['baseline_models'])
    for model,tag in cfg['candidate_tags'].items():
        checked_columns(exp/tag/'dev_predictions.parquet',META+['target_log',model,'raw_prediction_log','forecast_horizon_hours','origin_index'])
    checked_columns(ROOT/'data_cache/dev_month07_08.parquet',META+['meter_reading'])
    hashes={str(p.resolve()):sha(p) for p in paths}
    return hashes,ids,early,dev_ids

def attach_history(meta,cfg):
    path=ROOT/cfg['candidate_root']/cfg['snapshot_tag']/'history_snapshots.parquet'
    cols=['building_id','meter','origin_index','origin_timestamp','history_missing','history_age_hours','history_latest_zero']
    s=pd.read_parquet(path,columns=cols,filters=[('origin_index','==',6)])
    assert s.origin_timestamp.eq(pd.Timestamp(cfg['history_origin'])).all()
    assert not s.duplicated(['building_id','meter']).any()
    left=meta[['building_id','meter']].copy();left['_position']=np.arange(len(meta))
    h=left.merge(s,on=['building_id','meter'],how='left',validate='many_to_one',indicator=True).sort_values('_position').reset_index(drop=True)
    assert h._merge.eq('both').all() and np.array_equal(h._position,np.arange(len(meta)))
    expected=np.load(ROOT/'stage3/cutoff_history_preparation/run_v2/dev_eligible_prior_row_count.npy')
    assert np.array_equal(h.history_missing.to_numpy()==1,expected==0)
    return h

def bootstrap_comparisons(models,pairs,pooled,macro):
    records=[]
    for candidate,reference in pairs:
        ci,ri=models.index(candidate),models.index(reference)
        out={'candidate':candidate,'reference':reference}
        for name,samples in [('pooled_rmsle',pooled),('macro_building_meter_rmsle',macro)]:
            diff=samples[:,ci]-samples[:,ri]
            valid=samples[:,ri]>0
            improve=100*(samples[valid,ri]-samples[valid,ci])/samples[valid,ri]
            out[f'{name}_improvement_pct_defined_replicates']=int(valid.sum())
            for label,values in [('difference',diff),('improvement_pct',improve)]:
                q=np.quantile(values,[.025,.5,.975]) if len(values) else [None,None,None]
                out[f'{name}_{label}_p025']=None if q[0] is None else float(q[0])
                out[f'{name}_{label}_p50']=None if q[1] is None else float(q[1])
                out[f'{name}_{label}_p975']=None if q[2] is None else float(q[2])
        records.append(out)
    return records

def report(dest,cfg,overall,contrast,intervals,gates,audit):
    lines=['# Independent cutoff-history development analysis','',
        'All five methods are evaluated on exactly the same complete raw July–August development rows. This block has already been used for development. No fits, blends, corrections or row deletions were performed by this scorer.','',
        '| Method | Rows | Pooled RMSLE | Macro building–meter RMSLE |','|---|---:|---:|---:|']
    for r in overall:lines.append(f"| {r['model']} | {r['n']:,} | {r['pooled_rmsle']:.9f} | {r['macro_building_meter_rmsle']:.9f} |")
    lines+=['','| Candidate / reference | Pooled improvement | Paired building-bootstrap 95% interval | Macro improvement |','|---|---:|---:|---:|']
    for c,q in zip(contrast,intervals):
        lines.append(f"| {c['candidate']} / {c['reference']} | {c['pooled_rmsle_improvement_pct']:.3f}% | [{q['pooled_rmsle_improvement_pct_p025']:.3f}, {q['pooled_rmsle_improvement_pct_p975']:.3f}]% | {c['macro_building_meter_rmsle_improvement_pct']:.3f}% |")
    lines+=['','Positive improvement means lower error. Intervals resample whole buildings, preserving each building’s meters and hours with exactly paired weights across all methods. They are descriptive conditional uncertainty, not evidence across seasons, training seeds or independent held-out blocks. No multiplicity-adjusted or independent-hour significance claim is made.','',
        '## Fixed screening flags','']
    for model,g in gates.items():
        lines.append(f"- {model}: pooled >=1% vs direct = {g['pooled_at_least_1pct_better_than_direct']}; no macro deterioration = {g['macro_not_worse_than_direct']}; meters >2% worse = {g['meters_more_than_2pct_worse_than_direct']}." )
    lines+=['',f"State pooled RMSLE lower than level: {gates['cutoff_state']['pooled_lower_than_level']}. These flags do not automatically admit or promote a method. State-vs-level is the relevant grouped incremental comparison; latest-zero alone re-encodes the last observed log value already in level.",'',
        '## Audit and subgroup files','',
        '- `audit.json` and `input_hashes_before_scores.json`: completion, source/model/snapshot/ID/metadata/raw-target checks and precision sensitivity.',
        '- `stratified_metrics.csv` and `stratified_comparisons.csv`: fixed meter, month, horizon, actual zero/positive, missing/stale history, prior state and meter×horizon groups, with row/pair support and SSE.',
        '- `building_meter_metrics.parquet`: per-pair metrics for each method.',
        '- `paired_cluster_intervals.csv`, `bootstrap_replicates.parquet`, `bootstrap_building_weights.npz`: reproducible paired-cluster uncertainty.',
        '- `screening_flags.json`: preregistered point-estimate flags and material meter tradeoffs.','',
        'Zero means an observed recorded zero, not a verified equipment/fault state. Unknown history is retained, never filled with zero. Full-native/full-clock comparisons provide context; they do not isolate the state mechanism. No September–December or 2017 label was read.','']
    (dest/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def run(tag):
    assert tag and Path(tag).name==tag
    assert FREEZE.exists(),'Freeze source/config before outcome access'
    frozen=read(FREEZE);verify_hashes(frozen['source_sha256'])
    assert frozen['versions']=={'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pa.__version__,'python':sys.version}
    assert frozen['candidate_prediction_files_read']==[] and frozen['actual_scoring_executed'] is False
    cfg=read(CONFIG)
    dest=HERE/tag;assert not dest.exists(),'Preserve previous runs'
    # Completion/source/schema checks precede every prediction decode.
    hashes,train_ids,early_ids,dev_ids=validate_completion_and_inputs(cfg)
    dest.mkdir()
    dump(dest/'input_hashes_before_scores.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        analysis_freeze_sha256=sha(FREEZE),all_candidate_and_baseline_manifests_completed=True,source_sha256=hashes))
    start=time.perf_counter();models=cfg['model_order'];exp=ROOT/cfg['candidate_root'];base=ROOT/cfg['baseline_root']
    log('All completion/source/ID gates passed; begin fixed independent scoring')
    raw=pd.read_parquet(ROOT/'data_cache/dev_month07_08.parquet',columns=META+['meter_reading'])
    assert np.array_equal(raw.original_row_id.to_numpy(),dev_ids) and len(raw)==cfg['expected_development_rows']
    assert raw.timestamp.min()==pd.Timestamp('2016-07-01') and raw.timestamp.max()==pd.Timestamp('2016-08-31 23:00')
    native=raw.meter_reading.to_numpy(dtype='float32');assert np.isfinite(native).all() and (native>=0).all()
    y=np.log1p(native);y64=np.log1p(native.astype('float64'))
    h=((raw.timestamp-pd.Timestamp(cfg['history_origin'])).dt.total_seconds()/3600).to_numpy(dtype='int64')
    prep=ROOT/'stage3/cutoff_history_preparation/run_v2'
    np.testing.assert_array_equal(h,np.load(prep/'dev_horizon_hours.npy'))
    assert np.all(np.load(prep/'dev_origin_index.npy')==6)
    predictions={};checks=[]
    for model,tag in cfg['candidate_tags'].items():
        d=exp/tag;f=pd.read_parquet(d/'dev_predictions.parquet',columns=META+['target_log',model,'raw_prediction_log','forecast_horizon_hours','origin_index'])
        equal_metadata(f,raw);np.testing.assert_array_equal(f.target_log.to_numpy(),y)
        np.testing.assert_array_equal(f.forecast_horizon_hours.to_numpy(),h);assert f.origin_index.eq(6).all()
        p=f[model].to_numpy();rp=f.raw_prediction_log.to_numpy()
        assert p.dtype==np.dtype('float32') and rp.dtype==np.dtype('float32')
        assert np.isfinite(p).all() and np.isfinite(rp).all() and (p>=0).all()
        np.testing.assert_array_equal(p,np.maximum(rp,0));predictions[model]=p.copy()
        for meter in range(4):
            m=raw.meter.to_numpy()==meter
            expected_early=early_ids[np.isin(early_ids,dev_ids[m])]
            np.testing.assert_array_equal(np.load(d/f'early_meter{meter}_row_ids.npy'),expected_early)
        checks.append(dict(model=model,exact_raw_ids_metadata_targets=True,clipped_raw_prediction_formula=True,fixed_july1_horizon=True))
        del f;gc.collect()
    f=pd.read_parquet(base/'dev_predictions.parquet',columns=META+['target_log']+cfg['baseline_models'])
    equal_metadata(f,raw);np.testing.assert_array_equal(f.target_log.to_numpy(),y)
    for model in cfg['baseline_models']:
        p=f[model].to_numpy();assert p.dtype==np.dtype('float32') and np.isfinite(p).all() and (p>=0).all()
        predictions[model]=p.copy();checks.append(dict(model=model,exact_raw_ids_metadata_targets=True,already_clipped_nonnegative=True))
    del f;gc.collect()
    matrix=np.column_stack([predictions[m] for m in models]);del predictions
    errors,keys=pair_components(y,matrix,raw.building_id.to_numpy(),raw.meter.to_numpy())
    history=attach_history(raw,cfg)
    strata=masks(raw,y,history);metric_rows=[];contrast_rows=[]
    for group,label,mask in strata:
        records=score_mask(errors,keys,mask)
        if not records:
            metric_rows.extend([dict(model=model,stratification=group,stratum=label,n=0,buildings=0,
                building_meter_pairs=0,squared_log_error_sum=0.,mse_log=None,pooled_rmsle=None,
                macro_building_meter_rmsle=None) for model in models])
            continue
        for model,record in zip(models,records):record.update(model=model,stratification=group,stratum=label)
        metric_rows.extend(records)
        for c in comparisons(records,models,cfg['paired_comparisons']):c.update(stratification=group,stratum=label);contrast_rows.append(c)
    metrics_frame=pd.DataFrame(metric_rows);contrasts_frame=pd.DataFrame(contrast_rows)
    metrics_frame.to_csv(dest/'stratified_metrics.csv',index=False);contrasts_frame.to_csv(dest/'stratified_comparisons.csv',index=False)
    overall=[r for r in metric_rows if r['stratification']=='all']
    contrast=[r for r in contrast_rows if r['stratification']=='all']
    lookup={r['model']:r for r in overall}
    for model,tag in cfg['candidate_tags'].items():
        saved=read(exp/tag/'results.json');assert len(saved)==1 and saved[0]['model']==model
        assert abs(saved[0]['rmsle']-lookup[model]['pooled_rmsle'])<1e-12
    for saved in read(base/'results.json'):
        assert abs(saved['rmsle']-lookup[saved['model']]['pooled_rmsle'])<1e-12
        assert abs(saved['macro_building_meter_rmsle']-lookup[saved['model']]['macro_building_meter_rmsle'])<1e-12
    pair_n=np.bincount(keys);pair_ids=np.flatnonzero(pair_n);pair_table=pd.DataFrame({'building_id':pair_ids//4,'meter':pair_ids%4,'n':pair_n[pair_ids]})
    for j,model in enumerate(models):
        ss=np.bincount(keys,weights=errors[:,j],minlength=len(pair_n))[pair_ids]
        pair_table[model+'_sse']=ss;pair_table[model+'_rmsle']=np.sqrt(ss/pair_n[pair_ids])
    pair_table.to_parquet(dest/'building_meter_metrics.parquet',index=False)
    buildings,weights,pooled,macro=cluster_bootstrap(errors,keys,cfg['bootstrap']['replicates'],cfg['bootstrap']['seed'])
    np.savez_compressed(dest/'bootstrap_building_weights.npz',building_ids=buildings,weights=weights.astype('uint16'))
    boot=pd.DataFrame({'replicate':np.arange(len(pooled))})
    for j,model in enumerate(models):boot[model+'_pooled_rmsle']=pooled[:,j];boot[model+'_macro_rmsle']=macro[:,j]
    boot.to_parquet(dest/'bootstrap_replicates.parquet',index=False)
    intervals=bootstrap_comparisons(models,cfg['paired_comparisons'],pooled,macro)
    pd.DataFrame(intervals).to_csv(dest/'paired_cluster_intervals.csv',index=False)
    gates={}
    for model in ['cutoff_level','cutoff_state']:
        r=lookup[model];ref=lookup['cutoff_direct'];meter_rows=contrasts_frame.loc[(contrasts_frame.candidate==model)&(contrasts_frame.reference=='cutoff_direct')&(contrasts_frame.stratification=='meter')]
        adverse=meter_rows.loc[meter_rows.pooled_rmsle_improvement_pct.lt(-2),'stratum'].tolist()
        gates[model]=dict(pooled_at_least_1pct_better_than_direct=(100*(ref['pooled_rmsle']-r['pooled_rmsle'])/ref['pooled_rmsle']>=1),
            macro_not_worse_than_direct=r['macro_building_meter_rmsle']<=ref['macro_building_meter_rmsle'],
            meters_more_than_2pct_worse_than_direct=adverse,automatic_promotion=False)
    gates['cutoff_state']['pooled_lower_than_level']=lookup['cutoff_state']['pooled_rmsle']<lookup['cutoff_level']['pooled_rmsle']
    dump(dest/'screening_flags.json',gates)
    precision={model:float(np.sqrt(np.mean((y64-matrix[:,j].astype('float64'))**2))) for j,model in enumerate(models)}
    audit=dict(status='passed',models=checks,exact_train_pool_rows=len(train_ids),exact_early_rows=len(early_ids),
        training_meter_ids_independently_rebuilt_from_raw_metadata=True,
        january_june_columns_decoded=['original_row_id','meter'],
        all_raw_development_rows=len(raw),all_partitions_cover_each_row_once=True,
        original_float32_log_targets_recomputed_exactly=True,numerical_float64_log_target_rmsle=precision,
        float64_log_vs_primary_rmsle_difference={m:precision[m]-lookup[m]['pooled_rmsle'] for m in models},
        macro_definition='mean of per-building-meter RMSLE, exactly matching baseline audit',
        bootstrap_building_clusters=len(buildings),bootstrap_replicates=len(weights),bootstrap_seed=cfg['bootstrap']['seed'],
        history_missing_matches_target_free_preparation=True,no_energy_fits=True,no_prediction_changes=True,
        september_or_later_sources_read=False,analysis_freeze_sha256=sha(FREEZE))
    dump(dest/'overall_metrics.json',overall);dump(dest/'overall_comparisons.json',contrast);dump(dest/'audit.json',audit)
    report(dest,cfg,overall,contrast,intervals,gates,audit)
    verify_hashes(hashes);verify_hashes(frozen['source_sha256'])
    dump(dest/'manifest.json',dict(status='completed_independent_development_scoring',seconds=time.perf_counter()-start,
        analysis_freeze_sha256=sha(FREEZE),source_hashes_unchanged=True,models=models,
        artifacts_sha256={p.name:sha(p) for p in dest.iterdir() if p.is_file()},scope=cfg['scope']))
    log('SCORING COMPLETE '+json.dumps({r['model']:r['pooled_rmsle'] for r in overall}))

def main():
    ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze-only',action='store_true');mode.add_argument('--run',action='store_true')
    ap.add_argument('--tag',default='run_v1');args=ap.parse_args()
    if args.freeze_only:
        freeze_only()
    else:
        existed=(HERE/args.tag).exists()
        try:run(args.tag)
        except Exception as error:
            if not existed and (HERE/args.tag).is_dir():
                dump(HERE/args.tag/'failure.json',dict(status='failed_preserved',error=repr(error),traceback=traceback.format_exc(),when_utc=datetime.now(timezone.utc).isoformat()))
            raise

if __name__=='__main__':main()
