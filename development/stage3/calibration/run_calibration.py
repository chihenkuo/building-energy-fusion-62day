"""Prepare frozen forward residual calibration, then evaluate May/June only."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import argparse,gc,hashlib,json,sys,time,traceback
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
pa.set_cpu_count(2);pa.set_io_thread_count(2)
from calibration import PARAMS,BASE_COLUMN,META,canonical,digest,mark_eligible,fit_state,corrections,synthetic_tests
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
ROLLING=RESEARCH/'stage2/rolling';ORIGINS=ROLLING/'origins_v1';BASE=ROLLING/'baseline_v1'
FULL_IDS=RESEARCH/'stage3/preparation/full_clean_train_row_ids.npy'
REGISTRY=HERE/'registry_v1.json';RUN=HERE/'run_v1'

def log(text):print(pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),text,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def guard(registry):
    assert sha(REGISTRY)==registry['_registry_sha256']
    for relative,expected in registry['source_sha256'].items():assert sha(RESEARCH/relative)==expected,relative

def load_history(registry):
    guard(registry)
    definitions=json.loads((ORIGINS/'protocol.json').read_text(encoding='utf-8'))['origin_definitions']
    clean=np.load(FULL_IDS,allow_pickle=False)
    assert clean.dtype.kind=='i' and np.all(np.diff(clean)>0)
    assert len(clean)==9543337
    train_arrays={o['score_month']:np.load(ORIGINS/o['name']/'train_row_ids.npy',allow_pickle=False) for o in definitions}
    largest=train_arrays[6]
    metadata=ds.dataset(RESEARCH/'data_cache/train_month01_06.parquet').to_table(
        columns=['original_row_id','building_id','meter'],filter=ds.field('original_row_id').isin(largest)).to_pandas().set_index('original_row_id')
    assert metadata.index.is_unique and len(metadata)==len(largest)
    frames=[];reports=[]
    for definition in definitions:
        month=definition['score_month'];name=definition['name'];folder=BASE/name
        predpath=folder/'score_predictions.parquet'
        local=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        assert local['status']=='completed' and sha(predpath)==local['artifacts_sha256']['score_predictions.parquet']
        frame=pd.read_parquet(predpath,columns=META+['target_log',BASE_COLUMN])
        expected=np.load(ORIGINS/name/'score_row_ids.npy',allow_pickle=False)
        assert np.array_equal(frame.original_row_id.to_numpy(),expected)
        assert frame.original_row_id.is_unique and np.all(np.diff(expected)>0)
        assert frame.timestamp.dt.year.eq(2016).all() and frame.timestamp.dt.month.eq(month).all()
        fitmeta=metadata.loc[train_arrays[month]]
        fit_pairs=np.unique(fitmeta.building_id.to_numpy(dtype='int64')*4+fitmeta.meter.to_numpy(dtype='int64'))
        eligible,inclean,seen=mark_eligible(frame,clean,fit_pairs)
        frame['eligible']=eligible;frame['full_clean']=inclean;frame['origin_fit_seen']=seen
        frame['origin_month']=np.int8(month)
        reports.append({'origin':name,'score_month':month,'raw_rows':len(frame),'full_clean_rows':int(inclean.sum()),
            'origin_fit_seen_rows':int(seen.sum()),'eligible_rows':int(eligible.sum()),
            'excluded_not_full_clean_rows':int((~inclean).sum()),'excluded_clean_but_cold_rows':int((inclean&~seen).sum()),
            'fit_pair_count':len(fit_pairs)})
        assert np.array_equal(eligible,inclean&seen)
        frames.append(frame)
    history=pd.concat(frames,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    assert history.original_row_id.is_unique and len(history)==5119032
    assert np.array_equal(history.origin_month.to_numpy(),history.timestamp.dt.month.to_numpy())
    del metadata,clean,frames;gc.collect()
    return history,reports

def preparation(registry):
    if RUN.exists():raise RuntimeError('Refusing overwrite existing run')
    RUN.mkdir();started=time.perf_counter()
    log('synthetic invariants before real calibration data')
    checks={'synthetic':synthetic_tests()}
    history,eligibility=load_history(registry)
    dump(RUN/'eligibility.json',eligibility)
    log('fit fixed prior-only states; run real future-target perturbation tests')
    states={};state_ids={}
    for month in (4,5,6,7):
        states[month],state_ids[month]=fit_state(history,f'2016-{month:02}-01')
        assert states[month]['fit_origins']==list(range(4,month))
        expected=history.loc[history.eligible&history.origin_month.lt(month),'original_row_id'].to_numpy(dtype='int64')
        assert np.array_equal(state_ids[month],np.sort(expected))
    checks['real']={}
    for month in (5,6):
        changed=history.copy();changed.loc[changed.origin_month.ge(month),'target_log']=np.nan
        altered,_=fit_state(changed,f'2016-{month:02}-01')
        assert digest(altered)==digest(states[month])
        checks['real'][f'state_{month:02}_future_target_NaN_invariant']=True
        del changed,altered;gc.collect()
    changed=history.copy()
    ix=np.flatnonzero((changed.origin_month.eq(4)&changed.eligible).to_numpy())[0]
    changed.loc[ix,'target_log']=float(changed.loc[ix,'target_log'])+1.
    altered,_=fit_state(changed,'2016-05-01');assert digest(altered)!=digest(states[5])
    checks['real']['eligible_April_target_negative_control_changes_May_state']=True
    del changed,altered;gc.collect()
    for month in (4,5,6):
        future=history.loc[history.origin_month.eq(month),META].iloc[:1000].copy()
        before=corrections(states[month],future);future['target_log']=np.nan
        np.testing.assert_array_equal(before,corrections(states[month],future))
        np.testing.assert_array_equal(before,corrections(json.loads(canonical(states[month])),future))
    checks['real']['application_target_ignored_and_state_JSON_roundtrip']=True
    checks['real']['all_state_fit_ids_exact_prior_eligible_intersection']=True
    dump(RUN/'invariant_tests.json',checks)
    for month in (4,5,6):
        folder=RUN/f'state_{month:02}';folder.mkdir()
        (folder/'state.json').write_bytes(canonical(states[month]))
        np.save(folder/'fit_row_ids.npy',state_ids[month])
    july=RUN/'july_frozen';july.mkdir()
    (july/'state.json').write_bytes(canonical(states[7]));np.save(july/'fit_row_ids.npy',state_ids[7])
    guard(registry)
    freeze={'status':'frozen_before_calibrated_scores_or_new_full_model_prediction_access',
        'created_utc':pd.Timestamp.now(tz='UTC').isoformat(),'asof':'2016-07-01T00:00:00',
        'application_interval':'2016-07-01 inclusive through 2016-09-01 exclusive, fixed state without target feedback',
        'fit_rows':len(state_ids[7]),'fit_origin_months':[4,5,6],
        'effective_count_definition':'sum of 45-day half-life recency weights; not statistical/Kish effective sample size',
        'state_sha256':sha(july/'state.json'),'fit_ids_file_sha256':sha(july/'fit_row_ids.npy'),
        'registry_sha256':registry['_registry_sha256'],'source_sha256':registry['source_sha256'],
        'full_model_predictions_or_JulAug_data_read':False,
        'transfer_warning':'Calibration residuals came from sampled-training rolling base models. Transfer to a 9,543,337-row full-fit base is unverified.'}
    dump(july/'freeze.json',freeze)
    state_hashes={f'state_{m:02}/state.json':sha(RUN/f'state_{m:02}/state.json') for m in (4,5,6)}
    manifest={'status':'prepared_not_evaluated','created_utc':pd.Timestamp.now(tz='UTC').isoformat(),
        'registry_sha256':registry['_registry_sha256'],'source_sha256':registry['source_sha256'],
        'state_sha256':state_hashes,'july_freeze_sha256':sha(july/'freeze.json'),
        'fit_id_file_sha256':{f'state_{m:02}/fit_row_ids.npy':sha(RUN/f'state_{m:02}/fit_row_ids.npy') for m in (4,5,6)},
        'python_executable':sys.executable,'module_versions':{'numpy':np.__version__,'pandas':pd.__version__,'pyarrow':pa.__version__},
        'energy_base_models_fitted':0,'cpu_threads':2,'GPU_used':False,
        'July_August_or_new_full_model_outputs_accessed':False,'September_or_later_accessed':False,
        'prepare_seconds':time.perf_counter()-started}
    dump(RUN/'manifest.json',manifest)
    log('PREPARED: invariants pass and July state frozen; no calibrated score calculated')
    print(json.dumps({'july_freeze_sha256':manifest['july_freeze_sha256'],'eligible':eligibility},indent=2))

def metric(y,p):return float(np.sqrt(np.mean(np.square(y.astype('float64')-p.astype('float64')))))

def evaluation(registry):
    guard(registry)
    manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='prepared_not_evaluated' and manifest['registry_sha256']==registry['_registry_sha256']
    assert sha(RUN/'july_frozen/freeze.json')==manifest['july_freeze_sha256']
    for relative,digest_expected in {**manifest['state_sha256'],**manifest['fit_id_file_sha256']}.items():assert sha(RUN/relative)==digest_expected
    history,_=load_history(registry)
    records=[]
    for month in (4,5,6):
        frame=history.loc[history.origin_month.eq(month)].copy().reset_index(drop=True)
        state=json.loads((RUN/f'state_{month:02}/state.json').read_text(encoding='utf-8'))
        delta=corrections(state,frame[META])
        base=frame[BASE_COLUMN].to_numpy(dtype='float64');y=frame.target_log.to_numpy(dtype='float64')
        predicted=np.maximum(base[:,None]+delta,0)
        assert np.isfinite(predicted).all()
        if month==4:assert (delta==0).all() and np.array_equal(predicted[:,0],base)
        out=frame[META+['target_log',BASE_COLUMN,'origin_fit_seen']].copy()
        base_sq=np.square(base-y)
        strata={'all':np.ones(len(frame),dtype=bool),'known_pair':frame.origin_fit_seen.to_numpy(),
                'cold_start':~frame.origin_fit_seen.to_numpy(),'zero':y==0,'positive':y>0}
        for meter in range(4):strata[f'meter_{meter}']=frame.meter.to_numpy()==meter
        for j,variant in enumerate(('C1','C2','C3')):
            p=predicted[:,j];d=delta[:,j];sq=np.square(p-y)
            out[variant]=p;out[f'correction_{variant}']=d;out[f'actual_change_{variant}']=p-base
            record={'month':month,'variant':variant,'role':'uncalibrated control' if month==4 else 'retrospective forward development',
                'rows':len(frame),'base_rmsle':metric(y,base),'rmsle':metric(y,p),
                'relative_gain_pct':100*(1-metric(y,p)/metric(y,base)),
                'strata':{},'correction_diagnostics':{'nonzero_fraction':float(np.mean(d!=0)),
                    'absolute_quantiles':{str(q):float(np.quantile(np.abs(d),q)) for q in (0,.5,.9,.99,1)},
                    'at_cap_fraction':float(np.mean(np.isclose(np.abs(d),.5,rtol=0,atol=1e-12))),
                    'clipped_to_zero_fraction':float(np.mean((base+d)<0)),
                    'predicted_zero_fraction':float(np.mean(p==0))}}
            for label,mask in strata.items():
                n=int(mask.sum());bscore=metric(y[mask],base[mask]) if n else None;score=metric(y[mask],p[mask]) if n else None
                record['strata'][label]={'n':n,'base_rmsle':bscore,'rmsle':score,
                    'delta_sse':float(sq[mask].sum()-base_sq[mask].sum()),
                    'relative_gain_pct':100*(1-score/bscore) if n and bscore else None}
            assert np.isclose(sum(record['strata'][f'meter_{m}']['delta_sse'] for m in range(4)),record['strata']['all']['delta_sse'],rtol=1e-10,atol=1e-7)
            assert np.isclose(record['strata']['zero']['delta_sse']+record['strata']['positive']['delta_sse'],record['strata']['all']['delta_sse'],rtol=1e-10,atol=1e-7)
            records.append(record)
        path=RUN/f'month_{month:02}_predictions.parquet';out.to_parquet(path,index=False)
        saved=pd.read_parquet(path)
        np.testing.assert_array_equal(saved.original_row_id.to_numpy(),frame.original_row_id.to_numpy())
        for variant in ('C1','C2','C3'):
            wanted=[r for r in records if r['month']==month and r['variant']==variant][0]
            assert abs(metric(saved.target_log.to_numpy(),saved[variant].to_numpy())-wanted['rmsle'])<1e-12
        dump(RUN/'results.json',records)
        log('SCORED month='+str(month)+' '+json.dumps([{k:r[k] for k in ('variant','rmsle','relative_gain_pct')} for r in records if r['month']==month]))
    guard(registry)
    assert sha(RUN/'july_frozen/freeze.json')==manifest['july_freeze_sha256']
    manifest.update(status='completed',evaluation_scope='April uncalibrated control; May/June retrospective forward development only',
        predictions_sha256={f'month_{m:02}_predictions.parquet':sha(RUN/f'month_{m:02}_predictions.parquet') for m in (4,5,6)},
        results_sha256=sha(RUN/'results.json'),july_state_unchanged_after_evaluation=True)
    dump(RUN/'manifest.json',manifest)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in records]).to_csv(RUN/'summary.csv',index=False)
    lines=['# Forward residual calibration: retrospective development','',
        'These fixed variants were evaluated after source/ID/future-target tests and after the July application state was frozen. No July–August data or new full-model predictions were read.','',
        '| Month | Variant | Base RMSLE | Calibrated RMSLE | Relative gain % |','|---|---|---:|---:|---:|']
    for r in records:lines.append(f"| {r['month']} | {r['variant']} | {r['base_rmsle']:.9f} | {r['rmsle']:.9f} | {r['relative_gain_pct']:.4f} |")
    lines.extend(['','April is an uncalibrated control. May uses eligible April residuals; June uses eligible April/May. All raw evaluation rows are retained. Calibration fit excludes full-clean-ineligible and origin-base cold-start residuals. C1/C2 shared priors still apply to cold evaluation rows according to the predeclared fallback; C3 needs real pair-specific multi-origin support.','',
        'A ±0.5 log correction is not necessarily small: it changes one plus the native-unit prediction multiplicatively before nonnegative clipping. Correction quantiles, cap rates, zero clipping and every metric stratum are in results.json.','',
        'The frozen July state uses residuals from sampled-training rolling models. Its transfer to a full-data January–June model remains unverified. These results neither establish novelty nor constitute untouched confirmation.'])
    (RUN/'report.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--evaluate-only',action='store_true');args=parser.parse_args()
    assert not(args.prepare_only and args.evaluate_only)
    blob=REGISTRY.read_bytes();registry=json.loads(blob.decode('utf-8'));registry['_registry_sha256']=hashlib.sha256(blob).hexdigest()
    assert registry['parameters']==PARAMS
    try:
        if not args.evaluate_only:preparation(registry)
        if not args.prepare_only:evaluation(registry)
    except Exception as error:
        if RUN.exists():dump(RUN/('evaluation_failure.json' if args.evaluate_only else 'preparation_failure.json'),{'error':repr(error),'traceback':traceback.format_exc()})
        raise
if __name__=='__main__':main()
