"""Independent forward scoring arithmetic and completed-output reader.

No model backend, candidate metric, candidate gate or core aggregation is imported.
Only the source/mock entry is used while this module is being developed.
"""
from pathlib import Path
from itertools import product, combinations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='2'
import hashlib
import json
import re
import numpy as np
import pandas as pd

META = ['original_row_id', 'building_id', 'meter', 'site_id', 'timestamp']
PRED = META + ['prediction_log']
TRUTH = META + ['meter_reading']
WEATHER = ['air_temperature', 'dew_temperature', 'air_temperature_mean24', 'air_temperature_mean72']
ORIGINS = ('2016-06-01', '2016-07-01', '2016-08-01')
SEEDS = (20261009, 20261010, 20261011)
ANCHOR = 'full_meter_lgb_standard_clock_context_cap9999'
BLEND = 'fixed_half_lgb_xgb_family_winners'
FORWARD_SHA = 'dad198c77e721e7a72b2df7edab5f0916f9068037a6ef09c60e86279bf157e90'
CAPACITY_SHA = '7971c72ec81bb656e1618b373d7f3d384651a4c58f4029a017a123e1c6490e9b'
WEATHER_SHA = '377a9df3e2e0c16219174be5f149ef53b75e802aa73f3f14805428f53eac6f03'
CLARIFICATION_SHA = '7aee7c946907626c8800c28f18764b005cb5650b036e98503ee0298cccba3283'
CACHES = {'train_month01_06.parquet': ('2016-01-01', '2016-07-01'),
          'dev_month07_08.parquet': ('2016-07-01', '2016-09-01'),
          'select_month09_10.parquet': ('2016-09-01', '2016-11-01')}

class ScoringError(ValueError): pass
def need(ok, message):
    if not ok: raise ScoringError(message)
def sha(blob): return hashlib.sha256(blob).hexdigest()
def valid_sha(value): return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None
def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def canonical_blob(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def stage_scope(stage):
    need(stage in ('pilot_july', 'first_seed', 'three_seed'), 'Unknown stage; final test/2017 not supported')
    return (('2016-07-01',) if stage == 'pilot_july' else ORIGINS,
            SEEDS if stage == 'three_seed' else SEEDS[:1])

def bind_identity(release_blob, expected_release_sha, audit_blob, capacity_blob):
    """Independently authenticate the same existing root binding; no new release."""
    need(valid_sha(expected_release_sha) and sha(release_blob) == expected_release_sha, 'Externally pinned root binding required')
    need(sha(capacity_blob) == CAPACITY_SHA, 'Changed capacity configuration')
    r, a, c = (json.loads(x) for x in (release_blob, audit_blob, capacity_blob))
    need(r['status'] == 'admitted_for_forward_development_binding', 'Wrong binding status')
    need(r['capacity_output_audit_sha256'] == sha(audit_blob), 'Completed capacity audit identity changed')
    need(a['status'] == 'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT', 'Capacity output audit incomplete')
    required = ['raw_targets_and_metadata_allrows_exact', 'common_clean_IDs_and_meter_partition',
                'all20_models_curve_best_rounds_save_best_checked', 'all_part_predictions_clipped_and_pooled_exact',
                'independent_metrics_rankings_and_only_fixed_blend', 'all_bound_references_and_promotion_guards_recomputed',
                'all_input_hashes_rechecked_before_output']
    need(all(a['checks'].get(k) is True for k in required), 'Required capacity checks missing')
    need((a['rows'], a['early_rows'], a['non_ES_rows']) == (3460272, 300000, 3160272), 'Unexpected capacity comparison population')
    need(r['forward_protocol_sha256'] == FORWARD_SHA and r['capacity_protocol_sha256'] == CAPACITY_SHA
         and r['weather_context_sha256'] == WEATHER_SHA, 'Protocol/helper identity changed')
    need(r['frozen_before_any_rolling_scores'] is True, 'Primary not frozen prospectively')
    need(r['family_winners'] == a['family_winners'] and set(r['family_winners']) == {'lgb', 'xgb'}, 'Fixed family winners changed')
    lgb, xgb = r['family_winners']['lgb'], r['family_winners']['xgb']
    primary = a['prospective_primary_recommendation']['model']
    need(r['primary_model'] == primary and primary in (lgb, xgb, BLEND), 'Fixed primary changed')
    families = tuple(dict.fromkeys((lgb, xgb, ANCHOR)))
    roster = {x['name']:x for x in c['candidates']}
    roster[ANCHOR] = {'backend':'lgb', 'capacity':127}
    need(set(r['recipes']) == set(families), 'Extra or absent family/reference')
    for name in families:
        need(name in roster, 'Family outside bounded search')
        b = roster[name]['backend']; params = dict(c[b+'_parameters'])
        params['num_leaves' if b == 'lgb' else 'max_depth'] = roster[name]['capacity']
        rec = r['recipes'][name]
        need(rec['backend'] == b and rec['parameters'] == params and rec['feature_count'] == 67
             and valid_sha(rec['feature_recipe_sha256']), 'Recipe changed after binding')
    need(r['recipes'][lgb]['backend'] == 'lgb' and r['recipes'][xgb]['backend'] == 'xgb', 'Backend roles changed')
    need(len({r['recipes'][n]['feature_recipe_sha256'] for n in families}) == 1, 'Unmatched feature recipes')
    return {'binding_sha256': expected_release_sha, 'capacity_audit_sha256': sha(audit_blob),
            'lgb':lgb, 'xgb':xgb, 'primary':primary, 'reference':ANCHOR,
            'primary_is_reference':primary == ANCHOR, 'unique_families':families,
            'source_sha256':r.get('source_sha256', {}), 'execution_admission':r.get('execution_admission',{}),
            'fixture_only':r.get('fixture_only') is True or a.get('fixture_only') is True}

def validate_completion(blob, expected_sha, identity, *, mock=False):
    need(valid_sha(expected_sha) and sha(blob) == expected_sha, 'Immutable stage completion hash mismatch')
    m = json.loads(blob); origins, seeds = stage_scope(m['stage'])
    prefix = 'MOCK_ONLY_' if mock else ''
    need(m['schema_version'] == 1 and m['status'] == prefix+'COMPLETE_FORWARD_PREDICTIONS'
         and m['complete'] is True and m['resource_checks_passed'] is True, 'Incomplete stage/resources')
    need(m['mock_only'] is mock and m['sealed_test_authorized'] is False
         and m['outer_targets_read'] is False,'Completion mode or outer-target boundary changed')
    need(isinstance(m['run_id'], str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', m['run_id']), 'Invalid run identity')
    for k in ('binding_sha256','capacity_audit_sha256','primary','reference','primary_is_reference'):
        need(m[k] == identity[k], 'Completion identity mismatch: '+k)
    need(tuple(m['origins']) == origins and tuple(m['seeds']) == seeds, 'Incomplete or undeclared origin/seed stage')
    need(tuple(m['unique_families']) == identity['unique_families'], 'Reference/family roster changed')
    need(m['source_sha256'] == identity['source_sha256'] and len(m['source_sha256']) > 0, 'Sources not pinned by existing binding')
    need(all(valid_sha(x) for x in m['source_sha256'].values()), 'Invalid source pin')
    expected = set(product(origins, identity['unique_families'], seeds, range(4)))
    actual = [(p['origin'],p['family'],p['seed'],p['meter']) for p in m['predictions']]
    need(len(actual) == len(set(actual)) and set(actual) == expected, 'Missing/extra/duplicate prediction partition')
    need([x['origin'] for x in m['prepared_origins']] == list(origins), 'Prepared origin list incomplete')
    for p in m['predictions']:
        need(isinstance(p['rows'], int) and p['rows'] > 0 and isinstance(p['rounds'], int)
             and 1 <= p['rounds'] <= 9999, 'Invalid row/round count')
        need(valid_sha(p['sha256']) and valid_sha(p['fit_receipt_sha256']) and p['fit_receipt_path'], 'Unpinned prediction or fit receipt')
    for o,f,meter in product(origins,identity['unique_families'],range(4)):
        need(len({p['rounds'] for p in m['predictions'] if (p['origin'],p['family'],p['meter'])==(o,f,meter)})==1,
             'Seeds must use the same pre-frozen selector round count')
    m['_completion_sha256'] = expected_sha
    return m

def sorted_meta(frame, origin, *, require_all_meters=True):
    need(len(frame) > 0 and list(frame.columns) == META and not frame.isna().any().any(), 'Empty/invalid metadata projection')
    need(origin in ORIGINS, 'No final or sealed origin support')
    for k in META[:-1]:
        need(pd.api.types.is_integer_dtype(frame[k]) and frame[k].ge(0).all(), 'Invalid integer metadata: '+k)
    need(frame.original_row_id.is_unique, 'Duplicate row ID within origin')
    need(not frame.duplicated(['building_id','meter','timestamp']).any(), 'Duplicate observed pair/time')
    need(frame.meter.isin(range(4)).all(), 'Unknown meter')
    if require_all_meters: need(set(frame.meter) == set(range(4)), 'Missing planned meter')
    need(pd.api.types.is_datetime64_any_dtype(frame.timestamp) and frame.timestamp.dt.tz is None
         and frame.timestamp.eq(frame.timestamp.dt.floor('h')).all(), 'Invalid hourly timestamp')
    start = pd.Timestamp(origin)
    need(frame.timestamp.ge(start).all() and frame.timestamp.lt(start+pd.Timedelta(days=62)).all(), 'Row outside fixed outer horizon')
    need(frame.groupby('building_id').site_id.nunique().le(1).all(), 'Building/site mapping inconsistent')
    return frame.sort_values('original_row_id').reset_index(drop=True)

def align_prediction(meta, frame):
    need(list(frame.columns) == PRED and len(frame) == len(meta), 'Wrong prediction projection/count')
    need(frame.original_row_id.is_unique, 'Repeated prediction ID')
    q = frame.sort_values('original_row_id').reset_index(drop=True)
    need(q[META].equals(meta), 'Prediction IDs/metadata differ from all raw rows')
    need(q.prediction_log.dtype == np.dtype('float32'), 'Saved seed predictions must be native float32 clipped logs')
    a = q.prediction_log.to_numpy(dtype='float64')
    need(np.isfinite(a).all() and (a >= 0).all(), 'Nonfinite or unclipped saved predictions')
    return np.maximum(a, 0)

def log_targets(raw):
    a = np.asarray(raw)
    need(a.ndim == 1 and np.issubdtype(a.dtype, np.number) and len(a)>0
         and np.isfinite(a).all() and (a >= 0).all(), 'Invalid raw native target')
    y = np.log1p(a.astype('float32')).astype('float64')
    sensitivity = np.log1p(a.astype('float64'))
    need(np.isfinite(y).all() and np.isfinite(sensitivity).all(), 'Overflow in native target transform')
    return y, sensitivity

def error_metrics(meta, y, pred, y64):
    need(len(meta)>0 and set(meta.meter)==set(range(4)) and np.isfinite(y).all() and np.isfinite(y64).all(), 'Empty/missing-meter/nonfinite metric input')
    err = np.asarray(pred,dtype='float64')-y
    need(len(err) == len(meta) and np.isfinite(err).all(), 'Invalid metric vector')
    sq = err*err; need(np.isfinite(sq).all(), 'SSE overflow')
    groups = meta[['building_id','meter','site_id']].copy()
    groups['n'] = 1; groups['sse'] = sq
    groups = groups.groupby(['building_id','meter','site_id'],as_index=False,sort=True)[['n','sse']].sum()
    meter = {str(m):float(np.sqrt(sq[meta.meter.to_numpy()==m].mean())) for m in range(4)}
    result = {'rows':len(meta),'squared_log_error_sum':float(sq.sum(dtype='float64')),
        'rmsle':float(np.sqrt(sq.mean(dtype='float64'))),
        'macro_building_meter_rmsle':float(np.sqrt(groups.sse/groups.n).mean()),
        'per_meter_rmsle':meter,'rmsle_float64_log_target_sensitivity':float(np.sqrt(np.mean((pred-y64)**2,dtype='float64')))}
    return result, groups

def basic_strata(meta, raw, y, systems, fit_meta, fit_weather, outer_weather, origin):
    """Fixed descriptive masks, including explicit empty optional strata."""
    need(list(fit_meta.columns)==META and len(fit_meta)>0 and fit_meta.original_row_id.is_unique, 'Missing prior fitting metadata')
    need(fit_meta.timestamp.ge('2016-01-01').all() and fit_meta.timestamp.lt(origin).all(), 'Prior support crosses origin')
    legacy = fit_meta.building_id.eq(1099) | (fit_meta.meter.eq(0)&fit_meta.building_id.le(104)&fit_meta.timestamp.lt('2016-05-20'))
    need(not legacy.any(), 'Unclean prior support metadata')
    need(list(fit_weather.columns)==WEATHER and list(outer_weather.columns)==WEATHER
         and len(fit_weather)==len(fit_meta) and len(outer_weather)==len(meta), 'Weather support projection not aligned')
    pairs = pd.MultiIndex.from_frame(fit_meta[['building_id','meter']])
    known = pd.MultiIndex.from_frame(meta[['building_id','meter']]).isin(pairs)
    hours = ((meta.timestamp-pd.Timestamp(origin))/pd.Timedelta(hours=1)).to_numpy(dtype='int64')
    masks={'all':np.ones(len(meta),dtype=bool),'zero':raw==0,'positive':raw>0,'known_pair':known,'cold_pair':~known,
           'horizon_1_7':hours<168,'horizon_8_30':(hours>=168)&(hours<720),'horizon_31_62':hours>=720,
           'legacy_building1099':meta.building_id.to_numpy()==1099,
           'legacy_early_electric_cohort':(meta.meter.to_numpy()==0)&(meta.building_id.to_numpy()<=104)}
    for m in range(4):masks['meter_'+str(m)]=meta.meter.to_numpy()==m
    for month in sorted(meta.timestamp.dt.month.unique()):masks['month_'+str(month)]=meta.timestamp.dt.month.to_numpy()==month
    support=[]
    for v in WEATHER:
        history=fit_meta[['site_id','meter']].copy();a=fit_weather[v].to_numpy(dtype='float64')
        history['value']=a
        bounds=history.loc[np.isfinite(a)].groupby(['site_id','meter']).value.agg(['count','min','max'])
        values=outer_weather[v].to_numpy(dtype='float64')
        aligned=bounds.reindex(pd.MultiIndex.from_frame(meta[['site_id','meter']]))
        finite=np.isfinite(values);available=aligned['count'].notna().to_numpy()
        lo=aligned['min'].to_numpy();hi=aligned['max'].to_numpy()
        wm={'missing':~finite,'unassessable':finite&~available,
            'below':finite&available&(values<lo),'above':finite&available&(values>hi),
            'within':finite&available&(values>=lo)&(values<=hi)}
        need(np.all(sum(wm.values())==1), 'Weather categories do not partition raw rows')
        for label,take in wm.items():
            masks['weather/'+v+'/'+label]=take
            for m in range(4):masks['weather/'+v+'/'+label+'/meter_'+str(m)]=take&(meta.meter.to_numpy()==m)
        for (site,meter),row in bounds.iterrows():
            support.append({'variable':v,'site_id':int(site),'meter':int(meter),'finite_training_rows':int(row['count']),
                            'minimum':float(row['min']),'maximum':float(row['max']),'degenerate':bool(row['min']==row['max'])})
    records=[]
    for name,pred in systems.items():
        err=pred-y
        for label,take in masks.items():
            n=int(take.sum());sse=float(np.sum(err[take]**2,dtype='float64'))
            records.append({'origin':origin,'system':name,'stratum':label,'rows':n,
                'zero_rows':int(((raw==0)&take).sum()),'positive_rows':int(((raw>0)&take).sum()),
                'squared_log_error_sum':sse,'rmsle':float(np.sqrt(sse/n)) if n else None,
                'mean_signed_log_residual_prediction_minus_observed':float(err[take].mean()) if n else None})
    return records,support

def equal_origin_summary(metrics, origins, system):
    rows=[metrics[o][system] for o in origins]
    need(len(rows)==len(origins) and all(r['rows']>0 for r in rows), 'Incomplete aggregation')
    return {'equal_origin_rmsle':float(np.mean([r['rmsle'] for r in rows])),
            'equal_origin_macro':float(np.mean([r['macro_building_meter_rmsle'] for r in rows])),
            'equal_origin_per_meter_rmsle':{str(m):float(np.mean([r['per_meter_rmsle'][str(m)] for r in rows])) for m in range(4)},
            'equal_origin_rmsle_float64_log_sensitivity':float(np.mean([r['rmsle_float64_log_target_sensitivity'] for r in rows]))}

def scientific_gate(summary, by_origin, identity, stage):
    p,r=identity['primary'],identity['reference']
    if stage=='pilot_july':return {'evaluated':False,'pass':False,'reasons':['Pilot is an integrity check, not a single-origin scientific selection']}
    need(set(by_origin)==set(ORIGINS), 'Scientific gate requires all three origins')
    a,b=summary[p],summary[r];den=b['equal_origin_rmsle']
    required=[q[k] for q in (a,b) for k in ('equal_origin_rmsle','equal_origin_macro')]
    required += [q['equal_origin_per_meter_rmsle'][str(m)] for q in (a,b) for m in range(4)]
    required += [by_origin[o][s]['rmsle'] for o in ORIGINS for s in (p,r)]
    need(np.isfinite(required).all() and np.asarray(required).min()>=0,'Nonfinite or negative scientific gate input')
    gain=(1-a['equal_origin_rmsle']/den) if den>0 else None
    macro_harm=a['equal_origin_macro']-b['equal_origin_macro']
    improved=sum(by_origin[o][p]['rmsle']<by_origin[o][r]['rmsle'] for o in ORIGINS)
    meter={str(m):(a['equal_origin_per_meter_rmsle'][str(m)]/b['equal_origin_per_meter_rmsle'][str(m)]-1
                  if b['equal_origin_per_meter_rmsle'][str(m)]>0 else None) for m in range(4)}
    reasons=[]
    if identity['primary_is_reference']:reasons.append('Fixed primary equals fixed reference; no superiority is possible')
    if gain is None:reasons.append('Zero reference RMSLE makes relative gain undefined')
    elif a['equal_origin_rmsle']>.99*den:reasons.append('Equal-origin gain is below 1%')
    if improved<2:reasons.append('Fewer than two of three origins improve')
    if macro_harm>0:reasons.append('Equal-origin building-meter macro worsens')
    if any(v is None for v in meter.values()):reasons.append('Zero meter reference RMSLE makes relative meter harm undefined')
    if any(a['equal_origin_per_meter_rmsle'][str(m)]>1.02*b['equal_origin_per_meter_rmsle'][str(m)] for m in range(4)):
        reasons.append('A meter equal-origin RMSLE worsens by more than 2%')
    return {'evaluated':True,'relative_gain':gain,'equal_origin_macro_harm':macro_harm,
            'origins_improved':improved,'meter_relative_harm':meter,'pass':not reasons,'reasons':reasons,
            'thresholds':{'minimum_gain':.01,'minimum_origins_improved':2,'maximum_macro_harm':0.,'maximum_meter_harm':.02}}

def paired_cluster_intervals(groups, primary, reference, *, cluster):
    """One shared whole-cluster draw across all origins and the two systems."""
    need(cluster in ('building_id','site_id'), 'Undeclared bootstrap cluster')
    ids=np.unique(np.concatenate([groups[o][reference][cluster].to_numpy() for o in ORIGINS]))
    need(len(ids)>0,'Empty cluster roster')
    arrays=[]
    for o in ORIGINS:
        a,b=groups[o][primary],groups[o][reference]
        keys=['building_id','meter','site_id','n']
        need(a[keys].equals(b[keys]),'Bootstrap groups/counts differ')
        v=b[[cluster,'n']].copy();v['ref_sse']=b.sse;v['primary_sse']=a.sse
        v['ref_macro_sum']=np.sqrt(b.sse/b.n);v['primary_macro_sum']=np.sqrt(a.sse/a.n);v['pairs']=1
        arrays.append(v.groupby(cluster).sum().reindex(ids,fill_value=0).to_numpy(dtype='float64'))
    # Column order is n, reference SSE, primary SSE, reference pair-RMSE sum,
    # primary pair-RMSE sum, pair count. Same multiplicity vector for every array.
    rng=np.random.Generator(np.random.PCG64(20261009));gains=[];macro=[];undefined=0
    for _ in range(2000):
        w=np.bincount(rng.integers(0,len(ids),len(ids)),minlength=len(ids))
        a=[w@x for x in arrays]
        if any(x[0]<=0 or x[5]<=0 for x in a):undefined+=1;continue
        ref=float(np.mean([np.sqrt(x[1]/x[0]) for x in a]));candidate=float(np.mean([np.sqrt(x[2]/x[0]) for x in a]))
        if ref<=0:undefined+=1;continue
        gains.append(1-candidate/ref);macro.append(float(np.mean([x[4]/x[5]-x[3]/x[5] for x in a])))
    complete=undefined==0
    return {'cluster':cluster,'groups':len(ids),'replicates':2000,'valid_replicates':len(gains),
        'undefined_replicates':undefined,'complete':complete,
        'relative_gain_95_interval':np.quantile(gains,[.025,.975]).tolist() if complete else None,
        'equal_origin_macro_harm_95_interval':np.quantile(macro,[.025,.975]).tolist() if complete else None,
        'scope':'Descriptive conditional intervals on reused development. Shared clusters preserve overlapping origins; no selection correction or time independence.'}

def validate_partition(frame, item):
    """Authenticate one declared meter partition before any outer target decode."""
    need(list(frame.columns)==PRED and len(frame)>0 and frame.meter.eq(item['meter']).all(),
         'Invalid meter partition')
    need(len(frame)==item['rows'],'Prediction artifact row count changed')
    return frame


def score_frames(identity, completion, truths, partitions, contexts=None):
    """Independent in-memory scorer. Readers must separately authenticate all inputs."""
    origins,seeds=stage_scope(completion['stage']);need(set(truths)==set(origins),'Raw origin coverage incomplete')
    expected=set(product(origins,identity['unique_families'],seeds,range(4)))
    need(set(partitions)==expected,'Prediction dictionary partition roster differs')
    if contexts is not None:need(set(contexts)==set(origins),'Missing fixed support context')
    canonical={};by_origin={};seed_metrics=[];groups={};strata=[];support=[];counts={}
    for o in origins:
        truth=truths[o];need(list(truth.columns)==TRUTH,'Wrong raw truth projection')
        meta=sorted_meta(truth[META],o);frame=truth.set_index('original_row_id',drop=False).loc[meta.original_row_id].reset_index(drop=True)
        raw=frame.meter_reading.to_numpy();y,y64=log_targets(raw);canonical[o]=frame
        systems={};by_origin[o]={};groups[o]={}
        for family in identity['unique_families']:
            seedpred=[]
            for seed in seeds:
                parts=[]
                for meter in range(4):
                    item=next(x for x in completion['predictions'] if (x['origin'],x['family'],x['seed'],x['meter'])==(o,family,seed,meter))
                    parts.append(validate_partition(partitions[(o,family,seed,meter)],item))
                pred=align_prediction(meta,pd.concat(parts,ignore_index=True));seedpred.append(pred)
                metric,_=error_metrics(meta,y,pred,y64);seed_metrics.append({'origin':o,'family':family,'seed':seed,**metric})
            systems[family]=np.mean(np.stack(seedpred),axis=0,dtype='float64')
        systems[BLEND]=.5*systems[identity['lgb']]+.5*systems[identity['xgb']]
        for name,pred in systems.items():by_origin[o][name],groups[o][name]=error_metrics(meta,y,pred,y64)
        counts[o]={'raw_rows':len(meta),'unique_buildings':meta.building_id.nunique(),'pairs':len(groups[o][identity['reference']]),
                   'per_meter':{str(m):int(meta.meter.eq(m).sum()) for m in range(4)}}
        if contexts is not None:
            ctx=contexts[o];need(ctx['outer_meta'].equals(meta),'Support context outer row order differs from raw rows')
            sr,sp=basic_strata(meta,raw,y,systems,ctx['fit_meta'],ctx['fit_weather'],ctx['outer_weather'],o)
            strata.extend(sr);support.extend([{'origin':o,**x} for x in sp])
    overlap={}
    for a,b in combinations(origins,2):
        left=canonical[a].set_index('original_row_id');right=canonical[b].set_index('original_row_id')
        shared=left.index.intersection(right.index)
        need(left.loc[shared].equals(right.loc[shared]),'Same raw ID differs across overlapping origins')
        overlap[a+'__'+b]=len(shared)
    names=list(identity['unique_families'])+[BLEND]
    summary={s:equal_origin_summary(by_origin,origins,s) for s in names}
    gate=scientific_gate(summary,by_origin,identity,completion['stage'])
    intervals=[]
    if completion['stage']!='pilot_july':
        intervals=[paired_cluster_intervals(groups,identity['primary'],identity['reference'],cluster=c) for c in ('building_id','site_id')]
    bootstrap_complete=all(x['complete'] for x in intervals)
    if not bootstrap_complete:
        gate['pass']=False;gate['reasons'].append('Undefined planned bootstrap replicate; no partial interval used for continuation')
    admitted=(completion['stage']=='pilot_july' or completion['stage']=='first_seed' and gate['pass']) and bootstrap_complete
    return {'schema_version':1,'status':'PASS_SCIENTIFIC_SCORING','run_id':completion['run_id'],
        'run_manifest_sha256':completion['_completion_sha256'],'binding_sha256':identity['binding_sha256'],
        'capacity_audit_sha256':identity['capacity_audit_sha256'],'source_sha256':completion['source_sha256'],
        'stage':completion['stage'],'origins':list(origins),'seeds':list(seeds),'primary':identity['primary'],
        'reference':identity['reference'],'primary_is_reference':identity['primary_is_reference'],'complete':True,
        'checks':{'all_declared_origin_family_seed_meter_partitions':True,'raw_rows_metadata_native_targets_exact':True,
            'saved_seed_predictions_finite_float32_nonnegative':True,'overlapping_raw_ids_consistent_not_deduplicated':True,
            'independent_target_transform_seed_mean_fixed_blend':True,'equal_origin_pooled_macro_meter_guard':True,
            'shared_cluster_bootstrap_complete':bootstrap_complete,'fixed_strata_complete':contexts is not None},
        'scientific_gate':gate,'admitted':bool(admitted),
        'admission_scope':('complete_first_seed_origins' if completion['stage']=='pilot_july' and admitted else
                           'additional_seeds' if completion['stage']=='first_seed' and admitted else 'none'),
        'reason':('Pilot integrity passed; single-origin performance does not select models' if completion['stage']=='pilot_july' else
                  'Fixed first-seed continuation gate passed' if admitted else
                  'Three-seed summary never authorizes a test or further fit' if completion['stage']=='three_seed' else '; '.join(gate['reasons'])),
        'origin_counts':counts,'overlap_row_counts':overlap,'equal_origin_metrics':summary,'origin_metrics':by_origin,
        'individual_seed_metrics':seed_metrics,'primary_reference_intervals':intervals,'strata':strata,'weather_training_support':support,
        'execution_authorized':False,'sealed_test_authorized':False,
        'limitations':['Reused development; no new literature-wide superiority, independent-season proof or novel algorithm claim.',
                       'Observed weather is supplied; this is not an operational forecast with archived weather forecasts.',
                       'Three seeds are model replicates, not independent datasets. Final Nov-Dec and 2017 are unsupported.']}

def safe_child(root, relative):
    root=Path(root).resolve();rel=Path(relative)
    need(not rel.is_absolute() and '..' not in rel.parts, 'Artifact path must stay inside its immutable run/prepared directory')
    out=(root/rel).resolve();need(out.is_relative_to(root),'Artifact escapes its run directory')
    return out

def _verify_expected(expected, verifier):
    for path,digest in expected.items():
        need(valid_sha(digest) and verifier(Path(path))==digest,'Input/source hash mismatch: '+str(path))

def score_completed_stage(research_root, run_root, completion_manifest_path, expected_completion_sha256,
                          binding_blob, expected_binding_sha256, capacity_audit_blob, *,
                          parquet_reader=pd.read_parquet, bytes_reader=lambda p:Path(p).read_bytes(),
                          verifier=file_sha, mock=False):
    """Completed-output adapter, with all artifact hashes checked before target read.

    The same externally pinned root binding supplies source_sha256. It must pin
    this scorer/config, source helpers, protocols and authorized cache bytes.
    Hashing is byte integrity checking, not analytical decoding of extra columns.
    This source task exercises only injected synthetic readers.
    """
    research=Path(research_root).resolve();run=Path(run_root).resolve()
    path=Path(completion_manifest_path).resolve();need(path.is_relative_to(run),'Completion manifest outside run')
    # Small control bytes only before successful existing-root authentication.
    capacity_path=research/'stage3/capacity_search/protocol.json'
    identity=bind_identity(binding_blob,expected_binding_sha256,capacity_audit_blob,bytes_reader(capacity_path))
    admission=identity['execution_admission']
    need(admission.get('authorized') is True and admission.get('mode')==('mock_only' if mock else 'real')
         and admission.get('threads')==2 and admission.get('gpu') is False
         and admission.get('sealed_test_authorized') is False,'Existing root execution admission is absent or mismatched')
    if not mock:need(not identity['fixture_only'],'Synthetic capacity/binding fixtures cannot authorize actual scoring')
    m=validate_completion(bytes_reader(path),expected_completion_sha256,identity,mock=mock)
    pins={str(Path(p).resolve()):h for p,h in m['source_sha256'].items()}
    need(len(pins)==len(m['source_sha256']), 'Ambiguous source pin paths')
    fixed={research/'stage3/forward_validation_plan/protocol_draft_v2.json':FORWARD_SHA,
           capacity_path:CAPACITY_SHA,
           research/'stage3/forward_validation_plan/weather_context_v2.py':WEATHER_SHA,
           research/'stage3/forward_validation_runner/root_execution_clarifications_v1.json':CLARIFICATION_SHA}
    for p,h in fixed.items():need(pins.get(str(p.resolve()))==h,'Missing or changed frozen protocol/helper pin')
    for p in [Path(__file__).resolve(),Path(__file__).resolve().with_name('scoring_config.json')]:
        need(str(p) in pins,'Scorer/config not pinned by root binding')
    origins,seeds=stage_scope(m['stage'])
    caches=[]
    for name,(lo,hi) in CACHES.items():
        if any(pd.Timestamp(lo)<pd.Timestamp(o)+pd.Timedelta(days=62) and pd.Timestamp(hi)>pd.Timestamp(o) for o in origins):
            cp=research/'data_cache'/name;need(str(cp.resolve()) in pins,'Raw cache not pinned before scoring');caches.append(cp)
    expected=dict(pins);expected[str(path)]=expected_completion_sha256
    _verify_expected(expected,verifier)
    prepared={};predpaths={};fit_receipts={}
    for entry in m['prepared_origins']:
        pp=safe_child(run,entry['manifest_path']);expected[str(pp)]=entry['manifest_sha256']
        need(verifier(pp)==entry['manifest_sha256'],'Prepared manifest hash mismatch')
        pm=json.loads(bytes_reader(pp))
        need(pm['origin']==entry['origin'] and pm['binding_sha256']==identity['binding_sha256'],'Prepared origin/binding changed')
        prefix='MOCK_ONLY_' if mock else ''
        need(pm['schema_version']==1 and pm['status']==prefix+'COMPLETE_PREPARED_ORIGIN'
             and pm['complete'] is True and pm['mock_only'] is mock and pm['outer_targets_stored'] is False
             and pm['capacity_audit_sha256']==identity['capacity_audit_sha256']
             and pm['source_sha256']==m['source_sha256'],'Prepared integrity/source/mode incomplete')
        roles={}
        for role in ('score_raw','full_refit'):
            rr=pm['roles'][role];need(isinstance(rr['rows'],int) and rr['rows']>0,'Empty prepared role')
            if role=='score_raw':need(rr.get('target') is None,'Outer target artifact must not exist')
            roles[role]={'rows':rr['rows']}
            for kind in ('metadata','features'):
                a=rr[kind];ap=safe_child(pp.parent,a['path']);expected[str(ap)]=a['sha256'];roles[role][kind]=ap
        prepared[entry['origin']]=roles
    for item in m['predictions']:
        key=(item['origin'],item['family'],item['seed'],item['meter'])
        predpaths[key]=safe_child(run,item['path']);expected[str(predpaths[key])]=item['sha256']
        rp=safe_child(run,item['fit_receipt_path']);expected[str(rp)]=item['fit_receipt_sha256'];fit_receipts[key]=rp
    _verify_expected(expected,verifier)
    for key,rp in fit_receipts.items():
        rr=json.loads(bytes_reader(rp));o,f,s,meter=key
        prefix='MOCK_ONLY_' if mock else ''
        need(rr['status']==prefix+'COMPLETED_FIXED_ROUND_REFIT','Fit receipt is not a completed fixed-round refit')
        need((rr['origin'],rr['family'],rr['seed'],rr['meter'])==key,'Fit receipt identity differs')
        need(rr['outer_targets_available'] is False and rr['model_serialization_roundtrip_passed'] is True
             and rr['source_pins_unchanged'] is True and rr['cpu_threads']==2 and rr['GPU_used'] is False,'Fit integrity/resource check failed')
        need(rr['source_sha256']==m['source_sha256'] and rr['real_model_fit_executed'] is (not mock),'Mock/real or source receipt mismatch')
        item=next(x for x in m['predictions'] if (x['origin'],x['family'],x['seed'],x['meter'])==key)
        need(rr['rounds']==item['rounds'] and rr['prediction_rows']==item['rows'],'Fit rounds/row count mismatch')
        need(isinstance(rr['train_rows'],int) and rr['train_rows']>0,'Refit has no declared training rows')
    partitions={k:parquet_reader(p,columns=PRED) for k,p in predpaths.items()}
    for item in m['predictions']:
        key=(item['origin'],item['family'],item['seed'],item['meter'])
        validate_partition(partitions[key],item)
    contexts={};truths={}
    for o in origins:
        roles=prepared[o];ctx={}
        for role,prefix in [('score_raw','outer'),('full_refit','fit')]:
            meta=parquet_reader(roles[role]['metadata'],columns=META)
            weather=parquet_reader(roles[role]['features'],columns=WEATHER)
            need(list(meta.columns)==META and list(weather.columns)==WEATHER
                 and len(meta)==len(weather)==roles[role]['rows'],'Prepared role projection/count mismatch')
            # Preserve the positional relation to weather feature rows before sorting by ID.
            need(meta.original_row_id.is_unique,'Repeated prepared metadata ID')
            order=np.argsort(meta.original_row_id.to_numpy(),kind='stable')
            ctx[prefix+'_meta']=meta.iloc[order].reset_index(drop=True)
            ctx[prefix+'_weather']=weather.iloc[order].reset_index(drop=True)
        contexts[o]=ctx
    # Any prediction/prepared schema errors should be caught before decoding targets.
    for o in origins:
        meta=sorted_meta(contexts[o]['outer_meta'],o)
        for f,s in product(identity['unique_families'],seeds):
            align_prediction(meta,pd.concat([partitions[(o,f,s,meter)] for meter in range(4)],ignore_index=True))
    _verify_expected(expected,verifier)
    # Native labels are first analytically decoded here, after the complete stage
    # has been authenticated. Only declared raw outer periods are projected.
    for o in origins:
        start=pd.Timestamp(o);end=start+pd.Timedelta(days=62);blocks=[]
        for cp in caches:
            a,b=CACHES[cp.name];lo=max(start,pd.Timestamp(a));hi=min(end,pd.Timestamp(b))
            if lo>=hi:continue
            q=parquet_reader(cp,columns=TRUTH,filters=[('timestamp','>=',lo),('timestamp','<',hi)])
            need(list(q.columns)==TRUTH and q.timestamp.ge(lo).all() and q.timestamp.lt(hi).all(),'Raw reader ignored exact columns or horizon filter')
            blocks.append(q)
        need(bool(blocks),'No raw outer cache block');truths[o]=pd.concat(blocks,ignore_index=True)
    result=score_frames(identity,m,truths,partitions,contexts)
    _verify_expected(expected,verifier)
    result['checks'].update({'all_input_source_hashes_before_decode_and_after_scoring':True,
                            'completed_fixed_round_fit_receipts_verified':True,
                            'all_raw_truth_loaded_independently_after_predictions_frozen':True})
    result['input_sha256']=expected
    if mock:
        result['status']='MOCK_ONLY_'+result['status']
        result['mock_decision_not_executable']=True
    return result

def save_new_report(report, destination):
    """Caller must use a fresh stage-specific tag; never mutate a prior receipt."""
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    # End-of-read check in score_completed_stage is repeated immediately before
    # actual output. Mock report writers never use actual input paths.
    if not report['status'].startswith('MOCK_ONLY_'):
        need('input_sha256' in report,'Pure arithmetic result cannot be published as authenticated scoring')
        _verify_expected(report['input_sha256'],file_sha)
    with (destination/'scoring_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    return {'path':str(destination/'scoring_receipt.json'),'sha256':file_sha(destination/'scoring_receipt.json')}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description='Score a fully completed admitted forward stage; never supports Nov-Dec/2017')
    ap.add_argument('--research-root',required=True);ap.add_argument('--run-root',required=True)
    ap.add_argument('--completion',required=True);ap.add_argument('--completion-sha256',required=True)
    ap.add_argument('--binding',required=True);ap.add_argument('--binding-sha256',required=True)
    ap.add_argument('--capacity-audit',required=True);ap.add_argument('--output-dir',required=True)
    args=ap.parse_args()
    result=score_completed_stage(args.research_root,args.run_root,args.completion,args.completion_sha256,
        Path(args.binding).read_bytes(),args.binding_sha256,Path(args.capacity_audit).read_bytes())
    saved=save_new_report(result,args.output_dir)
    print(json.dumps({'status':result['status'],'stage':result['stage'],'admitted':result['admitted'],**saved}))
