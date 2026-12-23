"""Small scalar/in-memory reader oracles; never reads actual caches or models."""
from pathlib import Path
from itertools import product
import argparse, copy, hashlib, json, math, re, sys
import numpy as np
import pandas as pd
import score_forward as s

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
def rejected(fn):
    try:fn()
    except (s.ScoringError,KeyError,TypeError,ValueError):return True
    raise AssertionError('Invalid input unexpectedly accepted')
def blob(x):return s.canonical_blob(x)
def make_binding(source_pins):
    cfgbytes=(RESEARCH/'stage3/capacity_search/protocol.json').read_bytes();cfg=json.loads(cfgbytes)
    winners={'lgb':'full_clock_lgb63','xgb':'full_clock_xgb6'}
    checks={k:True for k in ['raw_targets_and_metadata_allrows_exact','common_clean_IDs_and_meter_partition','all20_models_curve_best_rounds_save_best_checked','all_part_predictions_clipped_and_pooled_exact','independent_metrics_rankings_and_only_fixed_blend','all_bound_references_and_promotion_guards_recomputed','all_input_hashes_rechecked_before_output']}
    audit={'status':'PASS_COMPLETED_CAPACITY_OUTPUT_AUDIT','checks':checks,'rows':3460272,'early_rows':300000,'non_ES_rows':3160272,'family_winners':winners,'prospective_primary_recommendation':{'model':winners['xgb']}}
    recipes={}
    for name,back,cap in [(winners['lgb'],'lgb',63),(winners['xgb'],'xgb',6),(s.ANCHOR,'lgb',127)]:
        p=dict(cfg[back+'_parameters']);p['num_leaves' if back=='lgb' else 'max_depth']=cap
        recipes[name]={'backend':back,'parameters':p,'feature_count':67,'feature_recipe_sha256':'f'*64}
    release={'status':'admitted_for_forward_development_binding','capacity_output_audit_sha256':s.sha(blob(audit)),'forward_protocol_sha256':s.FORWARD_SHA,'capacity_protocol_sha256':s.CAPACITY_SHA,'weather_context_sha256':s.WEATHER_SHA,'frozen_before_any_rolling_scores':True,'family_winners':winners,'primary_model':winners['xgb'],'recipes':recipes,'source_sha256':source_pins,'fixture_only':True,'execution_admission':{'authorized':True,'mode':'mock_only','threads':2,'gpu':False,'sealed_test_authorized':False}}
    rb=blob(release);ab=blob(audit)
    return s.bind_identity(rb,s.sha(rb),ab,cfgbytes),rb,ab,cfgbytes

def metadata_universe():
    records=[];rid=0
    for time in ['2016-06-02','2016-07-02','2016-08-01','2016-09-02']:
        for b in [200,201]:
            for meter in range(4):
                records.append([rid,b,meter,b-200,pd.Timestamp(time),np.float32(0)]);rid+=1
    return pd.DataFrame(records,columns=s.TRUTH)

def make_fixture(stage='first_seed'):
    identity,rb,ab,cb=make_binding({'synthetic_control':'a'*64});origins,seeds=s.stage_scope(stage)
    universe=metadata_universe();truths={};parts={};items=[];contexts={}
    for o in origins:
        start=pd.Timestamp(o);q=universe.loc[(universe.timestamp>=start)&(universe.timestamp<start+pd.Timedelta(days=62))].copy().reset_index(drop=True);truths[o]=q
        factor=s.ORIGINS.index(o)+1
        for f,seed,m in product(identity['unique_families'],seeds,range(4)):
            p=q.loc[q.meter==m,s.META].copy()
            weight=.75 if f==identity['lgb'] else .5 if f==identity['xgb'] else 1.
            # Equal 3-seed mean reproduces the same scalar; all saved values are clipped.
            seedscale={20261009:1.,20261010:.5,20261011:1.5}[seed] if stage=='three_seed' else 1.
            p['prediction_log']=np.float32(weight*factor*seedscale);parts[(o,f,seed,m)]=p.sample(frac=1,random_state=m)
            items.append({'origin':o,'family':f,'seed':seed,'meter':m,'path':f'pred/{o}/{f}/{seed}/{m}.parquet','sha256':'b'*64,'rows':len(p),'rounds':10,'fit_receipt_path':f'fit/{o}/{f}/{seed}/{m}.json','fit_receipt_sha256':'c'*64})
        fit=q.iloc[:8][s.META].copy();fit.timestamp=pd.Timestamp(o)-pd.Timedelta(days=1);fit.original_row_id+=1000
        weather=pd.DataFrame({v:np.tile([0.,1.],len(q)//2).astype('float32') for v in s.WEATHER})
        fw=pd.DataFrame({v:np.ones(len(fit),dtype='float32') for v in s.WEATHER})
        contexts[o]={'fit_meta':fit.reset_index(drop=True),'fit_weather':fw,'outer_meta':q[s.META].reset_index(drop=True),'outer_weather':weather}
    m={'schema_version':1,'status':'MOCK_ONLY_COMPLETE_FORWARD_PREDICTIONS','run_id':'synthetic_only','binding_sha256':identity['binding_sha256'],'capacity_audit_sha256':identity['capacity_audit_sha256'],'stage':stage,'origins':list(origins),'seeds':list(seeds),'primary':identity['primary'],'reference':s.ANCHOR,'primary_is_reference':False,'unique_families':list(identity['unique_families']),'source_sha256':identity['source_sha256'],'resource_checks_passed':True,'complete':True,'mock_only':True,'sealed_test_authorized':False,'outer_targets_read':False,'prepared_origins':[{'origin':o,'manifest_path':o+'/prepared.json','manifest_sha256':'d'*64} for o in origins],'predictions':items}
    m=s.validate_completion(blob(m),s.sha(blob(m)),identity,mock=True)
    return identity,m,truths,parts,contexts

def gated_reader_fixture():
    identity,m,truths,parts,contexts=make_fixture()
    research=(HERE/'virtual_research_no_real_data').resolve();run=(HERE/'virtual_run_no_real_data').resolve()
    contents={};frames={};pins={};events=[]
    actual_small={
      'stage3/capacity_search/protocol.json':RESEARCH/'stage3/capacity_search/protocol.json',
      'stage3/forward_validation_plan/protocol_draft_v2.json':RESEARCH/'stage3/forward_validation_plan/protocol_draft_v2.json',
      'stage3/forward_validation_plan/weather_context_v2.py':RESEARCH/'stage3/forward_validation_plan/weather_context_v2.py',
      'stage3/forward_validation_runner/root_execution_clarifications_v1.json':RESEARCH/'stage3/forward_validation_runner/root_execution_clarifications_v1.json'}
    for rel,actual in actual_small.items():contents[str(research/rel)]=actual.read_bytes();pins[str(research/rel)]=s.sha(contents[str(research/rel)])
    for actual in [Path(s.__file__).resolve(),HERE/'scoring_config.json']:
        contents[str(actual)]=actual.read_bytes();pins[str(actual)]=s.sha(contents[str(actual)])
    for name,(lo,hi) in s.CACHES.items():
        path=str(research/'data_cache'/name);universe=metadata_universe()
        frames[path]=universe.loc[(universe.timestamp>=lo)&(universe.timestamp<hi)].copy();contents[path]=('SYNTHETIC_CACHE_'+name).encode();pins[path]=s.sha(contents[path])
    identity,rb,ab,cb=make_binding(pins)
    m.update({'binding_sha256':identity['binding_sha256'],'capacity_audit_sha256':identity['capacity_audit_sha256'],'source_sha256':pins});m.pop('_completion_sha256')
    for entry in m['prepared_origins']:
        o=entry['origin'];pm={'schema_version':1,'status':'MOCK_ONLY_COMPLETE_PREPARED_ORIGIN','complete':True,'mock_only':True,'outer_targets_stored':False,'capacity_audit_sha256':identity['capacity_audit_sha256'],'source_sha256':pins,'origin':o,'binding_sha256':identity['binding_sha256'],'roles':{}}
        for role,prefix in [('full_refit','fit'),('score_raw','outer')]:
            rr={'rows':len(contexts[o][prefix+'_meta']),'target':None if role=='score_raw' else {'path':'POISON_TARGET_NEVER_READ.npy'}}
            for kind,key in [('metadata',prefix+'_meta'),('features',prefix+'_weather')]:
                rel=role+'_'+kind+'.parquet';path=str(run/o/rel)
                frames[path]=contexts[o][key].copy();contents[path]=('SYNTHETIC_PREP_'+o+rel).encode();rr[kind]={'path':rel,'sha256':s.sha(contents[path]),'bytes':len(contents[path])}
            pm['roles'][role]=rr
        contents[str(run/entry['manifest_path'])]=blob(pm);entry['manifest_sha256']=s.sha(blob(pm))
    for item in m['predictions']:
        key=(item['origin'],item['family'],item['seed'],item['meter']);pp=str(run/item['path']);frames[pp]=parts[key].copy();contents[pp]=('SYNTHETIC_PRED_'+str(key)).encode();item['sha256']=s.sha(contents[pp])
        rr={'status':'MOCK_ONLY_COMPLETED_FIXED_ROUND_REFIT','origin':key[0],'family':key[1],'seed':key[2],'meter':key[3],'outer_targets_available':False,'model_serialization_roundtrip_passed':True,'source_pins_unchanged':True,'cpu_threads':2,'GPU_used':False,'source_sha256':pins,'real_model_fit_executed':False,'rounds':10,'prediction_rows':item['rows'],'train_rows':2}
        contents[str(run/item['fit_receipt_path'])]=blob(rr);item['fit_receipt_sha256']=s.sha(blob(rr))
    completion=run/'completion_manifest.json';contents[str(completion)]=blob(m)
    def reader(path,columns,filters=None):
        key=str(path);events.append({'reader':'parquet','path':key,'columns':list(columns),'filters':str(filters)})
        assert key in frames and 'POISON' not in key
        q=frames[key].copy()
        for c,op,v in filters or []:
            assert c=='timestamp' and op in ('>=','<')
            q=q.loc[q[c]>=v] if op=='>=' else q.loc[q[c]<v]
        return q[list(columns)].copy()
    def readbytes(path):
        key=str(path);events.append({'reader':'bytes','path':key});assert key in contents
        return contents[key]
    def verifier(path):
        key=str(path);events.append({'reader':'hash','path':key});assert key in contents
        return s.sha(contents[key])
    kwargs=dict(research_root=research,run_root=run,completion_manifest_path=completion,expected_completion_sha256=s.sha(contents[str(completion)]),binding_blob=rb,expected_binding_sha256=s.sha(rb),capacity_audit_blob=ab,parquet_reader=reader,bytes_reader=readbytes,verifier=verifier,mock=True)
    return kwargs,contents,frames,events,m

def run_checks():
    checks={}
    identity,m,truths,parts,contexts=make_fixture()
    result=s.score_frames(identity,m,truths,parts,contexts)
    ref=result['equal_origin_metrics'][s.ANCHOR];primary=result['equal_origin_metrics'][identity['primary']]
    assert ref['equal_origin_rmsle']==2 and ref['equal_origin_macro']==2 and primary['equal_origin_rmsle']==1
    assert result['scientific_gate']['pass'] and result['admitted'] and result['scientific_gate']['relative_gain']==.5
    assert [result['origin_counts'][o]['raw_rows'] for o in s.ORIGINS]==[24,16,16]
    assert list(result['overlap_row_counts'].values())==[16,8,8]
    for c in result['primary_reference_intervals']:np.testing.assert_allclose(c['relative_gain_95_interval'],[.5,.5],atol=1e-15)
    checks['scalar_RMSLE_macro_equal_origin_meter_and_overlap_retention']=True

    # The sensitivity oracle starts from the raw native number, not rounded log.
    raw=np.array([0.,1.,123456.789],dtype='float64');y,y64=s.log_targets(raw)
    assert y.dtype==np.float64 and np.array_equal(y,np.log1p(raw.astype('float32')).astype('float64'))
    np.testing.assert_allclose(y64,np.array([math.log1p(float(x)) for x in raw]),rtol=0,atol=2e-15)
    assert y[-1]!=y64[-1]
    for invalid in [np.array([np.nan]),np.array([-1.]),np.array([np.inf]),np.array([])]:rejected(lambda invalid=invalid:s.log_targets(invalid))
    checks['native_float32_target_and_independent_raw_float64_sensitivity']=True

    seed_fixture=make_fixture('three_seed');r3=s.score_frames(*seed_fixture)
    assert r3['scientific_gate']['pass'] and r3['admitted'] is False and r3['admission_scope']=='none'
    assert r3['equal_origin_metrics'][identity['primary']]['equal_origin_rmsle']==1
    assert r3['equal_origin_metrics'][s.BLEND]['equal_origin_rmsle']==1.25
    assert len(r3['individual_seed_metrics'])==27
    first_key=next(iter(parts));bad=copy.deepcopy(parts);bad[first_key].iloc[0,bad[first_key].columns.get_loc('prediction_log')]=-1
    rejected(lambda:s.score_frames(identity,m,truths,bad,contexts))
    checks['all_three_clipped_seed_means_fixed_half_blend_no_seed_selection']=True

    pilot=s.score_frames(*make_fixture('pilot_july'))
    assert pilot['admitted'] and pilot['scientific_gate']['evaluated'] is False and pilot['primary_reference_intervals']==[]
    assert pilot['admission_scope']=='complete_first_seed_origins'
    for stage in ['final','2016-11-01','2017']:rejected(lambda stage=stage:s.stage_scope(stage))
    for key in ['complete','resource_checks_passed']:
        mm=copy.deepcopy(m);mm[key]=False;rejected(lambda mm=mm:s.validate_completion(blob(mm),s.sha(blob(mm)),identity,mock=True))
    mm=copy.deepcopy(m);mm['predictions'].pop();rejected(lambda:s.validate_completion(blob(mm),s.sha(blob(mm)),identity,mock=True))
    checks['pilot_integrity_only_complete_stages_and_no_sealed_support']=True

    # Direct scalar threshold oracles isolate equality from ratio rounding.
    ss=copy.deepcopy(result['equal_origin_metrics']);oo=copy.deepcopy(result['origin_metrics'])
    pp=identity['primary'];ss[pp]=copy.deepcopy(ss[s.ANCHOR]);ss[pp]['equal_origin_rmsle']=.99*ss[s.ANCHOR]['equal_origin_rmsle']
    for meter in range(4):ss[pp]['equal_origin_per_meter_rmsle'][str(meter)]=1.02*ss[s.ANCHOR]['equal_origin_per_meter_rmsle'][str(meter)]
    assert s.scientific_gate(ss,oo,identity,'first_seed')['pass']
    ss[pp]['equal_origin_macro']+=1e-6;assert not s.scientific_gate(ss,oo,identity,'first_seed')['pass']
    ss[pp]['equal_origin_macro']-=1e-6;ss[pp]['equal_origin_per_meter_rmsle']['3']+=1e-5;assert not s.scientific_gate(ss,oo,identity,'first_seed')['pass']
    ss[pp]['equal_origin_rmsle']=float('nan');rejected(lambda:s.scientific_gate(ss,oo,identity,'first_seed'))
    zz=copy.deepcopy(result['equal_origin_metrics']);zz[s.ANCHOR]['equal_origin_rmsle']=0;zz[s.ANCHOR]['equal_origin_per_meter_rmsle']['0']=0
    zero=s.scientific_gate(zz,oo,identity,'first_seed');assert zero['relative_gain'] is None and zero['meter_relative_harm']['0'] is None and not zero['pass']
    same=dict(identity,primary=s.ANCHOR,primary_is_reference=True);assert not s.scientific_gate(result['equal_origin_metrics'],oo,same,'first_seed')['pass']
    checks['exact_thresholds_macro_and_meter_harm_zero_reference_identity_and_NaN_fail_closed']=True

    # Independent enumeration of all possible multiplicities for two clusters.
    groups={};rr=np.array([[1.,3.],[4.,2.],[1.,5.]]);ppv=np.array([[.8,3.3],[4.8,1.8],[.8,5.5]])
    for j,o in enumerate(s.ORIGINS):
        groups[o]={}
        for label,error in [('r',rr[j]),('p',ppv[j])]:
            groups[o][label]=pd.DataFrame({'building_id':[1,2],'meter':[0,0],'site_id':[1,2],'n':[1,1],'sse':error**2})
    oracle=[];mac=[]
    for w in ([2,0],[1,1],[0,2]):
        re=[math.sqrt(sum(float(w[k])*rr[j,k]**2 for k in range(2))/2) for j in range(3)]
        pe=[math.sqrt(sum(float(w[k])*ppv[j,k]**2 for k in range(2))/2) for j in range(3)]
        oracle.append(1-sum(pe)/sum(re));mac.append(sum(sum(w[k]*(ppv[j,k]-rr[j,k]) for k in range(2))/2 for j in range(3))/3)
    for cluster in ('building_id','site_id'):
        ci=s.paired_cluster_intervals(groups,'p','r',cluster=cluster)
        np.testing.assert_allclose(ci['relative_gain_95_interval'],[min(oracle),max(oracle)],rtol=0,atol=1e-14)
        np.testing.assert_allclose(ci['equal_origin_macro_harm_95_interval'],[min(mac),max(mac)],rtol=0,atol=1e-14)
    checks['independent_scalar_cluster_enumeration_shared_across_origins_and_systems']=True

    for corruption in ['duplicate','missing','nan','wrongmeta']:
        bad=copy.deepcopy(parts);q=bad[first_key]
        if corruption=='duplicate':q.iloc[1,q.columns.get_loc('original_row_id')]=q.iloc[0].original_row_id
        elif corruption=='missing':bad[first_key]=q.iloc[1:].copy()
        elif corruption=='nan':q.iloc[0,q.columns.get_loc('prediction_log')]=np.nan
        else:q.iloc[0,q.columns.get_loc('site_id')]=25
        rejected(lambda bad=bad:s.score_frames(identity,m,truths,bad,contexts))
    badtruth=copy.deepcopy(truths);o='2016-07-01';badtruth[o].loc[0,'meter_reading']=1
    rejected(lambda:s.score_frames(identity,m,badtruth,parts,contexts))
    checks['raw_ID_metadata_meter_partition_missing_NaN_overlap_conflict_rejected']=True
    optional=[x for x in result['strata'] if x['stratum']=='positive']
    assert optional and all(x['rows']==0 and x['rmsle'] is None for x in optional)
    assert all(x['rows']==x['zero_rows']+x['positive_rows'] for x in result['strata'])
    ctx=copy.deepcopy(contexts['2016-06-01']);meta=ctx['outer_meta'];keep=ctx['fit_meta'].site_id.eq(0)
    fm=ctx['fit_meta'].loc[keep].reset_index(drop=True);fw=ctx['fit_weather'].loc[keep].reset_index(drop=True)
    ow=ctx['outer_weather'].copy();ow.loc[0,s.WEATHER]=np.nan;ow.loc[2,s.WEATHER]=2.
    st,_=s.basic_strata(meta,np.zeros(len(meta)),np.zeros(len(meta)),{'x':np.ones(len(meta))},fm,fw,ow,'2016-06-01')
    for variable in s.WEATHER:
        subset=[x for x in st if x['stratum'].startswith('weather/'+variable+'/') and '/meter_' not in x['stratum']]
        assert sum(x['rows'] for x in subset)==len(meta) and all(x['rows']>0 for x in subset)
    checks['fixed_strata_empty_optional_is_explicit_unknown_weather_not_zero']=True

    kw,contents,frames,events,manifest=gated_reader_fixture()
    gated=s.score_completed_stage(**kw)
    assert gated['status']=='MOCK_ONLY_PASS_SCIENTIFIC_SCORING' and gated['checks']['all_input_source_hashes_before_decode_and_after_scoring']
    target_reads=[i for i,x in enumerate(events) if x['reader']=='parquet' and 'meter_reading' in x['columns']]
    pred_reads=[i for i,x in enumerate(events) if x['reader']=='parquet' and 'prediction_log' in x['columns']]
    assert target_reads and min(target_reads)>max(pred_reads)
    assert not any('POISON_TARGET' in x['path'] for x in events)
    event_count=len(events);broken=dict(kw,expected_completion_sha256='0'*64);rejected(lambda:s.score_completed_stage(**broken))
    assert not any(x['reader']=='parquet' for x in events[event_count:])
    unadmitted=json.loads(kw['binding_blob']);unadmitted['execution_admission']['authorized']=False
    event_count=len(events);badblob=blob(unadmitted)
    rejected(lambda:s.score_completed_stage(**dict(kw,binding_blob=badblob,expected_binding_sha256=s.sha(badblob))))
    assert not any(x['reader']=='parquet' for x in events[event_count:])
    # Equal-size meter partitions can be swapped without changing their pooled
    # metadata. Reject that manifest-identity error before decoding outer labels.
    pair=[str(kw['run_root']/item['path']) for item in manifest['predictions'][:2]]
    assert len(frames[pair[0]])==len(frames[pair[1]])
    frames[pair[0]],frames[pair[1]]=frames[pair[1]],frames[pair[0]]
    event_count=len(events);rejected(lambda:s.score_completed_stage(**kw))
    assert not any(x['reader']=='parquet' and 'meter_reading' in x['columns'] for x in events[event_count:])
    frames[pair[0]],frames[pair[1]]=frames[pair[1]],frames[pair[0]]
    firstpath=next(k for k in frames if '/pred/' in k.replace('\\','/'));contents[firstpath]+=b'changed'
    event_count=len(events);rejected(lambda:s.score_completed_stage(**kw));assert not any(x['reader']=='parquet' for x in events[event_count:])
    checks['injected_reader_complete_hash_gate_before_target_projection_and_after_scores']=True
    assert not any(name in sys.modules for name in ['lightgbm','xgboost','catboost'])
    return {'status':'PASS_SYNTHETIC_ONLY_NOT_EXECUTION_ADMISSION','checks':checks,'check_count':len(checks),
        'source_sha256':{p.name:s.sha(p.read_bytes()) for p in [Path(s.__file__),HERE/'scoring_config.json',Path(__file__)]},
        'scalar_first_seed_summary':result['equal_origin_metrics'],
        'synthetic_reader_calls':len([x for x in events if x['reader']=='parquet']),
        'actual_cache_prediction_feature_or_model_reads':0,'model_backends_imported':False,'real_model_fits':0,'test_unlock':False}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',args.tag)
    out=HERE/args.tag;out.mkdir(exist_ok=False)
    try:
        result=run_checks();(out/'checks.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps({'status':result['status'],'check_count':result['check_count'],'receipt':str(out/'checks.json')}))
    except Exception as e:
        (out/'failure.json').write_text(json.dumps({'status':'FAILED_SYNTHETIC_ONLY','error':repr(e),'actual_data_reads':0},indent=2)+'\n',encoding='utf-8')
        raise
