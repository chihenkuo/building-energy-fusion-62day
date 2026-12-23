"""Mock API wiring only. Never import or fit any actual ML backend."""
from pathlib import Path
import os, sys
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse, ast, copy, datetime, importlib.util, json, types
import numpy as np
import pandas as pd
import forward_core as core
import preparation_adapter as prep
import estimator_adapter as est
from synthetic_checks import fixture, bind, rejects

HERE=Path(__file__).resolve().parent; RESEARCH=HERE.parents[1]
CALLS=[]
HISTORY=[3.,2.,1.]+[1.]+[2.]*59

class MockLGBBooster:
    def __init__(self,model_str=None,rounds=3,names=None):
        self.record=json.loads(model_str) if model_str else {'rounds':rounds,'names':names,'marker':'mock only / UTF8 測試'}
    def num_trees(self):return self.record['rounds']
    def feature_name(self):return self.record['names']
    def model_to_string(self,num_iteration):
        assert num_iteration==self.num_trees();return json.dumps(self.record,ensure_ascii=False)
    def predict(self,x,*,num_iteration,num_threads):
        assert num_iteration==self.num_trees() and num_threads==2;return np.ones(len(x))

class MockRegressor:
    def __init__(self,**params):self.params=params
    def fit(self,x,y,**kwargs):
        CALLS.append(('lgb',copy.deepcopy(self.params),set(kwargs),len(x),len(y)))
        selector='eval_set' in kwargs
        if selector:
            assert self.params['random_state']==core.SEEDS[0] and len(kwargs['eval_set'])==1
            self.evals_result_={'valid_0':{'rmsle_clipped':HISTORY}};self.best_iteration_=3
        else:assert set(kwargs)=={'callbacks'}
        for cb in kwargs['callbacks']:
            if callable(cb):cb(types.SimpleNamespace(iteration=0))
        self.booster_=MockLGBBooster(rounds=3 if selector else self.params['n_estimators'],names=list(x.columns))
        return self
    def predict(self,x,**kwargs):return self.booster_.predict(x,**kwargs)

LGB=types.SimpleNamespace(_synthetic_mock=True,__version__='4.7.0',LGBMRegressor=MockRegressor,
    Booster=MockLGBBooster,early_stopping=lambda rounds,**kwargs:('early_stopping',rounds,kwargs))

class MockMatrix:
    def __init__(self,data,label=None,**kwargs):
        assert kwargs['enable_categorical'] is True and kwargs['nthread']==2
        self.data,self.label,self.kwargs=data,label,kwargs
    def get_label(self):return self.label

class MockXGBBooster:
    def __init__(self,params=None,record=None):self.record=record
    def load_model(self,raw):self.record=json.loads(bytes(raw))
    @property
    def feature_names(self):return self.record['names']
    @property
    def feature_types(self):return self.record['types']
    @property
    def best_iteration(self):return self.record['rounds']-1
    def num_boosted_rounds(self):return self.record['rounds']
    def save_raw(self,raw_format):assert raw_format=='json';return bytearray(json.dumps(self.record).encode())
    def predict(self,matrix,*,iteration_range):
        assert iteration_range==(0,self.record['rounds']);return np.ones(len(matrix.data))

class MockTrainingCallback:pass
class MockEarlyStopping:
    def __init__(self,**kwargs):assert kwargs['rounds']==60 and kwargs['save_best'] is True

def mock_xgb_train(params,matrix,*,num_boost_round,**kwargs):
    CALLS.append(('xgb',copy.deepcopy(params),set(kwargs),len(matrix.data),len(matrix.label)))
    selector='evals' in kwargs
    if selector:
        assert params['seed']==core.SEEDS[0] and kwargs['evals'][0][1]=='early'
        kwargs['evals_result']['early']={'rmsle_clipped':HISTORY}
    else:assert set(kwargs)=={'verbose_eval','callbacks'}
    for cb in kwargs['callbacks']:
        if hasattr(cb,'after_iteration'):assert cb.after_iteration(None,0,{}) is False
    return MockXGBBooster(record={'rounds':3 if selector else num_boost_round,'names':matrix.kwargs['feature_names'],
                                  'types':matrix.kwargs['feature_types'],'marker':'MOCK; no training'})

XGB=types.SimpleNamespace(_synthetic_mock=True,__version__='2.0.3',DMatrix=MockMatrix,Booster=MockXGBBooster,
    train=mock_xgb_train,callback=types.SimpleNamespace(TrainingCallback=MockTrainingCallback,EarlyStopping=MockEarlyStopping))

def original_helpers(screen_bytes,attach_bytes,static_metadata):
    # Execute only three pinned function definitions, not their modules/imports.
    class PublicPandas:
        def __getattr__(self,name):return getattr(pd,name)
        def read_csv(self,path):
            assert Path(path).name=='building_metadata.csv'
            return static_metadata.copy()
    namespace={'np':np,'pd':PublicPandas(),'ROOT':Path('MOCK_PUBLIC_METADATA'),'WEATHER':prep.WEATHER,'CATS':prep.CATS[:-1]}
    functions=[]
    for raw,names in [(screen_bytes,{'features','enrich'}),(attach_bytes,{'attach'})]:
        functions.extend(n for n in ast.parse(raw.decode()).body if isinstance(n,ast.FunctionDef) and n.name in names)
    assert len(functions)==3
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_old_helpers_functions_only','exec'),namespace)
    return namespace

def run(dest):
    source_paths=[RESEARCH/'stage3/capacity_search/protocol.json',RESEARCH/'experiments/run_screen.py',
                  RESEARCH/'stage2/weather_context/run_weather_context.py',RESEARCH/'stage3/forward_validation_plan/weather_context_v2.py',
                  HERE/'root_execution_clarifications_v1.json']
    source_bytes={str(p):p.read_bytes() for p in source_paths}
    capacity=source_bytes[str(source_paths[0])];assert core.digest(capacity)==core.CAPACITY_SHA
    for rel,expected in prep.SOURCE_PINS.items():assert core.digest(source_bytes[str(RESEARCH/rel)])==expected
    r,a=fixture(capacity);binding=bind(r,a,capacity)
    dates=['2016-01-01','2016-05-03','2016-05-04','2016-06-01','2016-06-02','2016-06-03',
           '2016-06-20','2016-06-30','2016-07-01','2016-07-04','2016-07-31','2016-08-01','2016-08-31',
           '2016-09-01','2016-10-01','2016-10-02']
    rows=[]
    for meter in range(4):
        for timestamp in dates:
            row=dict(original_row_id=len(rows),building_id=200+meter,meter=meter,timestamp=pd.Timestamp(timestamp),site_id=5,
                     primary_use='Education',square_feet=10000.,year_built=1990.,floor_count=np.nan,meter_reading=0.)
            row.update({k:1. for k in prep.WEATHER});rows.append(row)
    allrows=pd.DataFrame(rows)[prep.INPUT+['meter_reading']]
    tables={name:allrows.loc[allrows.timestamp.ge(lo)&allrows.timestamp.lt(hi)].copy() for name,(lo,hi) in prep.CACHES.items()}
    static=pd.DataFrame({'primary_use':['Office','Education']})
    timestamps=pd.date_range('2016-01-01','2016-10-03',freq='h')
    weather=pd.DataFrame({'site_id':5,'timestamp':timestamps})
    for name in prep.WEATHER:weather[name]=20.+np.sin(np.arange(len(weather))/24)
    weather.loc[3,'air_temperature']=np.nan
    weather_spec=importlib.util.spec_from_file_location('adapter_test_weather_only',source_paths[3]);weather_module=importlib.util.module_from_spec(weather_spec);weather_spec.loader.exec_module(weather_module)
    reads=[];verifications=[]
    def parquet_reader(path,*,columns,filters):
        assert Path(path).name in prep.CACHES
        assert filters[0][0:2]==('timestamp','>=') and filters[1][0:2]==('timestamp','<')
        reads.append({'cache':Path(path).name,'columns':columns,'start':str(filters[0][2]),'end':str(filters[1][2])})
        f=tables[Path(path).name];return f.loc[f.timestamp.ge(filters[0][2])&f.timestamp.lt(filters[1][2]),columns].copy()
    def csv_reader(path,*,usecols,**kwargs):
        assert Path(path).name in ('building_metadata.csv','weather_train.csv')
        return (static if Path(path).name=='building_metadata.csv' else weather)[usecols].copy()
    def verifier(pins,paths):
        assert pins;verifications.append([str(p) for p in paths])
    pins={str((RESEARCH/rel).resolve()):expected for rel,expected in prep.SOURCE_PINS.items()}
    for p in [HERE/'forward_core.py',HERE/'preparation_adapter.py',HERE/'estimator_adapter.py']:pins[str(p.resolve())]=core.digest(p.read_bytes())
    checks={}
    rejects(lambda:prep.load_origin(RESEARCH,None,'2016-07-01',pins,parquet_reader=parquet_reader,csv_reader=csv_reader,verifier=verifier))
    assert not reads and not verifications
    rejects(lambda:prep.load_origin(RESEARCH,binding,'2016-11-01',pins,parquet_reader=parquet_reader,csv_reader=csv_reader,verifier=verifier))
    assert not reads
    checks['unbound_or_final_period_entry_rejected_before_read']=True
    prepared=prep.load_origin(RESEARCH,binding,'2016-07-01',pins,parquet_reader=parquet_reader,csv_reader=csv_reader,verifier=verifier,context_function=weather_module.make_weather_context)
    assert len(verifications)==2
    for call in reads:
        if pd.Timestamp(call['start'])>=pd.Timestamp('2016-07-01'):assert 'meter_reading' not in call['columns']
        else:assert pd.Timestamp(call['end'])<=pd.Timestamp('2016-07-01')
    reads.clear()
    prep.load_origin(RESEARCH,binding,'2016-08-01',pins,parquet_reader=parquet_reader,csv_reader=csv_reader,verifier=verifier,context_function=weather_module.make_weather_context)
    assert any(x['cache']=='select_month09_10.parquet' for x in reads)
    assert all('meter_reading' not in x['columns'] for x in reads if x['cache']=='select_month09_10.parquet')
    checks['three_cache_allowlist_outer_projection_and_strict_preorigin_target_filters']=True
    def bad_reader(path,*,columns,filters):return tables[Path(path).name][columns].copy()
    # July matches the entire Jul/Aug block; August forces a strict sub-block.
    rejects(lambda:prep.load_origin(RESEARCH,binding,'2016-08-01',pins,parquet_reader=bad_reader,csv_reader=csv_reader,verifier=verifier,context_function=weather_module.make_weather_context))
    checks['reader_ignoring_timestamp_predicate_rejected']=True
    def forbidden_context(*args,**kwargs):raise AssertionError('Malformed weather reached context helper')
    for field,value,error in [('timestamp',pd.NaT,'Missing weather site/time key before clock shift'),
                              ('site_id',16,'Unknown weather clock/site')]:
        bad_weather=weather.copy();bad_weather.loc[bad_weather.index[-1],field]=value
        try:
            prep.prepare_frames(binding,'2016-07-01',tables['train_month01_06.parquet'],
                tables['dev_month07_08.parquet'][prep.INPUT],bad_weather,static,forbidden_context)
        except core.ContractError as exc:assert str(exc)==error
        else:raise AssertionError('Malformed weather was silently removed by horizon filtering')
    checks['weather_NaT_and_unknown_offset_site_rejected_before_shift_or_filter']=True
    funcs=original_helpers(source_bytes[str(source_paths[1])],source_bytes[str(source_paths[2])],static)
    context=weather_module.make_weather_context(weather,grid_start='2016-01-01',grid_end_exclusive='2016-09-01')
    frame=allrows.loc[allrows.timestamp.lt('2016-09-01'),prep.INPUT].copy()
    expected=funcs['attach'](frame,context,weather);actual=prep.attach(frame,context,weather,('Education','Office'))
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)
    assert len(actual.columns)==67
    for role in prepared.roles.values():
        assert len(role.features.building_id.cat.categories)==2000 and len(role.features.site_id.cat.categories)==30
        assert len(role.features.meter.cat.categories)==4 and len(role.features.building_meter.cat.categories)==8000
        assert role.features.primary_use.cat.categories.tolist()==['Education','Office']
    assert prepared.roles['score_raw'].target_log is None
    checks['exact67column_pinned_old_helper_toy_parity_and_full_public_dictionaries']=True
    altered=weather.copy();altered.loc[altered.timestamp.gt('2016-06-30'),prep.WEATHER]+=10000
    prefix=allrows.loc[allrows.timestamp.le('2016-06-30'),prep.INPUT]
    cc=weather_module.make_weather_context(altered,grid_start='2016-01-01',grid_end_exclusive='2016-09-01')
    pd.testing.assert_frame_equal(prep.attach(prefix,cc,altered,('Education','Office')),prep.attach(prefix,context,weather,('Education','Office')),check_exact=True)
    checks['future_observed_weather_does_not_change_earlier_features']=True
    models=dest/'mock_artifacts';models.mkdir()
    for family,api in [(binding.lgb,LGB),(binding.xgb,XGB)]:
        select_dir=est.immutable_tag(models,family+'_selector',binding)
        selected=est.fit_meter(binding,prepared,family,0,phase='round_selector',seed=core.SEEDS[0],destination=select_dir,
            source_pins=pins,budget_seconds=5,backend_api=api,verifier=verifier,clock=lambda:0.)
        assert selected['choice'].rounds==3 and selected['receipt']['status'].startswith('MOCK_ONLY_')
        for seed in core.SEEDS:
            full_dir=est.immutable_tag(models,family+'_'+str(seed),binding)
            out=est.fit_meter(binding,prepared,family,0,phase='full_refit',seed=seed,destination=full_dir,source_pins=pins,
                budget_seconds=5,round_choice=selected['choice'],backend_api=api,verifier=verifier,clock=lambda:0.)
            assert out['receipt']['rounds']==3 and out['receipt']['real_model_fit_executed'] is False
            assert list(out['predictions_without_targets'].columns)==prep.META+['prediction_log']
            assert 'target_log' not in out['predictions_without_targets']
    assert len(CALLS)==8
    for backend,params,keys,n,_ in CALLS:
        assert params.get('n_jobs',params.get('nthread'))==2
        if 'eval_set' not in keys and 'evals' not in keys:assert 'custom_metric' not in keys and 'eval_metric' not in keys and params.get('random_state',params.get('seed')) in core.SEEDS
    checks['mock_LGB_XGB_selectors_ES60_then_full_refits_no_eval_set_same_counts_three_seeds']=True
    checks['mock_LGB_UTF8_and_XGB_JSON_exact_iterations_roundtrip']=True
    before=len(CALLS)
    try:est.immutable_tag(models,binding.lgb+'_selector',binding)
    except FileExistsError:pass
    else:raise AssertionError('Output overwrite allowed')
    poisoned=copy.deepcopy(prepared);poisoned.roles['score_raw'].target_log=np.zeros(len(poisoned.roles['score_raw'].metadata))
    rejects(lambda:est.fit_meter(binding,poisoned,binding.lgb,0,phase='full_refit',seed=core.SEEDS[0],destination=dest/'not_created',
        source_pins=pins,budget_seconds=5,round_choice=core.RoundChoice(binding.lgb,0,'2016-07-01',3,63,'toy'),backend_api=LGB,verifier=verifier))
    assert len(CALLS)==before
    timeline=iter([0.,1.,3.]);budget=est.WallBudget(2,clock=lambda:next(timeline));budget.check()
    try:budget.check()
    except est.ResourceLimit:pass
    else:raise AssertionError('Wall budget ignored')
    checks['immutable_tags_outer_target_rejection_and_resource_callback_contract']=True
    assert 'lightgbm' not in sys.modules and 'xgboost' not in sys.modules
    return {'status':'PASS_PREPARATION_AND_ESTIMATOR_MOCKS_ONLY_NOT_EXECUTION_ADMISSION','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'checks':checks,'check_count':len(checks),'mock_backend_fit_calls':len(CALLS),'real_backend_imports':0,'real_model_fits':0,
        'actual_energy_cache_reads':0,'actual_prediction_or_feature_reads':0,'mock_reader_verification_calls':len(verifications),
        'test_unlock':False,'CPU_threads_max':2,'source_sha256':{str(Path(p).relative_to(RESEARCH)):core.digest(b) for p,b in source_bytes.items()},
        'adapter_sha256':{p.name:core.digest(p.read_bytes()) for p in [HERE/'preparation_adapter.py',HERE/'estimator_adapter.py',Path(__file__)]},
        'limitations':['Parquet and CSV readers were mocked; actual schemas/pushdown/performance not exercised.','LGB/XGB API doubles performed no numerical model fits; installed-backend training and serialization remain untested.','Toy feature parity is exact against pinned old function bodies; no actual energy-feature matrix parity was read.','No full96/144-fit orchestration, full scientific scorer, or final-test loader.']}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
    if not args.tag or Path(args.tag).name!=args.tag or args.tag in ('.','..'):raise ValueError('New local tag required')
    dest=HERE/args.tag;dest.mkdir(exist_ok=False)
    try:
        report=run(dest)
        est.dump_new(dest/'checks.json',report)
        print(json.dumps({'status':report['status'],'checks':report['check_count'],'mock_calls':report['mock_backend_fit_calls'],'real_fits':0,'output':str(dest/'checks.json')}))
    except Exception as e:
        est.dump_new(dest/'failure.json',{'status':'MOCK_CHECK_FAILURE','error':repr(e)});raise

if __name__=='__main__':main()
