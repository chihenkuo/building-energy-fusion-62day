"""Frozen-checkpoint expansion from sampled June rows to all 62-day rows."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys,json,datetime
from pathlib import Path
H=Path(__file__).resolve().parent;NF=H.parent;R=NF.parent
sys.path.insert(0,str(NF))
from common import read,write,sha,need,verify,Preprocessor
SOURCE=R/'stage3/forward_validation_runner/runs/run_v1/pilot_july/2016-07-01/prepared'
ADAPTER=R/'stage3/forward_validation_runner'
START='2016-06-03';END='2016-08-04'
ARMS=['lgb_all','tabm_cpu','half_lgb_tabm','tabm_positive_ungated','lgb_positive_ungated','hurdle_tabm','hurdle_lgb']
CACHES=[R/'data_cache/train_month01_06.parquet',R/'data_cache/dev_month07_08.parquet']
def event(state,**kw):
    x={'time':datetime.datetime.now().astimezone().isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (H/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
    print(json.dumps(x),flush=True)
def register(pins,path,expected=None):
    path=Path(path);actual=sha(path)
    if expected is not None:need(actual==expected,'Changed input '+str(path))
    pins[str(path)]=actual;return path
def freeze():
    pins={}
    need(read(register(pins,H/'checks.json'))['status']=='PASS_SYNTAX_7_ARMS_ANALYTIC_SITE_BOOTSTRAP_AND_62_DAY_WINDOW','Unchecked analysis')
    source=read(register(pins,SOURCE/'manifest.json','cab15ae69128188df355c8d598154ba65ce5814142254650f259b21002dfd1ce'))
    for path in CACHES+[R.parent/'weather_train.csv',R.parent/'building_metadata.csv',ADAPTER/'preparation_adapter.py',ADAPTER/'forward_core.py']:
        register(pins,path,source['source_sha256'][str(path)])
    register(pins,R/'stage3/forward_validation_plan/weather_context_v2.py','377a9df3e2e0c16219174be5f149ef53b75e802aa73f3f14805428f53eac6f03')
    old=read(register(pins,NF/'tabm_hurdle_v1/release.json','85953e0f3153c4d67b403eef98ab5df79e3fbdf5c75e7d2ac6d291051c213094'))
    done=read(register(pins,NF/'tabm_hurdle_v1/prediction_completion.json'))
    need(done['release_sha256']==sha(NF/'tabm_hurdle_v1/release.json'),'Wrong completed model release')
    for path in [NF/'common.py',NF/'cpu_recovery_v2/models_v2.py']:register(pins,path,old['pins'][str(path)])
    for meter in range(4):
        p=NF/'tabm_hurdle_v1/runs'/f'meter{meter}';t=NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'
        result=read(register(pins,p/'result.json',next(x['result_sha256'] for x in done['results'] if x['meter']==meter)))
        for file in ['preprocessing.json','tabm_all/model.pt','tabm_positive/model.pt','occurrence/model.txt','lgb_positive/model.txt']:
            register(pins,p/file)
        register(pins,p/'predictions.parquet',result['predictions_sha256'])
        for file in ['model.txt','preprocessing.json','result.json']:register(pins,t/file)
        need(read(t/'preprocessing.json')==read(p/'preprocessing.json'),'Unmatched input transformations')
        register(pins,t/'predictions.parquet',read(t/'result.json')['predictions_sha256'])
        base=NF/'scaling_v1/prepared_v1'/f'meter{meter}'
        for role in ['train','early','eval']:
            path=base/(role+'_metadata.parquet');register(pins,path,old['pins'][str(path)])
        path=base/'eval_features.parquet';register(pins,path,old['pins'][str(path)])
    for path in H.glob('*.py'):register(pins,path)
    write(H/'release.json',{'status':'FROZEN_62_DAY_CHECKPOINT_EXPANSION','start':START,'end_exclusive':END,
      'pins':pins,'arms':ARMS,'meters':list(range(4)),'cpu_threads':2,'GPU_used':False,'new_fits':0,
      'train_rows_per_meter':65536,'early_rows_per_meter':1024,'seed':20261009,
      'versions':old['versions'],'source_sample_rows':8192,'prediction_batch':256,
      'scope':'All observed main-dataset rows from June3 through August3 2016. Frozen sample-trained checkpoints; not full-data training, not the June1 primary protocol, not external or final-test validation.',
      'information':'Known metadata and observed future weather. No forecast-period meter labels in predictors.',
      'scoring':'Only after all four meter prediction sets and checkpoint replay checks are complete. No new mixture selection or tuning. Pooled RMSLE primary; site-paired exploratory bootstrap and zero/positive, horizon, seen/unseen, prior-sample strata secondary.',
      'development_reuse':'Dates and earlier sampled outcomes have already influenced model choice. Sample-excluded rows and later hours are exploratory, not pristine heldout tests.',
      'failure_policy':'Preserve partial outputs and report failure; never restart or kill a worker merely because observation timed out.'})
    event('FROZEN',sha256=sha(H/'release.json'))
if __name__=='__main__':freeze()
