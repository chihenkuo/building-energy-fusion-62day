import os,sys,subprocess,time,datetime,argparse,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;NF=ROOT.parent;R=NF.parent;sys.path.insert(0,str(NF))
from common import *
PY=R/'.venv-neural/Scripts/python.exe'

def event(state,**kw):
    row={'time':datetime.datetime.now().astimezone().isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def freeze():
    need(read(ROOT/'checks.json')['status'].startswith('PASS_SYNTHETIC_THREE_FITS'),'Unchecked implementation')
    paths=list(ROOT.glob('*.py'))+[ROOT/'checks.json',NF/'common.py',NF/'cpu_recovery_v2/models_v2.py',NF/'cpu_recovery_v2/environment_check.json',NF/'scaling_complete_review_v1/summary.json',NF/'scaling_v1/prepared_v1/manifest.json']
    pins={str(p):sha(p) for p in paths};pins.update(read(NF/'scaling_v1/prepared_v1/manifest.json')['artifact_pins'])
    for meter in range(4):
        for p in [NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}',NF/'scaling_v1/runs/run_v1'/f'tabm_n65536_meter{meter}']:
            pins[str(p/'result.json')]=sha(p/'result.json');pins[str(p/'predictions.parquet')]=read(p/'result.json')['predictions_sha256']
    verify(pins)
    write(ROOT/'release.json',{'status':'FROZEN_NEURAL_HURDLE_MECHANISM_SCREEN','pins':pins,'worker_python':str(PY),'meters':[0,1,2,3],'seed':SEED,'new_fits':16,'new_prediction_sets':24,'training_rows_per_meter':65536,'early_rows_per_meter':1024,'evaluation_rows_per_meter':2048,'worker_timeout_seconds':21600,'cpu_threads':2,'GPU_used':False,'versions':{k:importlib.metadata.version(k) for k in ['torch','numpy','pandas','pyarrow','lightgbm','tabm']},'models':'Matched CPU full-target TabM, positive-target TabM, LGB binary occurrence, positive-target LGB. Reuse unchanged full-target CPU LGB control; old GPU TabM only a backend control.','neural_settings':'Unchanged TabM k16 blocks3 width128 dropout0.1; AdamW lr0.001 weight_decay0.0001, max80epochs patience10, batch256, seed20261009. Positive model selected on positive early subset only.','tree_settings':'127leaves, lr0.05,1200round cap,patience60; binary logloss for occurrence, logRMSE for positive regressor.','composition':'p(y>0|x)*E[log(1+y)|y>0,x]. No threshold, calibration or weight optimization.','data_access':'Workers use train/early labels and evaluation features/metadata only. Score only after all24newprediction sets exist. Evaluation labels were already inspected in earlier screens; adaptive development, not independent final test.','resources':'Additional CPU2 worker on20logical-core host, check availableRAM>=8GiB. Does not interrupt current CPU2/GPU queues.','novelty_claim':False})
    print('FROZEN',sha(ROOT/'release.json'),flush=True)

def run(digest):
    import psutil
    need(not (ROOT/'events.jsonl').exists(),'Existing attempt; inspect instead of restart');need(sha(ROOT/'release.json')==digest,'Changed release');r=read(ROOT/'release.json');verify(r['pins'])
    # Controller may use the timeseries environment; worker validates the neural environment before fitting.
    dest=ROOT/'runs';dest.mkdir(exist_ok=False);results=[]
    env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    for meter in r['meters']:
        need(psutil.virtual_memory().available>=8*1024**3,'Insufficient free RAM');event('START_METER',meter=meter)
        out=dest/f'meter{meter}'
        with (dest/f'meter{meter}.log').open('x',encoding='utf-8') as log:
            p=subprocess.Popen([r['worker_python'],'-u',str(ROOT/'worker.py'),'--meter',str(meter),'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,env=env);event('WORKER_STARTED',meter=meter,worker_pid=p.pid)
            try:code=p.wait(timeout=r['worker_timeout_seconds'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,check=True);p.wait(timeout=30);raise
        need(code==0,'Worker failed; preserve outputs');item=read(out/'result.json');need(item['status']=='COMPLETE_SIX_NEURAL_HURDLE_DEVELOPMENT_PREDICTIONS','Incomplete predictions')
        results.append({'meter':meter,'path':str(out),'result_sha256':sha(out/'result.json')});event('METER_COMPLETE',meter=meter)
    write(ROOT/'prediction_completion.json',{'status':'COMPLETE24_NEW_PREDICTION_SETS','release_sha256':digest,'results':results,'new_fits':16,'evaluation_targets_read':False})
    with (ROOT/'scoring.log').open('x',encoding='utf-8') as log:
        p=subprocess.Popen([r['worker_python'],'-u',str(ROOT/'score.py'),'--sha256',digest],stdout=log,stderr=subprocess.STDOUT,env=env);code=p.wait()
    need(code==0,'Scoring failed; preserve outputs');event('COMPLETE_NEURAL_HURDLE_SCREEN')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:
        try:run(a.sha256)
        except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
