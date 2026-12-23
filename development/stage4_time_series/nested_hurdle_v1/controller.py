"""One-shot historical hurdle queue; yields existing CPU lane until TabM ends."""
from worker import *
import json,subprocess,psutil
from datetime import datetime,timezone
def event(state,**kw):
    item={'time':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (HERE/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(item)+'\n')
    print(json.dumps(item),flush=True)
def freeze():
    check=read(HERE/'checks.json');need(check['status']=='PASS12_SYNTHETIC_HEAD_FITS_AND48_HISTORICAL_ROLE_CHECKS','Unchecked historical heads');verify(check['source_pins'])
    feature_check=read(HERE/'feature_checks.json');need(feature_check['status']=='PASS_REAL_MAIN67_EXTERNAL57_FEATURE_CONTRACTS','Unchecked real feature contracts');verify(feature_check['source_pins'])
    parent_release=PARENT/'tree_release_v1.json';previous=read(parent_release);need(previous['status']=='FROZEN48_NESTED_LGB127_FORECASTS','Wrong parent population');pins={**previous['pins'],str(parent_release):sha(parent_release),**check['source_pins']}
    for f in list(HERE.glob('*.py'))+[HERE/'checks.json',HERE/'feature_checks.json']:pins[str(f)]=sha(f)
    verify(pins);need(len(previous['jobs'])==48,'Wrong population roster')
    fits=sum(4 if j['dataset']=='main' else 8 for j in previous['jobs']);need(fits==288,'Wrong fitting budget')
    write(HERE/'release.json',{'status':'FROZEN48_HISTORICAL_HURDLE_JOBS_288_FITS','created_at':datetime.now(timezone.utc).isoformat(),'pins':pins,'jobs':previous['jobs'],'worker_python':previous['python'],'worker_versions':check['versions'],'fits':fits,'worker_wall_seconds':45000,'cpu_threads':2,'gpu_used':False,'head_settings':'Unchanged published project control:127leaves,learning_rate0.05,9999roundcap,patience60; occurrence binarylogloss, positive clippedlogRMSE;5400secondsperhead.','ensemble':'Main one seed; external3seeds. Float32 clipped product per seed, then float64 mean. Preserve all heads.','selection':'Same48case/meter partitions as nested direct LGB127; pre-origin28day early stop, earlier training, fullpreoriginrefit. No calibration outcome or outer outcome in fitting.','limitations':['Historical main cleaned early-stop mask differs from original legacy outer raw ES, matching nested direct comparator.','Forecasts conditional on observed future weather, as existing outer control.','Produces historical forecasts only; this release does not fit gates or demonstrate accuracy gains.','Single main seed, three external seeds, adaptive development only.'],'outer_targets_read':False,'calibration_targets_read':False})
    print('FROZEN',sha(HERE/'release.json'),flush=True)
def run(args):
    need(not (HERE/'events.jsonl').exists(),'Existing launch; inspect instead of restart');release=HERE/'release.json';need(sha(release)==args.sha256,'Changed release');r=read(release);verify(r['pins'])
    write(HERE/'launch_receipt.json',{'pid':os.getpid(),'create_time':psutil.Process().create_time(),'predecessor_pid':args.predecessor,'predecessor_started':args.started,'release_sha256':args.sha256})
    event('WAITING_FOR_EXISTING_TABM_CPU_LANE',predecessor_pid=args.predecessor)
    while True:
        try:
            p=psutil.Process(args.predecessor);need(abs(p.create_time()-args.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    prior=read(R/'stage4_neural_foundation/tabm_hurdle_v1/prediction_completion.json');need(prior['status']=='COMPLETE24_NEW_PREDICTION_SETS','Predecessor predictions incomplete')
    dest=HERE/'runs';dest.mkdir(exist_ok=False);results=[];env=os.environ.copy();env.update(PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    for job in r['jobs']:
        need(psutil.virtual_memory().available>=8*1024**3,'Insufficient availableRAM');name=f"{job['dataset']}_{job['outer_origin']}_prior{job['offset_days']}d_meter{job['meter']}";out=dest/name
        with (dest/(name+'.log')).open('x',encoding='utf8') as log:
            process=subprocess.Popen([r['worker_python'],'-u',str(HERE/'worker.py'),'--case',job['case'],'--meter',str(job['meter']),'--output',str(out),'--release',str(release),'--sha256',args.sha256],stdout=log,stderr=subprocess.STDOUT,env=env);event('WORKER_STARTED',job=name,worker_pid=process.pid)
            try:code=process.wait(timeout=r['worker_wall_seconds'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,check=True);process.wait(timeout=30);raise
        need(code==0,'Historical hurdle failed; preserve all outputs without retry');d=read(out/'result.json');need(d['status']=='COMPLETE_NESTED_HURDLE_FORECAST' and d['real_model_fits']==(4 if job['dataset']=='main' else 8),'Incomplete historical job')
        need(sha(out/'predictions.parquet')==d['prediction_sha256'] and sha(out/'components.parquet')==d['component_sha256'],'Forecast identity mismatch')
        results.append({**job,'path':str(out),'receipt_sha256':sha(out/'result.json'),'real_model_fits':d['real_model_fits'],'status':'COMPLETE'});event('HURDLE_JOB_COMPLETE',job=name,completed=len(results))
    need(len(results)==48 and sum(j['real_model_fits'] for j in results)==288,'Wrong completion roster');verify(r['pins'])
    write(HERE/'completion.json',{'status':'COMPLETE48_HISTORICAL_HURDLE_JOBS_288_FITS','release_sha256':args.sha256,'results':results,'calibration_targets_read':False,'outer_targets_read':False,'gate_fits':0});event('COMPLETE_HISTORICAL_HURDLE_FORECASTS')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['freeze','run']);a.add_argument('--sha256');a.add_argument('--predecessor',type=int);a.add_argument('--started',type=float);args=a.parse_args()
    if args.mode=='freeze':freeze()
    else:
        try:run(args)
        except Exception as error:event('FAILED_PRESERVE_OUTPUTS',error=repr(error));raise
