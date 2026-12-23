import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONUTF8='1')
import argparse,time,datetime,subprocess
import psutil
from common import *
def event(state,**kw):
    r={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (HERE/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)
def main(x):
    need(sha(x.release)==x.sha256,'Changed release');p=read(x.release)
    need(not (HERE/'events.jsonl').exists(),'Queue already launched; inspect instead of duplicate')
    event('WAITING_FOR_MATCHED_SCALING_TREE_CPU',predecessor=x.predecessor)
    while True:
        try:prior=psutil.Process(x.predecessor);need(abs(prior.create_time()-x.started)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(30)
    need(read(RESEARCH/'stage4_neural_foundation/scaling_v1/tree_summary_v1.json')['status']=='COMPLETE_SCREEN','Predecessor tree screen incomplete')
    verify(p['source_pins']);root=HERE/'runs/run_v1';root.mkdir(parents=True,exist_ok=False)
    for origin in ORIGINS:
        event('RUNNING_ORIGIN',origin=origin)
        with (root/(origin+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(HERE/'run_origin.py'),'--release',str(x.release),'--sha256',x.sha256,'--origin',origin,'--output',str(root/origin)],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',origin=origin,worker_pid=proc.pid)
            try:code=proc.wait(timeout=p['origin_wall_seconds'])
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True,capture_output=True);proc.wait(timeout=30);raise TimeoutError('Origin exceeded declared wall limit')
        need(code==0 and (root/origin/'completion.json').exists(),'Origin failed; preserve outputs, no automatic restart')
        event('ORIGIN_PREDICTIONS_COMPLETE',origin=origin)
    event('INDEPENDENT_SCORING')
    with (root/'scoring.log').open('w',encoding='utf-8') as log:
        scored=subprocess.run([sys.executable,'-u',str(HERE/'score_replication.py'),'--release',str(x.release),'--sha256',x.sha256,'--run',str(root),'--output',str(HERE/'scoring_v1')],stdout=log,stderr=subprocess.STDOUT)
    need(scored.returncode==0,'Independent scorer failed')
    event('COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--release',type=Path,required=True);a.add_argument('--sha256',required=True);a.add_argument('--predecessor',type=int,required=True);a.add_argument('--started',type=float,required=True);x=a.parse_args()
    try:main(x)
    except Exception as e:event('FAILED_NO_AUTOMATIC_RESTART',error=repr(e));raise
