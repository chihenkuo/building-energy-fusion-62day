import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['PYTHONUTF8']='1'
import sys,argparse,time,datetime,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import *

def event(state,**kw):
    row={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'state':state,**kw}
    with (ROOT/'gate_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def run(a):
    import psutil
    need(not (ROOT/'gate_events.jsonl').exists(),'Existing gate controller; inspect before restart')
    need(sha(ROOT/'gate_release_v1.json')==a.sha256,'Changed release')
    pending={a.foundation_pid:a.foundation_started,a.tree_pid:a.tree_started}
    event('WAITING_FOR_BOTH_CALIBRATION_EXPERT_QUEUES',predecessors=pending)
    while pending:
        for pid,started in list(pending.items()):
            try:
                p=psutil.Process(pid);need(abs(p.create_time()-started)<.01,'Predecessor PID reused')
            except psutil.NoSuchProcess:del pending[pid]
        if pending:time.sleep(30)
    need(read(ROOT.parent/'learned_hybrid_v1/foundation_completion_v1.json')['status']=='COMPLETE96_NESTED_FOUNDATION_FORECASTS','Foundation calibration incomplete')
    need(read(ROOT/'tree_completion_v1.json')['status']=='COMPLETE48_NESTED_LGB127_FORECASTS','Tree calibration incomplete')
    for script,extra,phase in [('run_gate.py',['predict'],'TRAINING_GATES_AND_GENERATING84_FORECASTS'),('score_gate.py',[],'SCORING84_FORECASTS')]:
        event(phase)
        with (ROOT/(script+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*extra,'--sha256',a.sha256],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',phase=phase,worker_pid=proc.pid);code=proc.wait()
        need(code==0,'Gate pipeline failed; preserve outputs and inspect before any retry')
    event('COMPLETE_NESTED_LEARNED_MIXTURE_EXPERIMENT')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);p.add_argument('--foundation-pid',type=int,required=True);p.add_argument('--foundation-started',type=float,required=True)
    p.add_argument('--tree-pid',type=int,required=True);p.add_argument('--tree-started',type=float,required=True);run(p.parse_args())
