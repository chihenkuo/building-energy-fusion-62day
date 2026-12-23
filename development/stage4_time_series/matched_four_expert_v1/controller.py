from experiment import *
import psutil,subprocess,time
WAIT=[(50276,1791567739.1014051),(58664,1791570081.2109385),(38760,1791568772.3823922),(65340,1791577369.7490418)]
def run(digest):
    need(not (ROOT/'launch.json').exists(),'Existing controller; inspect before any restart')
    need(sha(ROOT/'release.json')==digest,'Changed release');verify(read(ROOT/'release.json')['pins'])
    write(ROOT/'launch.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),release_sha256=digest,predecessors=WAIT))
    event('WAITING_FOR_CORE_AND_EXISTING_CPU_CONTROLS',predecessors=WAIT)
    pending=dict(WAIT)
    while pending:
        for pid,created in list(pending.items()):
            try:
                p=psutil.Process(pid);need(abs(p.create_time()-created)<.01,'Predecessor PID reused')
            except psutil.NoSuchProcess:del pending[pid]
        if pending:time.sleep(20)
    need(read(PARENT/'gate_prediction_completion_v1.json')['status']=='COMPLETE84_LEARNED_MIXTURE_FORECASTS','Missing source gate forecasts')
    need((PARENT/'gate_scoring_v1/per_origin.csv').exists(),'Missing source control scores')
    for script,args in [('experiment.py',['predict',digest]),('score.py',['--sha256',digest])]:
        with (ROOT/(script+'.log')).open('x',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',script=script,worker_pid=p.pid);code=p.wait()
        need(code==0,'Worker failed; preserve outputs '+script)
    event('COMPLETE_MATCHED_FOUR_EXPERT_CONTROLS')
if __name__=='__main__':
    try:run(sys.argv[1])
    except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
