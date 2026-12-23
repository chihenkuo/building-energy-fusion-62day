from experiment import *
import subprocess,psutil

def main(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');verify(read(ROOT/'release.json')['pins'])
    need(not (ROOT/'launch.json').exists(),'Existing controller')
    write(ROOT/'launch.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),release_sha256=digest))
    for script,args in [('experiment.py',['predict',digest]),('score.py',['--sha256',digest])]:
        with (ROOT/(script+'.log')).open('x',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',script=script,worker_pid=p.pid);code=p.wait()
        need(code==0,'Worker failed; preserve outputs: '+script)
    event('COMPLETE_TWO_EXPERT_FOUNDATION_REMOVAL_ABLATION')

if __name__=='__main__':
    try: main(sys.argv[1])
    except Exception as e: event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
