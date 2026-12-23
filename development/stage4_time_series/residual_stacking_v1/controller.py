from experiment import *
import subprocess,psutil,time

def main(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');verify(read(ROOT/'release.json')['pins'])
    write(ROOT/'launch.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),release_sha256=digest))
    event('WAITING_FOR_ALL_HISTORICAL_EXPERTS',predecessor=14756,created=1791559800.4772198)
    while True:
        try:
            p=psutil.Process(14756);need(abs(p.create_time()-1791559800.4772198)<.01,'Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(15)
    parent.ready()
    for script,args in [('experiment.py',['predict',digest]),('score.py',['--sha256',digest])]:
        with (ROOT/(script+'.log')).open('x',encoding='utf8') as log:
            p=subprocess.Popen([sys.executable,'-u',str(ROOT/script),*args],stdout=log,stderr=subprocess.STDOUT)
            event('WORKER_STARTED',script=script,worker_pid=p.pid);code=p.wait()
        need(code==0,'Worker failed; preserve outputs: '+script)
    event('COMPLETE_NESTED_RESIDUAL_STACKING_STUDY')

if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as e:event('FAILED_PRESERVE_OUTPUTS',error=repr(e));raise
