import sys,time,subprocess,json,hashlib
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent

def main():
    with (ROOT/'launch.json').open('x',encoding='utf8') as f:json.dump(dict(pid=psutil.Process().pid,created=psutil.Process().create_time()),f)
    while True:
        try:
            p=psutil.Process(44732)
            if abs(p.create_time()-1791547935.5431175)>=.01:raise RuntimeError('Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(15)
    s=json.loads((TS/'conditioning_v1/summary.json').read_text(encoding='utf8'))
    assert s['status']=='COMPLETE_CONDITIONING_ABLATION' and s['completed_jobs']==216
    derivation=json.loads((ROOT/'derivation.json').read_text(encoding='utf8'))
    for entry in derivation['outputs']:
        path=Path(entry['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
        with (ROOT/(path.stem+'.log')).open('x',encoding='utf8') as log:
            result=subprocess.run([sys.executable,'-u',str(path)],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Origin aggregate audit failed; preserve outputs: '+str(path))
    with (ROOT/'combine.log').open('x',encoding='utf8') as log:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'combine.py')],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Combined analysis failed; preserve outputs')
    print('COMPLETE_THREE_ORIGIN_CONDITIONING_ANALYSIS',flush=True)

if __name__=='__main__':main()
