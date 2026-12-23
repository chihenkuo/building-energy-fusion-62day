"""One-shot postprocessing dependency for the already-authorized experiment."""
import sys, time, subprocess, json, datetime
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent

def main():
    need_pid=47976;need_created=1791576631.1046128
    p=psutil.Process(need_pid)
    if abs(p.create_time()-need_created)>.01:raise RuntimeError('Predecessor PID reused')
    (ROOT/'launch.json').write_text(json.dumps(dict(pid=psutil.Process().pid,created=psutil.Process().create_time(),
        predecessor_pid=need_pid,predecessor_created=need_created,report_plan_sha256=sys.argv[1]),indent=2)+'\n',encoding='utf8')
    while True:
        try:
            p=psutil.Process(need_pid)
            if abs(p.create_time()-need_created)>.01:raise RuntimeError('Predecessor PID reused')
        except psutil.NoSuchProcess:break
        time.sleep(15)
    with (ROOT/'report.log').open('x',encoding='utf8') as log:
        r=subprocess.run([sys.executable,'-u',str(ROOT/'report.py'),'run',sys.argv[1]],stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Report failed; preserve outputs and inspect log')
    print('COMPLETE_STACKING_REPORT',datetime.datetime.now().astimezone().isoformat(),flush=True)

if __name__=='__main__':main()
