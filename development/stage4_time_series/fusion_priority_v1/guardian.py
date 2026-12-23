"""One-shot recovery companion, never interrupts active model work."""
from controller import *
import json

def main():
    launch = read(ROOT/'launch.json')
    while True:
        try:
            owner = psutil.Process(launch['pid'])
            need(abs(owner.create_time()-launch['created']) < .01, 'Owner PID reused')
        except psutil.NoSuchProcess:
            break
        time.sleep(15)
    events = [json.loads(s) for s in (ROOT/'events.jsonl').read_text(encoding='utf8').splitlines()]
    for e in events:
        if e['state'] != 'WORKER_STARTED':
            continue
        while True:
            try:
                p = psutil.Process(e['worker_pid'])
                if abs(p.create_time()-e['worker_created']) >= .01:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(15)
    if any(e['state'] == 'OLD_IDLE_FOUNDATION_DISPATCHER_RETIRED_AND_COFACTOR_RELEASED' for e in events):
        wait_role('cofactor')
    p = handle('finetuning', required=False)
    if p is not None and p.status() == psutil.STATUS_STOPPED:
        p.resume()
        write(ROOT/'guardian_recovery.json', dict(status='RESUMED_IDLE_FINETUNING_AFTER_OWNER_AND_WORKERS_TERMINATED', pid=p.pid, created=p.create_time()))
    print('Guardian complete', flush=True)

if __name__ == '__main__':
    main()
