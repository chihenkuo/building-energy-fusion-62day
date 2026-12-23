"""Wait on the verified fixed controller, then review its completed outputs once."""
from pathlib import Path
from datetime import datetime
import hashlib,json,subprocess,sys,time
import psutil

P=Path(__file__).resolve().parent
CONTROLLER_PID=59248
CONTROLLER_CREATED=1791639981.3044062
PINS={
    'release_v1.json':'cd73e4505879298d4fade3fc6dc8fa3dd799e570fde4adefbb716864b8128891',
    'review_completed_development_v1.py':'fe7b682280f4bfd04ecc4c94f484e74a133b5a109e488f323a30adbae9c1046b',
    'plot_reviewed_development_v1.py':'0a2440ec2f48722d1bf9e49899c6b8f16d8e9fa3a61b5f0a8c71ea4f2202a6a9',
}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def event(state,**kw):
    print(json.dumps(dict(time=datetime.now().astimezone().isoformat(),pid=psutil.Process().pid,state=state,**kw)),flush=True)
def main():
    completion=P/'completed_review_watch_completion_v1.json'
    assert not completion.exists() and not (P/'completed_development_review_v1').exists()
    for name,digest in PINS.items():assert sha(P/name)==digest
    # Confirm process identity now; a log or intention is not a live process.
    controller=psutil.Process(CONTROLLER_PID)
    assert abs(controller.create_time()-CONTROLLER_CREATED)<.01
    assert 'run_after_process_loss_20261010.py' in ' '.join(controller.cmdline())
    event('WAITING_ON_VERIFIED_FIXED_AUTOTIMES_CONTROLLER',controller_pid=CONTROLLER_PID,controller_created=CONTROLLER_CREATED)
    started=time.monotonic()
    while not (P/'summary_v1.json').exists():
        try:
            active=psutil.Process(CONTROLLER_PID)
            assert abs(active.create_time()-CONTROLLER_CREATED)<.01,'Controller PID reused'
        except psutil.NoSuchProcess:
            event('CONTROLLER_MISSING_WITHOUT_COMPLETE_SUMMARY_NO_RESTART');return
        assert time.monotonic()-started<7200,'Bounded observation expired; inspect before any continuation'
        time.sleep(30)
    assert read(P/'summary_v1.json')['status']=='COMPLETE_AUTOTIMES_TWO_DATASET_COMPARISON'
    for name,digest in PINS.items():assert sha(P/name)==digest
    for script,logname in [('review_completed_development_v1.py','completed_review_v1.log'),
            ('plot_reviewed_development_v1.py','completed_figures_v1.log')]:
        event('READONLY_REVIEW_STAGE_STARTED',script=script)
        with (P/logname).open('x',encoding='utf8') as log:
            cp=subprocess.run([sys.executable,'-X','utf8',str(P/script)],stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
        assert cp.returncode==0,'Inspect '+logname+'; no automatic rerun'
        for name,digest in PINS.items():assert sha(P/name)==digest
    review=P/'completed_development_review_v1/manifest.json'
    figures=P/'completed_development_review_v1/scientific_figures_v1/manifest.json'
    assert read(review)['status']=='AUTHENTICATED_COMPLETE_AUTOTIMES_DEVELOPMENT_PENDING_FIGURES_AND_MANUSCRIPT'
    assert read(figures)['status']=='TWO_REAL_AUTOTIMES_SCIENTIFIC_FIGURES_PENDING_VISUAL_QA'
    result=dict(status='COMPLETE_AUTOTIMES_AUTHENTICATION_AND_TWO_FIGURES_PENDING_MANUAL_QA_AND_INTEGRATION',
        time=datetime.now().astimezone().isoformat(),controller_pid=CONTROLLER_PID,controller_created=CONTROLLER_CREATED,
        script_pins=PINS,watcher_sha256=sha(__file__),source_summary_sha256=sha(P/'summary_v1.json'),
        review_manifest_sha256=sha(review),figure_manifest_sha256=sha(figures),
        new_model_fits=0,new_scoring=0,new_target_decoding=False,manual_visual_qa_complete=False,
        manuscript_integrated=False,primary_method_changed=False)
    with completion.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    event(result['status'])
if __name__=='__main__':main()
