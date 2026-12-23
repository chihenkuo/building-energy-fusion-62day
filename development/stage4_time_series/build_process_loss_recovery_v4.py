"""Freeze continuation after live inspection confirmed all queue processes absent."""
from pathlib import Path
import json, hashlib, datetime, psutil

TS=Path(__file__).resolve().parent
H=TS/'fine_tuning_v4'
V3=TS/'fine_tuning_v3'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)

def main():
    gone=[22392,30196,63244,61784,37744,48248,45376,32808]
    assert all(not psutil.pid_exists(pid) for pid in gone),'A previous process ID is live; review its identity'
    conflicting=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        cmd=' '.join(p.info['cmdline'] or [])
        if p.pid!=psutil.Process().pid and 'python' in (p.info['name'] or '').lower() and ('fine_tuning_v' in cmd or any(x in cmd for x in ['additional_sequence_v1','convergence_extension_v1','tslib_expansion_v1','paper_models_v1','autotimes_v1'])):
            conflicting.append(p.info)
    assert not conflicting,conflicting
    source=read(V3/'release.json')
    for p,d in source['pins'].items():assert sha(p)==d,p
    H.mkdir(exist_ok=False)
    for name in ['finetune_job.py','score_finetuning.py']:
        (H/name).write_bytes((V3/name).read_bytes())
    jobs=[];pins=dict(source['pins'])
    pins[str((V3/'release.json').resolve())]=sha(V3/'release.json')
    pins[str((V3/'events.jsonl').resolve())]=sha(V3/'events.jsonl')
    for job in source['jobs']:
        name=f"{job['origin']}_Chronos2_meter{job['meter']}"
        old=TS/'fine_tuning_v1/runs/run_v1'/job['arm']/name
        repaired=V3/'runs'/job['arm']/name
        options=[p for p in [old,repaired] if (p/'result.json').exists()]
        assert len(options)<=1
        if options:
            p=options[0];r=read(p/'result.json')
            assert r['status']=='COMPLETE_SEQUENCE_PREDICTIONS_AWAITING_INDEPENDENT_SCORING'
            assert r['meter']==job['meter'] and r['details']['arm']==job['arm']
            assert datetime.datetime.fromisoformat(r['origin'])==datetime.datetime.fromisoformat(job['origin'])
            assert not r['final_test_read'] and not r['outer_target_values_read']
            for item,d in r['artifact_pins'].items():assert sha(item)==d,item
            assert sha(p/'predictions_with_fallback_required.parquet')==r['prediction_sha256']
            pins[str((p/'result.json').resolve())]=sha(p/'result.json')
            jobs.append(dict(**job,mode='reuse_complete',path=str(p.resolve())))
        else:
            partial=[p for p in [old,repaired] if p.exists()]
            if partial:
                assert len(partial)==1 and job==dict(origin='2016-07-01',arm='full_finetune',meter=3)
                p=partial[0]
                assert not (p/'refit').exists() and not (p/'selected_steps.json').exists()
                curve=[json.loads(line) for line in (p/'selection_curve.jsonl').read_text().splitlines()]
                assert max(row['step'] for row in curve)==25
                for item in p.rglob('*'):
                    if item.is_file():pins[str(item.resolve())]=sha(item)
                log=p.parent/(name+'.log');pins[str(log.resolve())]=sha(log)
            jobs.append(dict(**job,mode='restart_interrupted_selector' if partial else 'run_fixed_worker',
                path=str((H/'runs'/job['arm']/name).resolve()),
                preserved_partial=str(partial[0].resolve()) if partial else None))
    assert len(jobs)==24 and sum(j['mode']=='reuse_complete' for j in jobs)==7
    chain=[]
    for folder in ['additional_sequence_v1','convergence_extension_v1','tslib_expansion_v1','paper_models_v1','autotimes_v1']:
        root=TS/folder;events=root/'events.jsonl';lines=[json.loads(x) for x in events.read_text().splitlines()]
        assert len(lines)==1 and lines[0]['state'].startswith('WAITING_FOR_'),folder
        assert not (root/'runs').exists() and not (root/'summary_v1.json').exists()
        original=root/'run.py';code=original.read_text(encoding='utf8')
        guards=[line for line in code.splitlines() if "need(not (ROOT/'events.jsonl').exists()" in line]
        assert len(guards)==1
        guard="    need(sha(ROOT/'events.jsonl')=='"+sha(events)+"','Original wait log changed; review before continuation')\n    need(not (ROOT/'runs').exists() and not (ROOT/'summary_v1.json').exists(),'Downstream already started')"
        derived=code.replace(guards[0],guard)
        dest=root/'run_after_process_loss_20261010.py'
        with dest.open('x',encoding='utf8',newline='\n') as f:f.write(derived)
        compile(derived,str(dest),'exec')
        release=root/'release_v1.json'
        # Old scripts and workers remain byte-for-byte intact. Only the waiting
        # guard changes in the derived controller; training and scoring do not.
        pins[str(dest.resolve())]=sha(dest)
        pins[str(original.resolve())]=sha(original)
        pins[str(release.resolve())]=sha(release)
        chain.append(dict(folder=folder,runner=str(dest.resolve()),release=str(release.resolve()),
            release_sha256=sha(release),original_wait_event_sha256=sha(events),
            original_controller_sha256=sha(original),derived_controller_sha256=sha(dest),
            original_controller_pid=lines[0]['pid']))
    controller=TS/'process_loss_queue_v4_source.py'
    (H/'repair_queue.py').write_bytes(controller.read_bytes())
    for name in ['repair_queue.py','finetune_job.py','score_finetuning.py']:
        pins[str((H/name).resolve())]=sha(H/name)
    audit=dict(checked_at=datetime.datetime.now().astimezone().isoformat(),missing_pids=gone,
        conflicting_queue_processes=conflicting,interruption_cause='Unknown; process absence verified twice with CIM then psutil',
        completed_jobs_reused=7,interrupted_job='2016-07-01/full_finetune/meter3',
        preserved_partial_last_logged_step=25,interrupted_job_restart='Same pinned weights, seed, data and original 200-step selector/refit policy in new directory; no checkpoint resume claim',
        original_directories_preserved=True,downstream_wait_only_controllers=len(chain))
    write(H/'process_loss_audit.json',audit)
    pins[str((H/'process_loss_audit.json').resolve())]=sha(H/'process_loss_audit.json')
    release=dict(status='FROZEN_CONTINUATION_AFTER_VERIFIED_PROCESS_LOSS',created_at=audit['checked_at'],
        jobs=jobs,downstream_chain=chain,pins=pins,wall_seconds_per_job=source['wall_seconds_per_job'],
        missing_prior_pids=gone,original_release_sha256=source['original_release_sha256'],
        prior_release_sha256=sha(V3/'release.json'),fixed_roster_unchanged=True,
        extra_architecture_or_hyperparameter_search=False,final_test_read=False)
    write(H/'release.json',release)
    print(json.dumps(dict(release_sha256=sha(H/'release.json'),**audit),ensure_ascii=False))

if __name__=='__main__':main()
