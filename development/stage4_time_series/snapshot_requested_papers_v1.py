"""Snapshot exact implementation/queue boundaries for the six user-linked papers."""
from pathlib import Path
import json,hashlib,datetime,psutil
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
queues={
 'tslib_expansion_v1':(48248,1791554230.3906965),
 'paper_models_v1':(45376,1791555867.1903095),
 'autotimes_v1':(32808,1791557276.5322113)}
rows=[]
for method,folder,url in [
 ('AutoTimes','autotimes_v1','https://proceedings.neurips.cc/paper_files/paper/2024/file/dcf88cbc8d01ce7309b83d0ebaeb9d29-Paper-Conference.pdf'),
 ('TimeMixer','tslib_expansion_v1','https://proceedings.iclr.cc/paper_files/paper/2024/file/a7ac8a21e5a27e7ab31a5f42a0117bdb-Paper-Conference.pdf'),
 ('iTransformer','tslib_expansion_v1','https://proceedings.iclr.cc/paper_files/paper/2024/file/2ea18fdc667e0ef2ad82b2b4d65147ad-Paper-Conference.pdf'),
 ('ConvTimeNet','paper_models_v1','https://dl.acm.org/doi/10.1145/3701716.3715214'),
 ('TimeMAE','paper_models_v1','https://dl.acm.org/doi/10.1145/3773966.3778007')]:
    path=ROOT/folder;pid,started=queues[folder]
    p=psutil.Process(pid);assert abs(p.create_time()-started)<.01
    release=read(path/'release_v1.json')
    events=[json.loads(x) for x in (path/'events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert events[-1]['state'].startswith('WAITING_'),'Status changed; inspect and revise snapshot'
    rows.append({'method':method,'paper_url':url,'status':'IMPLEMENTATION_CHECKED_AND_QUEUED_NOT_PROJECT_RESULT',
      'live_controller_pid':pid,'controller_created':started,'current_event':events[-1],
      'release':str(path/'release_v1.json'),'release_sha256':sha(path/'release_v1.json'),
      'backend_checks':str(path/'backend_checks_v1.json'),'backend_checks_sha256':sha(path/'backend_checks_v1.json'),
      'scope':'Official source or explicitly documented adaptation; synthetic implementation checks; project GPU fits have not started.'})
rows.append({'method':'TimeXL','paper_url':'https://proceedings.neurips.cc/paper_files/paper/2025/file/c5433ab4056ca58db67be4578c384cba-Paper-Conference.pdf',
 'status':'FEASIBILITY_REVIEWED_NOT_IMPLEMENTED',
 'finding':'Regression extension exists in Appendix G. Public official implementation not located in the examined paper/author resources; this is not a claim that no code exists.',
 'data_issue':'Current energy datasets lack the actual time-aligned event text used by the multimodal method. Past-only numeric summaries/static metadata would be a controlled adaptation, not faithful original-data reproduction.',
 'next_requirement':'Specify prototype encoder and regression objective plus prediction/reflection/refinement LLM loops; verify all retrieval/reflection examples precede the forecast origin. No scored-horizon labels in refinement.'})
result={'status':'FIVE_METHODS_QUEUED_ONE_FEASIBILITY_ONLY','time':datetime.datetime.now().astimezone().isoformat(),
 'papers':rows,'all_six_models_tested':False,'all_six_project_runs_complete':False,
 'AutoTimes_scope':'Pinned GPT2 author variant plus random-frozen and no-LM controls;72jobs144fits, not LLaMA reproduction.',
 'TimeMAE_scope':'Pinned encoder/SSL with forecasting head; scratch200, SSL200+supervised200, scratch400 control; original teacher storage alias repaired.',
 'previous_goal_turn_classification':'Progress: completed and verified literature revision module.',
 'current_turn_progress':['Completed seven-origin two-dataset fixed-checkpoint weather sensitivity findings.','Implemented and checked AutoTimes GPT2 and two mechanism controls; froze and launched live queue controller.'],
 'goal_complete':False,'SOTA_proven':False,'final_test_read':False}
dest=ROOT/'requested_six_papers_status_20261009_2250.json'
assert not dest.exists()
dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(str(dest));print(result['status'])
