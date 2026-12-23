"""Read-only process evidence plus a dated status artifact; never starts/restarts fits."""
import os,sys,datetime,json
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def events(p):return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
now=datetime.datetime.now().astimezone().isoformat()
processes={}
for name,pid in {'main_sequence':54268,'sequence_scorer':22064,'external_sequence_queue':65732,
                 'tabular_scaling_queue':69392,'conditioning_queue':44732,'legacy_CPU_control':68164,
                 'matched_tree16_queue':35568,'matched_tree8_scaling_queue':65616,
                 'chronos_adaptation_queue':22392,'main_hurdle_replication_queue':58516,'external_hurdle_replication_queue':49160}.items():
    try:
        p=psutil.Process(pid);processes[name]={'pid':pid,'create_time':p.create_time(),'cmdline':p.cmdline(),'status':p.status()}
    except psutil.NoSuchProcess:processes[name]={'pid':pid,'status':'NOT_RUNNING_AT_SNAPSHOT'}
ev=events(ROOT/'events_v2.jsonl')
scores=[]
for f in sorted((ROOT/'scoring_v2').glob('*/summary.json')):
    r=read(f);scores.append({'family':r['family'],'origin':r['origin'],
       'rows':r['metrics']['sequence_plus_fixed_fallback']['rows'],
       'rmsle':r['metrics']['sequence_plus_fixed_fallback']['rmsle'],
       'reference_rmsle':r['metrics']['fixed_LGB127']['rmsle'],'relative_gain':r['relative_rmsle_gain_vs_LGB127']})
r={'snapshot':now,'scope':'Live development experiments; all unfinished and queued work labeled explicitly.',
   'completed_tabular_GPU_jobs':44,'completed_main_sequence_GPU_jobs':sum(x.get('state')=='SEQUENCE_JOB_TERMINAL' and x.get('result')=='COMPLETE' for x in ev),
   'main_sequence_planned_jobs':96,'latest_main_sequence_event':ev[-1],
   'external_sequence_queued_jobs':96,'tabular_scaling_queued_GPU_jobs':40,'new_matched_scaling_tree_queued_jobs':8,
   'conditioning_queued_jobs':216,'conditioning_synthetic_contract_checks':read(ROOT/'conditioning_v1/checks_v1.json')['status'],
   'chronos_adaptation_queued_jobs':24,'chronos_adaptation_scope':'12expanded-horizon inference controls+12selector/refit fine-tuning jobs;not yet started.',
   'chronos_native_finetuning_check':read(ROOT/'fine_tuning_v1/native_full_checks_v1.json')['status'],
   'chronos_project_input_check':read(ROOT/'fine_tuning_v1/project_input_checks_v1.json')['status'],
   'main_hurdle_new_queued_fits':32,'external_hurdle_queued_fits':96,
   'external_hurdle_input_check':read(RESEARCH/'external_candidates/cu_bems/hurdle_replication_v1/prior_role_checks_v2.json')['status'],
   'external_hurdle_validation_note':'OctoberPlug prior validation is all positive;binary logloss remains defined. V2 permits this without changing training labels,objectives orhyperparameters.',
   'process_evidence':processes,'main_sequence_completed_scores':scores,
   'conditioning_interpretation':[
       'Two-by-two ablation: historical mean fill for missing target inputs and0.1target standard-deviation floor; same models and budgets.',
       'Native NeuralForecast point-MSE is computed on standardized targets. Flooring scales changes both numerical conditioning and relative weighting of windows; it is not a pure floating-point repair.',
       'The16384window diagnostic measures normalized data deviations, not prediction errors.',
       'Synthetic CPU checkpoint/recipe tests passed for6architectures; the216project GPU jobs are queued and not yet trained.',
       'Conditioning is routine methodology, not a novelty claim. All development origins and arms must be reported.'],
   'final_test_read':False,'SOTA_proven':False,'publication_ready':False}
out=ROOT/'live_status';out.mkdir(exist_ok=True)
path=out/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
path.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'artifact':str(path),'completed_tabular_GPU_jobs':44,'completed_main_sequence_GPU_jobs':r['completed_main_sequence_GPU_jobs'],'scores':scores},ensure_ascii=False),flush=True)
