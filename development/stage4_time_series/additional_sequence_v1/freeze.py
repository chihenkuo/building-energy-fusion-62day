import sys,datetime,py_compile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
ROOT=Path(__file__).resolve().parent
need(not (ROOT/'release_v1.json').exists(),'Already frozen')

def replace_once(text,old,new):
    need(text.count(old)==1,'Unexpected scorer source structure:'+old)
    return text.replace(old,new)

source=(HERE/'score_sequence_family.py').read_text(encoding='utf-8')
source=replace_once(source,'from panel import *',"import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent))\nfrom panel import *\nROOT=Path(__file__).resolve().parent")
source=replace_once(source,"FAMILIES=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT','Chronos2','TimesFM3']","FAMILIES=['xLSTM_mLSTM','TimesNet']")
source=replace_once(source,'def score(family,origin,dest):',"def score(family,origin,dest):\n    verify(read(ROOT/'release_v1.json')['pins'])\n    need(read(ROOT/'predictions_summary_v1.json')['status']=='COMPLETE48ADDITIONAL_SEQUENCE_JOBS','Incomplete paired experiment')")
source=replace_once(source,"out=HERE/'runs/run_v2'/", "out=ROOT/'runs/run_v1/main'/")
source=replace_once(source,"verify(r['artifact_pins']);p=out/", "need(r['details']['checkpoint_reload_prediction_verified'],'Unverified checkpoint');verify(r['artifact_pins']);p=out/")
(ROOT/'score_main.py').write_text(source,encoding='utf-8')
source=(HERE/'external_v1/score_external_sequence.py').read_text(encoding='utf-8')
source=replace_once(source,"completed=read(EXT/'summary_v1.json');need(completed['completed_jobs']==completed['planned_jobs']==96,'Incomplete external sequence predictions')", "verify(release['pins']);completed=read(EXT/'predictions_summary_v1.json');need(completed['completed_jobs']==completed['planned_jobs']==48,'Incomplete additional sequence predictions')")
source=replace_once(source,"families=['DLinear','LSTM','TCN','NHITS','PatchTST','TFT','Chronos2','TimesFM3']", "families=['xLSTM_mLSTM','TimesNet']")
source=replace_once(source,"dest=EXT/'scoring_v1'", "dest=EXT/'external_scoring_v1'")
source=replace_once(source,"out=EXT/'runs/run_v1'/", "out=EXT/'runs/run_v1/external'/")
source=replace_once(source,"receipt=read(out/'result.json');verify(receipt['artifact_pins'])", "receipt=read(out/'result.json');need(receipt['details']['checkpoint_reload_prediction_verified'],'Unverified checkpoint');verify(receipt['artifact_pins'])")
source=source.replace('All96fits completed and all nine systems','All48prediction jobs completed and all four systems').replace('all96prediction_jobs_preceded_target_scoring','all48prediction_jobs_preceded_target_scoring').replace('COMPLETE_EXTERNAL_SEQUENCE_DEVELOPMENT_REPLICATION','COMPLETE_EXTERNAL_XLSTM_TIMESNET_REPLICATION')
(ROOT/'score_external.py').write_text(source,encoding='utf-8')
need(read(HERE/'xlstm_v1/backend_checks_v1.json')['status']=='PASS_OFFICIAL_MLSTM_FULL_HORIZON_TRAIN_VALIDATE_SAVE_RELOAD','Missing xLSTM check')
need(read(ROOT/'timesnet_checks_v1.json')['status']=='PASS_TIMESNET_AUTHOR_BLOCK_AND_FULL_HORIZON_CHECKPOINT','Missing TimesNet check')
main=read(HERE/'release_v2.json');external=read(HERE/'external_v1/release_v1.json');pins={**main['pins'],**external['pins']}
paths=list(ROOT.glob('*.py'))+[ROOT/'timesnet_checks_v1.json',HERE/'xlstm_v1/model.py',HERE/'xlstm_v1/check_backend.py',HERE/'xlstm_v1/backend_checks_v1.json',HERE/'release_v2.json',HERE/'external_v1/release_v1.json',HERE/'fine_tuning_v1/release_v1.json',HERE/'score_sequence_family.py',HERE/'external_v1/score_external_sequence.py']
paths+=list((HERE/'xlstm_v1/vendor/xlstm_official/xlstm').rglob('*.py'))
paths += [RESEARCH/'reference_sources/timesnet_official_v1'/p for p in ['models/TimesNet.py','layers/Conv_Blocks.py','layers/Embed.py']]
for path in paths:pins[str(path.resolve())]=sha(path)
for path in ROOT.glob('*.py'):py_compile.compile(str(path),doraise=True)
jobs=[]
for dataset,origins,meters in [('main',['2016-07-01','2016-06-01','2016-08-01'],range(4)),('external',['2019-01-01','2019-04-01','2019-07-01','2019-10-01'],range(3))]:
    for origin in origins:
        for family in ['xLSTM_mLSTM','TimesNet']:
            for meter in meters:jobs.append(dict(dataset=dataset,origin=origin,family=family,meter=meter))
need(len(jobs)==48,'Wrong job roster');verify(pins)
write(ROOT/'release_v1.json',{'status':'FROZEN48_XLSTM_TIMESNET_TWO_DATASET_JOBS','pins':pins,'package_versions':main['package_versions'],
    'created_at':datetime.datetime.now().astimezone().isoformat(),'jobs':jobs,'wall_seconds_per_job':5400,'real_model_fits_planned':96,
    'context_hours':CONTEXT,'horizon_hours':HORIZON,'selector_budget_steps':200,'random_seed':20261009,
    'xLSTM':'NX-AI official mLSTM2.0.6 commit ab22eadbd245f293dd8dec38ed29963d73758a12 via NeuralForecast3.3; 2blocks width64; not sLSTM or pretrained xLSTM7B',
    'TimesNet':'NeuralForecast3.3 adaptation; author core block forward and input gradient exact; package normalization/embedding differ. Official source commit4e938a1767106324dd753b2a44832bf870a0252e.',
    'exogenous_scope':{'xLSTM_mLSTM':'Historical and future calendar/weather','TimesNet':'Historical calendar/weather only; future perturbation invariance checked'},
    'evaluation':'All48 predictions and checkpoint reloads before new candidate scoring; fixed existing fallback; main3origins and external4origins.',
    'scope':'Matched compact development screen, not exhaustive tuning, convergence proof, SOTA or final-test validation.',
    'final_test_read':False,'novelty_claim':False})
print(sha(ROOT/'release_v1.json'),len(jobs),flush=True)
