"""Generate reviewable workers/scorers from previously frozen, verified pipelines."""
import sys,py_compile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from panel import need
OLD=ROOT.parent/'additional_sequence_v1'
FAMILIES="['TimeXer','iTransformer','TimeMixer','TSMixer','TiDE']"
def replace_once(text,old,new):
    need(text.count(old)==1,'Unexpected source structure: '+old)
    return text.replace(old,new)
source=(OLD/'worker.py').read_text(encoding='utf-8')
source=replace_once(source,"implementation='NeuralForecast3.3 TimesNet' if family=='TimesNet' else 'NeuralForecast3.3 xLSTM with NX-AI official mLSTM2.0.6'", "implementation='NeuralForecast3.3 TiDE' if family=='TiDE' else 'Pinned TSLib author network with NeuralForecast training wrapper'")
source=replace_once(source,"if family=='TimesNet':","if family!='TiDE':")
source=replace_once(source,'Package receives full exogenous frame but TimesNet forward consumes historical slice only; synthetic future perturbation invariance checked.','Ten historical calendar/weather variables plus one energy channel; target-channel loss only. Future covariates unused; perturbation invariance checked. No cross-building joint variable axis.')
(ROOT/'worker.py').write_text(source,encoding='utf-8')
source=(OLD/'run.py').read_text(encoding='utf-8')
source=source.replace("['xLSTM_mLSTM','TimesNet']",FAMILIES)
source=source.replace('WAITING_FOR_CHRONOS_ADAPTATION_GPU','WAITING_FOR_CONVERGENCE_EXTENSION_GPU')
source=source.replace("fine_tuning_v1/summary_v1.json","convergence_extension_v1/summary_v1.json")
source=source.replace('COMPLETE_CHRONOS2_ADAPTATION_ABLATION','COMPLETE_PRIOR_GATED1000_STEP_CONVERGENCE_COMPARISON')
source=source.replace('COMPLETE48ADDITIONAL_SEQUENCE_JOBS','COMPLETE120_TSLIB_EXPANSION_JOBS')
source=source.replace('INCOMPLETE_ADDITIONAL_SEQUENCE_JOBS','INCOMPLETE_TSLIB_EXPANSION_JOBS')
source=source.replace('COMPLETE_XLSTM_TIMESNET_TWO_DATASET_COMPARISON','COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON')
source=source.replace('n==48','n==120').replace('n!=48','n!=120').replace("'planned_jobs':48","'planned_jobs':120").replace("'completed_jobs':48","'completed_jobs':120").replace("'real_model_fits':96","'real_model_fits':240")
(ROOT/'run.py').write_text(source,encoding='utf-8')
source=(OLD/'score_main.py').read_text(encoding='utf-8').replace("['xLSTM_mLSTM','TimesNet']",FAMILIES)
source=source.replace('COMPLETE48ADDITIONAL_SEQUENCE_JOBS','COMPLETE120_TSLIB_EXPANSION_JOBS')
(ROOT/'score_main.py').write_text(source,encoding='utf-8')
source=(OLD/'score_external.py').read_text(encoding='utf-8').replace("['xLSTM_mLSTM','TimesNet']",FAMILIES)
source=source.replace("==48,'Incomplete additional sequence predictions'","==120,'Incomplete TSLib expansion predictions'")
source=source.replace('All48prediction jobs completed and all four systems','All120prediction jobs completed and all seven systems')
source=source.replace('all48prediction_jobs_preceded_target_scoring','all120prediction_jobs_preceded_target_scoring')
source=source.replace('COMPLETE_EXTERNAL_XLSTM_TIMESNET_REPLICATION','COMPLETE_EXTERNAL_TSLIB_EXPANSION_REPLICATION')
(ROOT/'score_external.py').write_text(source,encoding='utf-8')
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
print('BUILT_WORKER_CONTROLLER_SCORERS')
