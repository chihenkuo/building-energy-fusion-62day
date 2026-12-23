"""Versioned adaptation of the already-audited paired experiment harness."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'paper_models_v1'
def put(name,text):
    p=ROOT/name
    assert not p.exists(),str(p)
    p.write_text(text,encoding='utf-8',newline='\n')
src=(ROOT.parent/'sequence_models_v2.py').read_text(encoding='utf-8')
body=src[src.index('def train_predict('):src.index('\ndef foundation_predict(')]
body=body.replace("+(list(EXOG) if family not in ['DLinear','PatchTST'] else [])",'')
body=body.replace("'direct_horizon_hours':HORIZON","'forecast_horizon_hours':HORIZON,'recursive_token_hours':96,'recursive_steps':16,'historical_covariates':[]")
body=body.replace("'missing_inputs':'Native zero placeholders; loss and outer normalization use availability mask. Some architectures do not consume the mask explicitly.'", "'missing_inputs':'Zero placeholders; masked shifted next-token objective and masked outer normalization. Author inner normalization is unmasked; this adaptation is disclosed.'")
put('training.py','import gc,json,time\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nimport torch\nfrom models import *\nfrom panel import write\nfrom sequence_models_v2 import fit_eligible_frame\n\n'+body)
worker=(BASE/'worker.py').read_text(encoding='utf-8')
start=worker.index("            implementation=")
end=worker.index('        return pred,detail',start)
worker=worker[:start]+'''            implementation='Pinned author AutoTimes GPT2, frozen backbone, trained two-layer MLP tokenizer/detokenizer; random-frozen and no-LM controls',
            training_budget='200 selector updates maximum, same preceding62day full recursive forecast validation; refit selected step count',
            objective='Masked shifted96hour next-token prediction across672hour context',
            adaptation='No timestamp embeddings, matching author GPT2 script; common1488hour training-window support; masked outer scaling plus author inner normalization; constant LR0.002 instead of author ten-epoch cosine schedule',
            pretraining='openai-community/gpt2 revision607a30d783dfa663caf39e06633721c8d4cfcd7e' if family=='AutoTimes_GPT2' else 'No pretrained weights in predictive backbone',
            future_covariates=[],historical_covariates=[])
'''+worker[end:]
put('worker.py',worker)
old="['ConvTimeNet','TimeMAE_scratch','TimeMAE_SSL','TimeMAE_scratch400']"
new="['AutoTimes_GPT2','AutoTimes_RandomFrozen','AutoTimes_NoLM']"
for name in ['run.py','score_main.py','score_external.py']:
    s=(BASE/name).read_text(encoding='utf-8').replace(old,new)
    s=s.replace('COMPLETE96_PAPER_MODEL_JOBS','COMPLETE72_AUTOTIMES_JOBS')
    s=s.replace('INCOMPLETE_PAPER_MODEL_JOBS','INCOMPLETE_AUTOTIMES_JOBS')
    s=s.replace('COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON','COMPLETE_AUTOTIMES_TWO_DATASET_COMPARISON')
    s=s.replace('n==96','n==72').replace('n!=96','n!=72').replace("'planned_jobs':96","'planned_jobs':72").replace("'completed_jobs':96","'completed_jobs':72")
    s=s.replace("'real_supervised_model_fits':192,'real_SSL_fits':48","'real_supervised_model_fits':144,'real_SSL_fits':0")
    s=s.replace("==96,'Incomplete TSLib expansion predictions'","==72,'Incomplete AutoTimes predictions'")
    s=s.replace('All96prediction','All72prediction').replace('all96prediction','all72prediction')
    s=s.replace('COMPLETE_EXTERNAL_PAPER_MODEL_REPLICATION','COMPLETE_EXTERNAL_AUTOTIMES_REPLICATION')
    if name=='run.py':
        s=s.replace('WAITING_FOR_TSLIB_EXPANSION_GPU','WAITING_FOR_PAPER_MODELS_GPU')
        s=s.replace("HERE/'tslib_expansion_v1/summary_v1.json'","HERE/'paper_models_v1/summary_v1.json'")
        s=s.replace('COMPLETE_FIVE_TSLIB_MODELS_TWO_DATASET_COMPARISON','COMPLETE_CONVTIMENET_TIMEMAE_TWO_DATASET_COMPARISON')
    put(name,s)
print('BUILT_PIPELINE')
