"""Versioned Unicode serialization repair; never changes running GPU sources."""
from pathlib import Path
import json,hashlib
BASE=Path(__file__).resolve().parent
DEST=BASE/'cpu_recovery_v2'
DEST.mkdir(exist_ok=False)
def emit(name,text): (DEST/name).write_text(text,encoding='utf-8')
old=(BASE/'models.py').read_text(encoding='utf-8')
needle="model.booster_.save_model(str(out/'model.txt'));best=int(model.best_iteration_)"
assert old.count(needle)==1
replacement="""best=int(model.best_iteration_)
        path=out/'model.txt';path.write_text(model.booster_.model_to_string(num_iteration=best),encoding='utf-8')
        restored=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        np.testing.assert_allclose(restored.predict(ev.iloc[:256],num_threads=2),model.predict(ev.iloc[:256]),rtol=0,atol=1e-12)
        write(out/'serialization_check.json',{'unicode_path':str(path),'reloaded_prediction_parity':True,'rows':min(256,len(ev))})"""
emit('models_v2.py',old.replace(needle,replacement))
for name,source in [('matched_job.py',BASE/'run_job.py'),('scaling_job.py',BASE/'scaling_v1/tree_scaling_job.py')]:
    text=source.read_text(encoding='utf-8').replace('from models import','from models_v2 import')
    if name=='matched_job.py':
        text=text.replace('from common import *',"import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent.parent))\nfrom common import *")
    else:
        text=text.replace("root=Path(__file__).resolve().parent/'prepared_v1'","root=HERE/'scaling_v1/prepared_v1'")
    emit(name,text)
emit('repair_manifest.json',json.dumps({'reason':'LightGBM native save_model cannot write this Unicode Windows path; fit parameters unchanged.',
  'original_models_sha256':hashlib.sha256(old.encode()).hexdigest(),'shared_original_modified':False,
  'change':'UTF-8 Python write_text of model_to_string, reload and prediction parity check.',
  'rerun':'Only8 failed LightGBM matched jobs; retain and verify8 successful XGBoost jobs. Then run8 unstarted scaling trees.'},indent=2))
print(DEST)
