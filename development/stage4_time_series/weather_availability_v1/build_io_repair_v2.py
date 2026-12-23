"""Preserve failed v1; fix Windows Unicode model loading without changing forecasts."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=ROOT/'energy_sensitivity.py';source=p.read_text(encoding='utf-8')
old="lgb.Booster(model_file=spec['path'])";new="lgb.Booster(model_str=Path(spec['path']).read_text(encoding='utf-8'))"
assert source.count(old)==2
source=source.replace(old,new)
for a,b in [('energy_sensitivity.py','energy_sensitivity_v2.py'),('score_energy.py','score_energy_v2.py'),('energy_release_v1','energy_release_v2'),('energy_predictions_v1','energy_predictions_v2'),('energy_prediction_completion_v1','energy_prediction_completion_v2')]:source=source.replace(a,b)
(ROOT/'energy_sensitivity_v2.py').write_text(source,encoding='utf-8')
source=(ROOT/'score_energy.py').read_text(encoding='utf-8').replace('from energy_sensitivity import *','from energy_sensitivity_v2 import *')
for a,b in [('energy_prediction_completion_v1','energy_prediction_completion_v2'),('energy_scoring_v1','energy_scoring_v2'),('energy_completion_v1','energy_completion_v2')]:source=source.replace(a,b)
(ROOT/'score_energy_v2.py').write_text(source,encoding='utf-8')
print('PRESERVED_V1_AND_BUILT_UNICODE_MODEL_IO_V2')
