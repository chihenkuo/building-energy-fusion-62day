"""Preserve v1/v2 failures; restore serialized category codes per original contract."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent
source=(ROOT/'energy_sensitivity_v2.py').read_text(encoding='utf-8')
needle="            weather_features=main_weather_features(scenario,origin,job['sites'])"
assert source.count(needle)==1
restoration="""            for col,cat in m['feature_contract']['categoricals'].items():
                codes=x[col].to_numpy()
                need(codes.dtype==np.dtype('int32') and (codes>=-1).all() and (codes<len(cat['values'])).all(),'Invalid stored category code')
                x[col]=pd.Categorical.from_codes(codes,categories=cat['values'],ordered=cat['ordered'])
"""
source=source.replace(needle,restoration+needle)
for a,b in [('energy_sensitivity_v2','energy_sensitivity_v3'),('score_energy_v2','score_energy_v3'),('energy_release_v2','energy_release_v3'),('energy_predictions_v2','energy_predictions_v3'),('energy_prediction_completion_v2','energy_prediction_completion_v3')]:source=source.replace(a,b)
with (ROOT/'energy_sensitivity_v3.py').open('x',encoding='utf-8') as f:f.write(source)
source=(ROOT/'score_energy_v2.py').read_text(encoding='utf-8')
for a,b in [('energy_sensitivity_v2','energy_sensitivity_v3'),('energy_prediction_completion_v2','energy_prediction_completion_v3'),('energy_scoring_v2','energy_scoring_v3'),('energy_completion_v2','energy_completion_v3')]:source=source.replace(a,b)
with (ROOT/'score_energy_v3.py').open('x',encoding='utf-8') as f:f.write(source)
print('PRESERVED_V1_V2_AND_BUILT_CATEGORY_RESTORATION_V3')
