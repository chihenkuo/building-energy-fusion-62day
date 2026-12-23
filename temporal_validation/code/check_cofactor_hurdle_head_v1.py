"""Actual selector/refit parity with the parent using ignored constant padding."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,importlib.util,tempfile
import numpy as np
import pandas as pd
from hurdle_training_v1 import load_head,sha,write
H=Path(__file__).resolve().parent

def main():
    deriv=json.loads((H/'cofactor_hurdle_head_derivation_v1.json').read_text())
    assert sha(deriv['source'])==deriv['source_sha256'] and sha(deriv['derived'])==deriv['derived_sha256']
    source=Path(deriv['source']).read_text(encoding='utf8');derived=Path(deriv['derived']).read_text(encoding='utf8')
    assert derived.replace(deriv['new_guard'],deriv['old_guard'])==source
    module=load_head('cofactor2021');spec=importlib.util.spec_from_file_location('parent_hurdle_test',deriv['source'])
    parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
    assert module.COMMON==parent.COMMON and module.CAP==parent.CAP==9999 and module.PATIENCE==parent.PATIENCE==60
    rng=np.random.default_rng(20261010);cols=['hour_sin','hour_cos','week_sin','week_cos','year_sin','year_cos',
        'air_temperature','air_temperature_missing','hour','day_of_week','month','building_id']
    x=pd.DataFrame(rng.normal(size=(4096,11)).astype('float32'),columns=cols[:-1]);x['building_id']=pd.Categorical(rng.integers(0,4,4096))
    y=np.maximum(.5+x.hour_sin.to_numpy()+rng.normal(0,.3,len(x)),0).astype('float32')
    padded=x.copy()
    for i in range(45):padded[f'ignored_constant_{i}']=np.float32(0)
    checks=[]
    with tempfile.TemporaryDirectory(prefix='cofactor_hurdle_recipe_') as tmp:
        tmp=Path(tmp)
        for mod in [module,parent]:mod.CAP=32;mod.PATIENCE=8
        for head in ['occurrence','positive_log']:
            a=module.fit_head(head=head,phase='selector',train_features=x.iloc[:3584],train_log_target=y[:3584],
                predict_features=x.iloc[3584:],inner_es_log_target=y[3584:],destination=tmp/f'new_{head}_selector')
            b=parent.fit_head(head=head,phase='selector',train_features=padded.iloc[:3584],train_log_target=y[:3584],
                predict_features=padded.iloc[3584:],inner_es_log_target=y[3584:],destination=tmp/f'old_{head}_selector')
            assert a['rounds']==b['rounds'];np.testing.assert_allclose(a['prediction'],b['prediction'],rtol=0,atol=1e-12)
            av=json.loads((tmp/f'new_{head}_selector/selector.json').read_text());bv=json.loads((tmp/f'old_{head}_selector/selector.json').read_text())
            np.testing.assert_array_equal(av['metric_history'],bv['metric_history'])
            for mod,frame,name in [(module,x,'new'),(parent,padded,'old')]:
                out=mod.fit_head(head=head,phase='refit',train_features=frame,train_log_target=y,predict_features=frame.iloc[-128:],
                    fixed_rounds=a['rounds'],seed=20261010,destination=tmp/f'{name}_{head}_refit')
                if name=='new':first=out
                else:np.testing.assert_allclose(first['prediction'],out['prediction'],rtol=0,atol=1e-12)
            checks.append(dict(head=head,rounds=a['rounds'],selector_curves_exact=True,all_selector_and_refit_predictions_match=True))
    # Parent already permits all-positive validation; enforce training needs both.
    module.subset_for_head(x.iloc[:10],np.ones(10),'occurrence',require_both=False)
    try:module.subset_for_head(x.iloc[:10],np.ones(10),'occurrence')
    except ValueError:pass
    else:raise AssertionError('Single class training accepted')
    write(H/'cofactor_hurdle_recipe_checks_v1.json',dict(status='PASS_ACTUAL_EIGHT_FITS_PARENT_SELECTOR_AND_REFIT_PARITY',
        real_model_fits=8,synthetic_only=True,production_parameters_unchanged=True,checks=checks,
        source_pins={str(p.resolve()):sha(p) for p in [Path(__file__),Path(deriv['source']),Path(deriv['derived']),H/'hurdle_training_v1.py']}))
    print('PASS_ACTUAL_EIGHT_FITS_PARENT_SELECTOR_AND_REFIT_PARITY')

if __name__=='__main__':main()
