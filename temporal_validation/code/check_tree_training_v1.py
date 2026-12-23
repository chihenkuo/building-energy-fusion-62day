"""Real LightGBM parity against the previously used COFACTOR implementation."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json,tempfile,datetime
import numpy as np
import pandas as pd
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'independent_january_preparation_v1'))
import cofactor_tree_forecast_v1 as runner
from training_population_v1 import prepare,UNITS,META
from tree_training_v1 import fit,sha,write

def main():
    n=1600;origin=pd.Timestamp('2021-01-01');hours=np.tile(np.arange(n),3);series=np.repeat(np.arange(3),n)
    meta=pd.DataFrame(dict(original_row_id=np.arange(len(hours),dtype='int64'),building_id=6396+series,
        meter=np.zeros(len(hours),dtype='int64'),site_id=series,timestamp=origin-pd.Timedelta(hours=n)+pd.to_timedelta(hours,unit='h')))[META]
    native=np.maximum(0,5+np.sin(hours/24)+series+np.random.default_rng(7).normal(0,.1,len(hours)));native[8]=np.nan;native[9]=0
    population,audit=prepare(meta,native,dataset='cofactor2021',outer_origin='2021-01-01',target_unit=UNITS['cofactor2021'],seed=20261009,validation_cap=None)
    cat=pd.DataFrame(dict(series_index=np.arange(3),building_id=[6396,6397,6398],site_id=np.arange(3)))
    cols=['hour_sin','hour_cos','week_sin','week_cos','year_sin','year_cos','air_temperature','dew_temperature','air_temperature_missing','dew_temperature_missing']
    e=np.random.default_rng(3).normal(size=(3,n+48,10)).astype('float32');e[:,:,8:]=0
    keep=np.isfinite(native);x=runner.legacy.features(cat,e,[0,1,2],series[keep],hours[keep],origin-pd.Timedelta(hours=n),cols)
    x.index=pd.Index(population.original_row_id,name='original_row_id')
    fs=np.repeat(np.arange(3),48);fh=np.tile(np.arange(n,n+48),3)
    px=runner.legacy.features(cat,e,[0,1,2],fs,fh,origin-pd.Timedelta(hours=n),cols);px.index=pd.Index(10000+np.arange(len(px)),name='original_row_id')
    proxy=px.copy();proxy['air_temperature']+=np.float32(.4)
    future={'observed_weather':px,'past_weather_proxy':proxy}
    with tempfile.TemporaryDirectory(prefix='tree_parity_') as temp:
        out=Path(temp)
        p,receipt=fit(population,x,future,dataset='cofactor2021',meter=0,out=out/'new',cap=32,patience=8)
        (out/'legacy').mkdir()
        q,rounds=runner.legacy.fit(x,population.target_log.to_numpy(),population.selection_validation.to_numpy(),future,out/'legacy',cap=32,patience=8)
        assert receipt['selected_rounds']==rounds and receipt['real_model_fits']==4
        for scenario in p:np.testing.assert_array_equal(p[scenario],q[scenario])
        a=json.loads((out/'new/selection_curve.json').read_text());b=json.loads((out/'legacy/selection_curve.json').read_text());assert a==b
        for seed in receipt['seeds']:
            assert (out/'new'/f'model_seed{seed}.txt').read_bytes()==(out/'legacy'/f'model_seed{seed}.txt').read_bytes()
        rejected=[]
        def reject(name,hist=x,forecast=future):
            try:fit(population,hist,forecast,dataset='cofactor2021',meter=0,out=out/name,cap=32,patience=8)
            except (ValueError,AssertionError):rejected.append(name)
            else:raise AssertionError('Accepted '+name)
            assert not (out/name).exists()
        reject('misordered_historical_identity',hist=x.iloc[::-1])
        bad=px.copy();bad['building_id']=bad.building_id.cat.reorder_categories([6398,6397,6396]);reject('category_code_order',forecast={'observed_weather':bad})
        bad=x.copy();bad['target_log']=population.target_log.to_numpy();reject('target_predictor',hist=bad)
        bad=proxy.copy();bad.index=bad.index+1;bad.index.name='original_row_id';reject('different_scenario_row_ids',forecast={'observed_weather':px,'past_weather_proxy':bad})
        bad=px.drop(columns=['hour_sin']);reject('missing_feature',forecast={'observed_weather':bad})
        report=dict(status='PASS_REAL_LIGHTGBM32ROUND_EXACT_LEGACY_PARITY_AND_FIVE_PREFIT_REJECTIONS',
            checked_at=datetime.datetime.now().astimezone().isoformat(),source_data='Synthetic native historical values and covariates',
            historical_rows=len(population),forecast_rows_per_scenario=len(px),scenarios=list(p),selected_rounds=rounds,
            real_model_fits=8,full_saved_refit_model_bytes_identical=True,selection_curve_identical=True,
            all_scenario_predictions_identical=True,rejected_before_fit=rejected,
            actual_reserved_sources_opened=False,production_budget_tested=False,
            source_pins={str(z.resolve()):sha(z) for z in [Path(__file__),H/'tree_training_v1.py',H/'training_population_v1.py',Path(runner.__file__),runner.TREE/'worker.py']})
    write(H/'tree_training_checks_v1.json',report)
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
