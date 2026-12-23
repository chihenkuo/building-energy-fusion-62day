"""Read-only descriptive support diagnostics on completed July-August predictions."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
pa.set_cpu_count(2);pa.set_io_thread_count(2)
HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1];CACHE=RESEARCH/'data_cache';RUN=HERE/'run_v1';BASE=RESEARCH/'experiments'/'meter_models_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(y,p):
    err=np.square(y.astype('float64')-p.astype('float64'))
    return {'n':len(y),'rmsle':float(np.sqrt(err.mean())) if len(y) else None,'sse':float(err.sum())}

def main():
    manifest=json.loads((RUN/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status']=='completed'
    pred=pd.read_parquet(RUN/'dev_predictions.parquet')
    base=pd.read_parquet(BASE/'dev_predictions.parquet',columns=['original_row_id','target_log','meter_lgb_clean'])
    assert np.array_equal(pred.original_row_id.to_numpy(),base.original_row_id.to_numpy())
    assert np.array_equal(pred.target_log.to_numpy(),base.target_log.to_numpy())
    ids=np.load(BASE/'train_row_ids.npy',allow_pickle=False)
    fit=ds.dataset(CACHE/'train_month01_06.parquet',format='parquet').to_table(
        columns=['original_row_id','building_id','meter','air_temperature'],
        filter=ds.field('original_row_id').isin(ids)).to_pandas()
    assert np.array_equal(np.sort(fit.original_row_id.to_numpy()),ids)
    grouped=fit.groupby(['building_id','meter']).agg(fit_n=('original_row_id','size'),
        temperature_n=('air_temperature','count'),temperature_min=('air_temperature','min'),
        temperature_max=('air_temperature','max'),temperature_mean=('air_temperature','mean'))
    feature=pd.read_parquet(CACHE/'dev_month07_08.parquet',columns=['original_row_id','air_temperature'])
    assert np.array_equal(pred.original_row_id.to_numpy(),feature.original_row_id.to_numpy())
    pred['meter_lgb_clean']=base.meter_lgb_clean.to_numpy()
    pred['air_temperature']=feature.air_temperature.to_numpy()
    pred=pred.join(grouped,on=['building_id','meter'],validate='many_to_one')
    assert len(pred)==manifest['dev_rows']
    pred['temperature_support']=np.select([
        pred.fit_n.isna(),pred.air_temperature.isna(),pred.temperature_n.fillna(0).eq(0),
        pred.air_temperature.lt(pred.temperature_min),pred.air_temperature.gt(pred.temperature_max)],
        ['unseen_building_meter','missing_current_temperature','no_fit_temperature','below_fit_range','above_fit_range'],default='inside_fit_range')
    pred['fit_support']=pd.cut(pred.fit_n.fillna(0),[-1,0,99,399,np.inf],labels=['unseen','1_to_99','100_to_399','400_or_more']).astype(str)
    families=['time_only_profile_clean','climate_profile_clean','meter_climate_features_clean','meter_climate_residual_clean','meter_lgb_clean']
    comparisons=[('climate_profile_clean','time_only_profile_clean'),('meter_climate_features_clean','meter_lgb_clean'),('meter_climate_residual_clean','meter_lgb_clean')]
    def describe(df):
        y=df.target_log.to_numpy(dtype='float64');zero=y==0
        out={'n':len(df),'zero_rows':int(zero.sum()),'metrics':{f:stat(y,df[f].to_numpy()) for f in families},'comparisons':{}}
        for a,b in comparisons:
            delta=np.square(y-df[a].to_numpy())-np.square(y-df[b].to_numpy())
            out['comparisons'][a+'_minus_'+b]={'delta_sse':float(delta.sum()),'zero_delta_sse':float(delta[zero].sum()),'positive_delta_sse':float(delta[~zero].sum())}
        return out
    result={'scope':'July-August development descriptive association only; no new model or tuning',
        'fit_history':'Only exact authorized clean sample. Support stats use no target column.',
        'overall':describe(pred),'by_meter':{},'temperature_support':{},'fit_support':{},
        'interpretation_limits':['Time-only/climate pure profiles have matched hierarchy but different basis size.',
            'The two tree families both contain climate features; no matched time-only+tree experiment has been run.',
            'Associations across support strata do not establish a causal explanation.',
            'Zero observations are retained and do not automatically indicate a faulty meter.',
            'Development has been reused; these results are not untouched confirmation or SOTA evidence.']}
    for dim in ('meter','temperature_support','fit_support'):
        key='by_meter' if dim=='meter' else dim
        for value,df in pred.groupby(dim,observed=True):result[key][str(value)]=describe(df)
        assert sum(r['n'] for r in result[key].values())==len(pred)
        for family in families:
            assert np.isclose(sum(r['metrics'][family]['sse'] for r in result[key].values()),result['overall']['metrics'][family]['sse'],rtol=1e-12,atol=1e-6)
    result['source_sha256']={str(p.relative_to(RESEARCH)):sha(p) for p in [RUN/'dev_predictions.parquet',BASE/'dev_predictions.parquet',BASE/'train_row_ids.npy',Path(__file__)]}
    (RUN/'support_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Climate profile support diagnostics','','Descriptive development association; no new fitting or parameter choice. Training support uses only the authorized clean IDs and no target column.','',
        '| Temperature support | Rows | Climate feature RMSLE | Climate residual RMSLE | Strong baseline RMSLE |','|---|---:|---:|---:|---:|']
    for key,row in result['temperature_support'].items():
        m=row['metrics'];lines.append(f"| {key} | {row['n']:,} | {m['meter_climate_features_clean']['rmsle']:.6f} | {m['meter_climate_residual_clean']['rmsle']:.6f} | {m['meter_lgb_clean']['rmsle']:.6f} |")
    lines.extend(['','All rows reconcile across temperature and history-support strata. Detailed meter, zero/positive SSE partitions and provenance hashes are in `support_diagnostics.json`.','']+['- '+x for x in result['interpretation_limits']])
    (RUN/'support_diagnostics.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'overall':result['overall'],'temperature_strata_counts':{k:v['n'] for k,v in result['temperature_support'].items()}},indent=2))
if __name__=='__main__':main()
