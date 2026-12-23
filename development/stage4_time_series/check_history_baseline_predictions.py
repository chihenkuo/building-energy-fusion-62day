"""Independent timestamp-based oracle for saved real-data history forecasts."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from panel import *


def main():
    report=[];pins={str(Path(__file__).resolve()):sha(__file__)}
    for dataset,root,panels in [('main',HERE/'history_baselines_v1',HERE/'prepared_main'),
                                ('CU-BEMS',HERE/'external_history_baselines_v1',HERE/'external_v1/prepared')]:
        release=read(root/'release_v1.json');completed=read(root/'prediction_completion.json')
        verify(completed['prediction_pins']);pins[str(root/'prediction_completion.json')]=sha(root/'prediction_completion.json')
        for origin in release['origins']:
            panel=panels/origin;manifest=read(panel/'manifest.json');cat=pd.read_parquet(panel/'catalog.parquet')
            eligible=cat.loc[cat.sequence_eligible].sort_values('observed_hours_in_last28days')
            rng=np.random.default_rng(20261009)
            selected=sorted(set(eligible.head(4).series_index)|set(rng.choice(eligible.series_index,min(8,len(eligible)),replace=False).tolist()))
            y=np.load(panel/'past_log.npy',mmap_mode='r');mask=np.load(panel/'past_mask.npy',mmap_mode='r')
            alltimes=pd.date_range(manifest['history_start'],origin,freq='h',inclusive='left')
            dates=alltimes[-672:];mapping=pd.read_parquet(panel/'future_mapping.parquet')
            needed=mapping.loc[mapping.series_index.isin(selected)]
            sample=pd.concat([g.iloc[np.unique(np.linspace(0,len(g)-1,min(12,len(g))).astype(int))]
                              for _,g in needed.groupby('series_index')],ignore_index=True)
            checked=0
            for arm in ['mean28d','weekly_mean28d','weekly_latest28d']:
                item=next(x for x in completed['predictions'] if x['origin']==origin and x['arm']==arm)
                frame=pd.read_parquet(item['path']);key='original_row_id' if dataset=='main' else 'row_id'
                values=frame.set_index(key).prediction_log
                for row in sample.itertuples():
                    ix=int(row.series_index);observed=mask[ix,-672:]
                    history=pd.Series(y[ix,-672:][observed].astype('float64'),index=dates[observed])
                    need(len(history)>=168,'Oracle sampled ineligible series')
                    same=history.loc[(history.index.dayofweek==row.timestamp.dayofweek)&(history.index.hour==row.timestamp.hour)]
                    if arm=='mean28d' or same.empty:expected=history.mean()
                    elif arm=='weekly_mean28d':expected=same.mean()
                    else:expected=same.iloc[-1]
                    np.testing.assert_allclose(values.loc[row.original_row_id],expected,rtol=1e-12,atol=1e-12)
                    checked+=1
            report.append({'dataset':dataset,'origin':origin,'sampled_streams':len(selected),'prediction_points_checked':checked,
                'oracle':'Timestamp weekday/hour matching over observed last672hours;truezero retained;meanfallback only if no samephase observation.'})
    out=HERE/'history_baselines_independent_check_v1.json'
    write(out,{'status':'PASS_SEVEN_ORIGIN_SAVED_PREDICTION_TIMESTAMP_ORACLE','checks':report,
        'prediction_points_checked':sum(r['prediction_points_checked'] for r in report),'source_pins':pins,
        'scope':'Sampled numeric oracle plus complete prediction file hash verification;doesnotclaim exhaustive pointwise independent replay.',
        'outer_target_values_read':False,'model_fits':0,'final_test_read':False})
    print(read(out)['status'],sum(r['prediction_points_checked'] for r in report),flush=True)


if __name__=='__main__':main()
