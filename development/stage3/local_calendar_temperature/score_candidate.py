"""Independent scoring of all completed local baseline outputs; no model fitting."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import io_contract as io
sys.path.insert(0,str(io.HERE.parent/'forward_validation_scoring'))
import score_forward as metric


def check_completion(c):
    io.need(c['status'] == 'COMPLETE_LOCAL_BASELINE_PREDICTIONS' and c['source_unchanged'] and
            not c['outer_targets_read'] and not c['final_test_accessed'], 'Prediction stage incomplete')
    expected = {(o,a) for o in io.ORIGINS for a in io.ARMS}
    io.need(c['origins'] == list(io.ORIGINS) and c['arms'] == list(io.ARMS) and
            c['primary'] == 'local_temperature' and c['system_fits'] == 6, 'Candidate roster changed')
    for label in ('fits','predictions'):
        keys = [(x['origin'],x['arm']) for x in c[label]]
        io.need(len(keys) == 6 and set(keys) == expected, 'Incomplete/duplicate '+label)


def aggregate(results):
    systems = ('reference',*io.ARMS)
    io.need(set(results) == set(io.ORIGINS) and all(set(x) == set(systems) for x in results.values()), 'Wrong metric roster')
    summary = {}
    for name in systems:
        r = [results[o][name] for o in io.ORIGINS]
        summary[name] = {'equal_origin_rmsle':float(np.mean([x['rmsle'] for x in r])),
            'equal_origin_macro':float(np.mean([x['macro_building_meter_rmsle'] for x in r])),
            'per_meter_equal_origin_rmsle':{str(m):float(np.mean([x['per_meter_rmsle'][str(m)] for x in r])) for m in range(4)}}
    comparisons = []
    for candidate,reference in [('local_temperature','reference'),('local_calendar','reference'),('local_temperature','local_calendar')]:
        a,b = summary[candidate],summary[reference]
        comparisons.append({'candidate':candidate,'reference':reference,
            'equal_origin_rmsle_gain_pct':100*(1-a['equal_origin_rmsle']/b['equal_origin_rmsle']) if b['equal_origin_rmsle'] > 0 else None,
            'absolute_rmsle_change':a['equal_origin_rmsle']-b['equal_origin_rmsle'],
            'macro_absolute_change':a['equal_origin_macro']-b['equal_origin_macro'],
            'origins_improved':sum(results[o][candidate]['rmsle'] < results[o][reference]['rmsle'] for o in io.ORIGINS),
            'per_meter_change':{str(m):a['per_meter_equal_origin_rmsle'][str(m)]-b['per_meter_equal_origin_rmsle'][str(m)] for m in range(4)}})
    return summary,comparisons


def strata(meta, raw, y, systems, train, origin):
    recent = train.loc[train.timestamp.ge(pd.Timestamp(origin)-pd.Timedelta(days=90))]
    counts = recent.groupby(['building_id','meter']).size()
    n = counts.reindex(pd.MultiIndex.from_frame(meta[['building_id','meter']])).fillna(0).to_numpy()
    horizon = ((meta.timestamp-pd.Timestamp(origin))/pd.Timedelta(days=1)).to_numpy()
    masks = {'all':np.ones(len(meta),dtype=bool),'zero':raw == 0,'positive':raw > 0,
             'reference_fallback':n == 0,'local_prediction':n > 0,
             'at_most_14_days_of_observations':(n > 0)&(n <= 336),
             'more_than_14_days_of_observations':n > 336,
             'site0_electricity':meta.site_id.eq(0).to_numpy()&meta.meter.eq(0).to_numpy(),
             'horizon_1_7':horizon < 7,'horizon_8_30':(horizon >= 7)&(horizon < 30),'horizon_31_62':horizon >= 30}
    output = []
    for name,p in systems.items():
        e = p-y
        for label,take in masks.items():
            count = int(take.sum()); sse = float(np.sum(e[take]**2,dtype='float64'))
            output.append({'origin':origin,'system':name,'stratum':label,'rows':count,'sse':sse,
                'rmsle':float(np.sqrt(sse/count)) if count else None,
                'mean_signed_log_error':float(e[take].mean()) if count else None})
    return output


def score(completion, digest, output):
    completion = io.checked(completion,digest).resolve(); root = completion.parent
    c = io.read(completion); check_completion(c)
    packet = io.load_release(c['release_path'],c['release_sha256'])
    io.need(packet['source_sha256'].get(str(Path(__file__).resolve())) == io.sha(__file__), 'Scorer not frozen before fitting')
    io.checked(Path(metric.__file__),io.METRIC_SHA)
    inventory = {}
    for item in c['artifacts']:
        p = io.child(root,item['path']); io.need(str(p) not in inventory,'Duplicate artifact')
        io.need(p.stat().st_size == item['bytes'],'Artifact size changed')
        inventory[str(p)] = item['sha256']
    io.verify(inventory)
    for f in c['fits']:
        for key,hashkey in [('model_path','model_sha256'),('receipt_path','receipt_sha256')]:
            io.need(inventory.get(f[key]) == f[hashkey], 'Uninventoried fitted artifact')
        receipt = io.read(f['receipt_path'])
        io.need(all(receipt[k] == f[k] for k in receipt),'Fit receipt differs')
        io.need(f['roundtrip_exact'] and not f['outer_targets_read'] and not f['GPU_used'] and f['cpu_threads'] == 1,'Fit boundary changed')
        with np.load(f['model_path'],allow_pickle=False) as model:
            io.need(len(model['keys']) == f['local_regressions'] and str(model['origin']) == f['origin'] and str(model['arm']) == f['arm'],'Model identity changed')
    for p in c['predictions']:
        io.need(inventory.get(str(io.child(root,p['path']))) == p['sha256'],'Uninventoried prediction')
    # All origins and both arms verified before the first candidate outer score.
    old = io.read(packet['original_scoring_path'])
    results,groups,rows = {},[],[]
    for entry in packet['prepared']:
        origin = entry['origin']; path = Path(entry['path']); m = io.read(path); d = path.parent
        meta = metric.sorted_meta(pd.read_parquet(io.child(d,m['roles']['score_raw']['metadata']['path']),columns=io.META),origin)
        train = pd.read_parquet(io.child(d,m['roles']['full_refit']['metadata']['path']),columns=io.META)
        ref = pd.concat([pd.read_parquet(p['path']) for p in packet['references'] if p['origin'] == origin],ignore_index=True)
        systems = {'reference':metric.align_prediction(meta,ref)}
        for arm in io.ARMS:
            p = next(x for x in c['predictions'] if (x['origin'],x['arm']) == (origin,arm))
            io.need(p['rows'] == len(meta),'Prediction row count differs')
            systems[arm] = metric.align_prediction(meta,pd.read_parquet(io.child(root,p['path'])))
        start,end = pd.Timestamp(origin),pd.Timestamp(origin)+pd.Timedelta(days=62)
        truth = pd.concat([pd.read_parquet(p,columns=metric.TRUTH,filters=[('timestamp','>=',start),('timestamp','<',end)])
            for p in packet['scoring_caches'] if pd.Timestamp(metric.CACHES[Path(p).name][0]) < end and
            pd.Timestamp(metric.CACHES[Path(p).name][1]) > start],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        io.need(truth[io.META].equals(meta),'Truth population differs from frozen full raw population')
        raw = truth.meter_reading.to_numpy(); y,y64 = metric.log_targets(raw)
        results[origin] = {}
        for name,p in systems.items():
            r,g = metric.error_metrics(meta,y,p,y64); results[origin][name] = r
            g['origin'] = origin; g['system'] = name; groups.append(g)
        previous = old['origin_metrics'][origin][io.REFERENCE]
        for field in ('rmsle','macro_building_meter_rmsle','squared_log_error_sum'):
            np.testing.assert_allclose(results[origin]['reference'][field],previous[field],rtol=1e-11,atol=1e-11)
        rows.extend(strata(meta,raw,y,systems,train,origin))
    summary,comparisons = aggregate(results)
    output = Path(output).resolve()
    io.need(output.is_relative_to(io.HERE),'Scoring output outside candidate directory')
    output.mkdir(parents=True,exist_ok=False)
    io.verify(inventory); io.verify(packet['input_sha256']); io.verify(packet['source_sha256'])
    pd.concat(groups,ignore_index=True).to_csv(output/'by_building_meter.csv',index=False)
    pd.DataFrame(rows).to_csv(output/'strata.csv',index=False)
    pd.DataFrame(c['fits']).to_csv(output/'fit_cost.csv',index=False)
    io.dump(output/'summary.json',{'status':'COMPLETE_EXPLORATORY_LOCAL_BASELINE_SCORING',
        'primary':'local_temperature','completion_sha256':digest,'release_sha256':c['release_sha256'],
        'origin_metrics':results,'equal_origin_metrics':summary,'comparisons':comparisons,
        'system_fits':c['system_fits'],'local_regressions':c['local_regressions'],
        'all_origin_predictions_preceded_scoring':True,'reference_metrics_reproduced':True,
        'admitted':False,'final_test_accessed':False,
        'limitations':['Reused development origins; exploratory comparisons, not untouched confirmation.',
        'Conventional log-target ridge baseline, not exact CalTRACK and not a novel algorithm.',
        'Observed weather supplied; no operational future-weather forecast claim.',
        'Model fit costs exclude reused reference models; fallback makes this a hybrid system.',
        'No external dataset replication of this new baseline yet.']})
    print('COMPLETE_EXPLORATORY_LOCAL_BASELINE_SCORING',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--completion',required=True)
    parser.add_argument('--sha256',required=True); parser.add_argument('--output',required=True)
    a = parser.parse_args(); score(a.completion,a.sha256,a.output)
