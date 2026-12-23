"""Run prediction/serialization/scoring end to end on tiny invented data only.

Only Windows lane inspection is replaced. Production fit and score entry points,
source/input authentication, parquet/NPZ writes and all-origin checks are real.
"""
import copy
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import io_contract as io
import run_candidate as runner
import score_candidate as scorer


def main():
    checks = []; real_here = io.HERE
    sources = {str(p.resolve()):io.sha(p) for p in (Path(__file__),Path(io.__file__),Path(runner.__file__),
                Path(scorer.__file__),real_here/'model.py',Path(scorer.metric.__file__))}
    saved = (io.HERE,io.RESEARCH,io.RUN,io.lane_ready)
    try:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); io.HERE = root/'candidate'; io.HERE.mkdir()
            io.RESEARCH = root/'research'; io.RESEARCH.mkdir(); io.RUN = root/'original'; io.RUN.mkdir()
            io.lane_ready = lambda: {'fixture_only_no_process_gate':True}
            pins = {}; prepared = []; references = []; truths = []; expected = {}
            for oi,origin in enumerate(io.ORIGINS):
                ts = pd.date_range(origin,periods=8,freq='h')
                truth = pd.DataFrame({'original_row_id':np.arange(32)+oi*10000+5000,
                    'building_id':np.repeat(np.arange(200,204),8),'meter':np.repeat(np.arange(4),8),
                    'site_id':1,'timestamp':np.tile(ts,4)})
                truth['meter_reading'] = 10.+truth.meter.to_numpy()*2
                truths.append(truth)
            all_truth = pd.concat(truths,ignore_index=True)
            for oi,origin in enumerate(io.ORIGINS):
                d = root/origin; d.mkdir(); roles = {}
                for role,offset,length in [('full_refit',-10,48),('score_raw',0,8)]:
                    ts = pd.date_range(pd.Timestamp(origin)+pd.Timedelta(days=offset),periods=length,freq='h')
                    meta = pd.DataFrame({'original_row_id':np.arange(length*4)+oi*10000+(5000 if role=='score_raw' else 0),
                        'building_id':np.repeat(np.arange(200,204),length),'meter':np.repeat(np.arange(4),length),
                        'site_id':1,'timestamp':np.tile(ts,4)})
                    if role == 'score_raw':
                        keep = all_truth.timestamp.ge(origin)&all_truth.timestamp.lt(pd.Timestamp(origin)+pd.Timedelta(days=62))
                        meta = all_truth.loc[keep,io.META].reset_index(drop=True)
                    x = pd.DataFrame({'hour_of_week':meta.timestamp.dt.dayofweek*24+meta.timestamp.dt.hour,
                                      'air_temperature':np.full(len(meta),23.,dtype='float32')})
                    raw = 10.+meta.meter.to_numpy()*2
                    y = np.log1p(raw.astype('float32'))
                    files = {}
                    for kind,frame in [('metadata',meta),('features',x)]:
                        path = d/(role+'_'+kind+'.parquet'); frame.to_parquet(path,index=False)
                        files[kind] = io.record(path,d); pins[str(path)] = io.sha(path)
                    files['target'] = None
                    if role == 'full_refit':
                        path = d/(role+'_target_log.npy'); np.save(path,y,allow_pickle=False)
                        files['target'] = io.record(path,d); pins[str(path)] = io.sha(path)
                    else:
                        pred = meta.copy(); pred['prediction_log'] = (y+.25).astype('float32')
                        yy,y64 = scorer.metric.log_targets(raw)
                        expected[origin] = {io.REFERENCE:scorer.metric.error_metrics(meta,yy,pred.prediction_log.to_numpy(dtype='float64'),y64)[0]}
                        for meter in range(4):
                            path = d/('reference_'+str(meter)+'.parquet')
                            pred.loc[pred.meter.eq(meter)].to_parquet(path,index=False)
                            references.append({'origin':origin,'meter':meter,'path':str(path),'sha256':io.sha(path)})
                            pins[str(path)] = io.sha(path)
                    files['rows'] = len(meta); roles[role] = files
                path = d/'manifest.json'; io.dump(path,{'roles':roles,'origin':origin})
                pins[str(path)] = io.sha(path); prepared.append({'origin':origin,'path':str(path),'sha256':io.sha(path)})
            caches = []
            for name,(low,high) in scorer.metric.CACHES.items():
                path = root/name; mask = all_truth.timestamp.ge(low)&all_truth.timestamp.lt(high)
                all_truth.loc[mask].to_parquet(path,index=False); caches.append(str(path)); pins[str(path)] = io.sha(path)
            oldpath = root/'old_score.json'; io.dump(oldpath,{'origin_metrics':expected}); pins[str(oldpath)] = io.sha(oldpath)
            release = root/'release.json'; io.dump(release,{'status':'FROZEN_LOCAL_CALENDAR_TEMPERATURE_RELEASE',
                'origins':list(io.ORIGINS),'arms':list(io.ARMS),'primary':'local_temperature','final_test_authorized':False,
                'source_sha256':sources,'input_sha256':pins,'prepared':prepared,'references':references,
                'original_scoring_path':str(oldpath),'scoring_caches':caches})
            out = io.HERE/'runs/synthetic'; runner.run(release,io.sha(release),out)
            completion = out/'completion.json'; c = io.read(completion)
            assert c['system_fits'] == 6 and c['local_regressions'] == 24 and len(c['predictions']) == 6
            checks.append('All three origins and two arms ran through actual predictor and serialization on invented data')
            score = io.HERE/'score'; scorer.score(completion,io.sha(completion),score)
            r = io.read(score/'summary.json')
            assert r['status'] == 'COMPLETE_EXPLORATORY_LOCAL_BASELINE_SCORING' and not r['admitted']
            assert r['equal_origin_metrics']['local_temperature']['equal_origin_rmsle'] < 1e-6
            np.testing.assert_allclose(r['equal_origin_metrics']['reference']['equal_origin_rmsle'],.25,atol=1e-6)
            assert r['comparisons'][2]['equal_origin_rmsle_gain_pct'] is None
            checks.append('Independent scorer replays reference and recovers known constant target for both arms')
            checks.append('Zero-error reference retains undefined relative gain as null rather than divide by zero')
            bad = copy.deepcopy(c); bad['predictions'].pop()
            try: scorer.check_completion(bad)
            except ValueError: pass
            else: raise AssertionError('Missing origin-arm accepted')
            bad = copy.deepcopy(c); bad['fits'][0] = bad['fits'][1]
            try: scorer.check_completion(bad)
            except ValueError: pass
            else: raise AssertionError('Duplicate fit accepted')
            checks.append('Missing prediction and duplicated fit rejected')
            artifact = out/c['predictions'][0]['path']
            with artifact.open('ab') as f: f.write(b'corrupted')
            try: scorer.score(completion,io.sha(completion),io.HERE/'corrupt_score')
            except ValueError as exc: assert 'size changed' in str(exc)
            else: raise AssertionError('Tampered prediction accepted')
            assert not (io.HERE/'corrupt_score').exists()
            checks.append('Corrupted prediction rejected before score output')
            fake = {}
            for i,o in enumerate(io.ORIGINS):
                fake[o] = {}
                for name,value in [('reference',2.),('local_calendar',3.),('local_temperature',float(i+1))]:
                    fake[o][name] = {'rmsle':value,'macro_building_meter_rmsle':value,
                                     'per_meter_rmsle':{str(m):value for m in range(4)}}
            totals,contrasts = scorer.aggregate(fake)
            assert totals['local_temperature']['equal_origin_rmsle'] == 2.
            assert contrasts[0]['equal_origin_rmsle_gain_pct'] == 0. and contrasts[0]['origins_improved'] == 1
            checks.append('Hand-calculated equal-origin aggregation and directional contrast match')
    finally:
        io.HERE,io.RESEARCH,io.RUN,io.lane_ready = saved
    io.dump(real_here/'pipeline_checks_v1.json',{'status':'PASS_SYNTHETIC_COMPLETE_PIPELINE','checks':checks,
        'real_project_model_fits':0,'synthetic_system_fits':6,'synthetic_local_regressions':24,
        'project_data_read':False,'Windows_lane_check_exercised':False,'source_sha256':sources})
    print('PASS_SYNTHETIC_COMPLETE_PIPELINE')


if __name__ == '__main__': main()
