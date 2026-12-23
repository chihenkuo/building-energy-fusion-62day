"""Synthetic API-double integration. No real backend fit or project labels.

All generated model/prediction/completion fixtures live in a temporary directory.
Their completion text is captured, never published as real experiment evidence.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import run_control as runner
import score_control as scorer


def main():
    calls = []

    class Booster:
        def __init__(self, model_str): self.state = json.loads(model_str)
        def num_trees(self): return self.state['rounds']
        def feature_name(self): return self.state['columns']
        def predict(self, x, **kwargs): return np.full(len(x), self.state['value'], dtype='float64')
        def model_to_string(self, num_iteration):
            return json.dumps(dict(self.state, rounds=num_iteration))

    class Model:
        def __init__(self, **parameters): self.params = parameters
        def fit(self, x, y, **kwargs):
            is_selector = 'eval_set' in kwargs
            calls.append({'phase':'selector' if is_selector else 'refit', 'objective':self.params['objective'],
                          'rows':len(x), 'unique_targets':np.unique(y).tolist(),
                          'rounds':self.params['n_estimators']})
            self.booster_ = Booster(json.dumps({'columns':list(x.columns), 'value':float(np.mean(y)),
                'rounds':1 if is_selector else self.params['n_estimators']}))
            if is_selector:
                vx,vy = kwargs['eval_set'][0]
                name,value,_ = kwargs['eval_metric'](vy,self.booster_.predict(vx))
                self.evals_result_ = {'valid_0':{name:[value]}}
                self.best_iteration_ = 1
            else:
                assert 'eval_metric' not in kwargs
            for callback in kwargs.get('callbacks',[]): callback(None)
            return self
        def predict(self, x, **kwargs): return self.booster_.predict(x)
        def predict_proba(self, x, **kwargs):
            p = self.booster_.predict(x); return np.column_stack([1-p,p])

    fake = types.SimpleNamespace(__version__='4.7.0', LGBMClassifier=Model, LGBMRegressor=Model, Booster=Booster,
        early_stopping=lambda *args,**kwargs:lambda env:None)

    def role(start_id, repetitions, timestamp, labels=True):
        meters = np.repeat(np.arange(4,dtype='int64'),repetitions)
        n = len(meters)
        meta = pd.DataFrame({'original_row_id':np.arange(start_id,start_id+n,dtype='int64'),
            'building_id':meters.copy(),'meter':meters,'site_id':np.zeros(n,dtype='int64'),
            'timestamp':pd.date_range(timestamp,periods=n,freq='h')})
        x = pd.DataFrame(np.zeros((n,67),dtype='float32'),columns=[f'x{i}' for i in range(67)])
        y = np.tile(np.array([0.,np.log(4.)],dtype='float32'),n//2) if labels else None
        return types.SimpleNamespace(metadata=meta,features=x,target_log=y)

    prepared = types.SimpleNamespace(roles={'inner_fit':role(0,2,'2016-05-01'),
        'inner_es':role(100,2,'2016-06-01'),'full_refit':role(200,4,'2016-01-01'),
        'score_raw':role(300,2,'2016-07-01',False)})
    # Preload Arrow's process-global pandas extension registration before
    # patch.dict restores sys.modules; otherwise a later re-import duplicates it.
    pd.DataFrame({'fixture':[1]}).to_parquet(io.BytesIO(),index=False)
    original_here = runner.HERE
    with tempfile.TemporaryDirectory(prefix='hurdle_flow_fixture_') as temp:
        root = Path(temp)
        for name in ('estimator.py','score_control.py','protocol_v1.json'):
            shutil.copyfile(original_here/name,root/name)
        prepared_path = root/'prepared/manifest.json'; prepared_path.parent.mkdir()
        metapath = prepared_path.parent/'score_raw_metadata.parquet'
        prepared.roles['score_raw'].metadata.to_parquet(metapath,index=False)
        metaitem = runner.storage.record(metapath,prepared_path.parent)
        manifest = {'origin':'2016-07-01','source_sha256':{},'artifacts':[metaitem],
                    'roles':{'score_raw':{'metadata':metaitem}}}
        prepared_path.write_text(json.dumps(manifest),encoding='utf8')
        output = root/'runs/synthetic_only'
        with patch.object(runner,'HERE',root), patch.object(runner,'PREPARED_SHA',runner.sha(prepared_path)), \
             patch.object(runner,'check_predecessors',return_value={'synthetic_only':True}), \
             patch.object(runner,'check_inputs',return_value=(prepared_path,manifest,None,{'synthetic_only':True})), \
             patch.object(runner.storage,'load_prepared',return_value=prepared), \
             patch.dict(sys.modules,{'lightgbm':fake}), contextlib.redirect_stdout(io.StringIO()):
            runner.run(output,None,None)
        assert len(calls)==16
        assert [x['phase'] for x in calls]==['selector']*8+['refit']*8
        assert [x['objective'] for x in calls]==['binary','regression']*8
        assert all(x['rounds']==9999 for x in calls[:8])
        assert all(x['rounds']==1 for x in calls[8:])
        assert [x['rows'] for x in calls]==[2,1]*4+[4,2]*4
        completion = json.loads((output/'completion.json').read_text(encoding='utf8'))
        assert len(completion['fits'])==16 and len(completion['predictions'])==4
        assert str((root/'score_control.py').resolve()) in completion['source_sha256']
        expected = np.float32(.5*np.float64(np.float32(np.log(4.))))
        for meter in range(4):
            frame = pd.read_parquet(output/f'meter{meter}_predictions.parquet')
            assert list(frame.columns)==runner.META+['prediction_log']
            assert frame.meter.eq(meter).all() and len(frame)==2
            np.testing.assert_array_equal(frame.prediction_log.to_numpy(),np.full(2,expected,dtype='float32'))
            assert 'meter_reading' not in frame and 'target_log' not in frame
        # Exercise the independent reader against miniature raw labels and four
        # fixed comparison systems. None of these files are project data.
        synthetic_research = root/'research'; (synthetic_research/'data_cache').mkdir(parents=True)
        truth = prepared.roles['score_raw'].metadata.copy(); truth['meter_reading'] = np.tile([0.,3.],4)
        rawpath = synthetic_research/'data_cache/dev_month07_08.parquet'
        truth.to_parquet(rawpath,index=False)
        forward = root/'forward/run_v1'; pilotdir = forward/'pilot_july'; pilotdir.mkdir(parents=True)
        reference_levels = {scorer.metric.ANCHOR:.8,'full_clock_lgb255':.9,'full_clock_xgb10':1.0}
        items = []; prior_metrics = {}; y = np.log1p(truth.meter_reading.to_numpy(dtype='float32')).astype('float64')
        for family,level in reference_levels.items():
            full = prepared.roles['score_raw'].metadata.copy(); full['prediction_log'] = np.float32(level)
            for meter in range(4):
                part = full.loc[full.meter.eq(meter)].reset_index(drop=True)
                predpath = pilotdir/f'{family}_meter{meter}.parquet'; part.to_parquet(predpath,index=False)
                items.append({'family':family,'meter':meter,'rows':len(part),
                              **runner.storage.record(predpath,forward)})
            prior_metrics[family] = {'equal_origin_rmsle':float(np.sqrt(np.mean((np.float64(np.float32(level))-y)**2)))}
        blend_level = .5*np.float64(np.float32(.9))+.5*np.float64(np.float32(1.0))
        prior_metrics[scorer.metric.BLEND] = {'equal_origin_rmsle':float(np.sqrt(np.mean((blend_level-y)**2)))}
        pilot = {'predictions':items,'unique_families':list(reference_levels),
                 'source_sha256':{str(rawpath.resolve()):runner.sha(rawpath)}}
        pilotpath = pilotdir/'completion_manifest.json'; pilotpath.write_text(json.dumps(pilot),encoding='utf8')
        previous = forward/'continuation_supervisor_v1/scoring_pilot_july/scoring_receipt.json'
        previous.parent.mkdir(parents=True); previous.write_text(json.dumps({'equal_origin_metrics':prior_metrics}),encoding='utf8')
        with patch.object(scorer,'HERE',root), patch.object(scorer,'RESEARCH',synthetic_research), \
             patch.object(scorer,'FORWARD_RUN',forward), patch.object(scorer,'PILOT_SHA',runner.sha(pilotpath)), \
             patch.object(scorer,'PILOT_SCORE_SHA',runner.sha(previous)), \
             patch.object(scorer,'__file__',str(root/'score_control.py')), contextlib.redirect_stdout(io.StringIO()):
            scorer.score(output/'completion.json',runner.sha(output/'completion.json'),root/'scores')
        scored = json.loads((root/'scores/scoring_receipt.json').read_text(encoding='utf8'))
        assert all(scored['checks'].values()) and len(scored['metrics'])==5
        assert scored['metrics'][scorer.PRIMARY]['rows']==8
        assert abs(scored['metrics'][scorer.PRIMARY]['rmsle']-float(expected)) < 1e-12
        assert scored['occurrence_diagnostics']['brier']==.25
    result = {'status':'PASS_SYNTHETIC_PREDICTION_TO_INDEPENDENT_SCORING_PIPELINE',
        'synthetic_backend_calls':len(calls),'real_model_fits':0,'project_labels_read':False,
        'checks':['all selectors before all refits','same frozen round passed to refit','positive-only conditional head',
                  'restored model predictions','four target-free meter partitions','scorer frozen before fit',
                  'independent raw-label join','all four reference scores reproduced','independent metric oracle'],
        'limitation':'API double only. Real LightGBM behavior and real completed independent scoring remain unverified.',
        'source_sha256':{str((original_here/n).resolve()):runner.sha(original_here/n) for n in
            ('estimator.py','run_control.py','score_control.py','check_pipeline_flow.py')}}
    with (original_here/'pipeline_flow_checks_v2.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__ == '__main__': main()
