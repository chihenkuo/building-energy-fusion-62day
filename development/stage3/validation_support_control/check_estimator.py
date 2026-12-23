"""Behavioral API-double checks; no backend imports, real fits, or project labels."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import estimator as est
from eligibility import META
import adapter_mock_checks as doubles
import preparation_adapter as prep


def fixture():
    def meta(rows):
        f = pd.DataFrame(rows, columns=META)
        f['timestamp'] = pd.to_datetime(f.timestamp)
        return f
    train = meta([(1,105,0,1,'2016-04-01'),(2,106,0,1,'2016-04-01')])
    es = meta([(3,105,0,1,'2016-05-10'),(4,0,0,0,'2016-05-10'),
               (5,0,0,0,'2016-05-25'),(6,1099,0,13,'2016-05-25'),
               (7,107,0,1,'2016-05-25'),(8,106,0,1,'2016-05-25')])
    full = pd.concat([train,es.iloc[[0,2,4,5]]],ignore_index=True)
    outer = meta([(20,0,0,0,'2016-06-01'),(21,105,0,1,'2016-06-01'),(22,1099,0,13,'2016-06-01')])
    roles, splits = {}, {}
    for name, frame in [('inner_fit',train),('inner_es',es),('full_refit',full),('score_raw',outer)]:
        x = pd.DataFrame({'id_feature':frame.original_row_id.to_numpy(dtype='float32'),
                          'category':pd.Categorical(frame.building_id, categories=[0,105,106,107,1099])})
        for i in range(65): x[f'number_{i}'] = np.float32(i)
        y = None if name == 'score_raw' else np.full(len(frame),2,dtype='float32')
        roles[name] = prep.RoleData(frame.copy(),x,y)
        splits[name] = frame.copy()
    return SimpleNamespace(origin='2016-06-01',roles=roles,splits=splits,contract=prep.feature_contract(roles['inner_fit'].features))


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    prepared = fixture()
    original = copy.deepcopy(prepared)
    observed = []
    class CaptureRegressor(doubles.MockRegressor):
        def fit(self,x,y,**kwargs):
            observed.append({'backend':'lgb','train_ids':x.id_feature.tolist(),
                'es_ids':kwargs['eval_set'][0][0].id_feature.tolist() if 'eval_set' in kwargs else None,
                'parameters':copy.deepcopy(self.params),'keys':sorted(kwargs)})
            return super().fit(x,y,**kwargs)
    def capture_xgb(params,matrix,**kwargs):
        observed.append({'backend':'xgb','train_ids':matrix.data[:,0].tolist(),
            'es_ids':kwargs['evals'][0][0].data[:,0].tolist() if 'evals' in kwargs else None,
            'parameters':copy.deepcopy(params),'keys':sorted(kwargs)})
        return doubles.mock_xgb_train(params,matrix,**kwargs)
    lgb = copy.copy(doubles.LGB); lgb.LGBMRegressor = CaptureRegressor
    xgb = copy.copy(doubles.XGB); xgb.train = capture_xgb
    pins = {str(p.resolve()):prep.file_sha(p) for p in (Path(__file__),Path(est.__file__),est.HERE/'eligibility.py',Path(doubles.__file__))}
    checks = {}
    rosters = {}
    for arm, ids in [('clean_validation',[3,5,7,8]),('clean_seen_validation',[3,8])]:
        rosters[arm] = {'origin':prepared.origin,'arm':arm,'original_rows':6,'selected_rows':len(ids),
                        'selected_ids_sha256':est.row_hash(ids)}
        for family, api in zip(est.FAMILIES,(lgb,xgb)):
            specpath = est.FORWARD/'runs/run_v1/first_seed/2016-06-01/fits'/family/'meter0/round_selector_20261009/fit_spec.json'
            spec = json.loads(specpath.read_text(encoding='utf-8-sig'))
            spec['train_rows'],spec['inner_es_rows'] = 2,6
            args = dict(prepared=prepared,family=family,arm=arm,original_spec=spec,
                        expected_roster=rosters[arm],source_pins=pins,backend_api=api)
            selected = est.fit_control(**args,phase='round_selector',destination=output/arm/family/'selector')
            assert selected['selection']['rounds'] == 3
            assert selected['predictions_without_targets'].original_row_id.tolist() == ids
            assert observed[-1]['train_ids'] == [1,2] and observed[-1]['es_ids'] == ids
            assert observed[-1]['parameters'] == spec['parameters']
            refspec = copy.deepcopy(spec)
            refspec.update(phase='full_refit',train_rows=6,inner_es_rows=0,num_boost_round=3,
                           early_stopping_rounds=None,eval_set_role=None)
            if api is lgb: refspec['parameters']['n_estimators'] = 3
            args['original_spec'] = refspec
            refit = est.fit_control(**args,phase='full_refit',selection=selected['selection'],destination=output/arm/family/'refit')
            assert observed[-1]['train_ids'] == [1,2,3,5,7,8] and observed[-1]['es_ids'] is None
            assert refit['predictions_without_targets'].original_row_id.tolist() == [20,21,22]
            assert list(refit['predictions_without_targets']) == META+['prediction_log']
            assert refit['receipt']['real_model_fit_executed'] is False
            checks[arm+'_'+family+'_exact_ES_unchanged_train_and_all_outer_rows'] = True
    for name,role in prepared.roles.items():
        pd.testing.assert_frame_equal(role.features,original.roles[name].features)
        pd.testing.assert_frame_equal(role.metadata,original.roles[name].metadata)
        if role.target_log is not None: np.testing.assert_array_equal(role.target_log,original.roles[name].target_log)
    checks['input_objects_unchanged'] = True
    def reject(name, fn):
        before = len(observed)
        try: fn()
        except (ValueError, RuntimeError, KeyError): pass
        else: raise AssertionError('Expected rejection: '+name)
        assert len(observed) == before
        checks[name] = True
    # args currently holds the last valid XGB refit; tamper one invariant at a time.
    badsel = {**selected['selection'],'arm':'clean_validation'}
    reject('wrong_arm_selection_refused_before_backend',lambda:est.fit_control(**args,phase='full_refit',selection=badsel,destination=output/'bad_arm'))
    old = prepared.roles['score_raw'].target_log
    prepared.roles['score_raw'].target_log = np.ones(3,dtype='float32')
    reject('outer_labels_refused_before_backend',lambda:est.fit_control(**args,phase='full_refit',selection=selected['selection'],destination=output/'bad_labels'))
    prepared.roles['score_raw'].target_log = old
    selector_args = {**args,'original_spec':spec}
    badroster = {**rosters['clean_seen_validation'],'selected_ids_sha256':'0'*64}
    selector_args['expected_roster'] = badroster
    reject('roster_mutation_refused_before_backend',lambda:est.fit_control(**selector_args,phase='round_selector',destination=output/'bad_roster'))
    reject('unbound_source_refused_before_backend',lambda:est.fit_control(**{**args,'source_pins':{}},phase='full_refit',selection=selected['selection'],destination=output/'bad_source'))
    checks['eight_mock_calls_zero_real_backend_imports'] = len(observed) == 8 and 'lightgbm' not in est.sys.modules and 'xgboost' not in est.sys.modules
    assert all(checks.values())
    report = {'status':'PASS_VALIDATION_SUPPORT_ESTIMATOR_API_DOUBLE_CHECKS','checks':checks,
              'mock_fit_calls':len(observed),'real_model_fits':0,'project_target_values_read':0,
              'observed_calls':observed,'source_sha256':pins,
              'limits':['API-double control-flow validation only; real backend integration is not tested by this check.']}
    est.dump(output/'checks.json',report)
    return {k:report[k] for k in ('status','checks','mock_fit_calls','real_model_fits')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--output',required=True)
    print(json.dumps(run(Path(parser.parse_args().output).resolve())))
