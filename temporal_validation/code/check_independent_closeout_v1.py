"""Synthetic orchestration-order and byte-identical proof-binding checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,time
import independent_closeout_v1 as runner

H=Path(__file__).resolve().parent
checks=[]
def need(value,label):
    assert value,label
    checks.append(label)

def reject(fn,label):
    try:fn()
    except RuntimeError:checks.append(label)
    else:raise AssertionError('Guard did not reject '+label)

original={k:getattr(runner,k) for k in ['H','RELEASE','INVENTORY','SCORES','ENERGY','JAN_REPLAY','JAN_CODE']}
try:
    with TemporaryDirectory(prefix='synthetic_closeout_',dir=H) as temporary:
        root=Path(temporary);runner.H=root
        runner.INVENTORY=root/'inventory';runner.SCORES=root/'scores';runner.ENERGY=root/'energy'
        calls=[]
        def forbidden(*a,**kw):calls.append('UNAUTHORIZED_TARGET_RUNNER');raise AssertionError('Scoring before global barrier')
        result=runner.advance(collect=lambda *a,**kw:dict(status=runner.WAIT,targets_read=False,output_created=False),score=forbidden,diagnose=forbidden)
        need(result['status']==runner.WAIT and not calls and not runner.INVENTORY.exists(),'Incomplete96 WAIT invokes no target runner and creates no inventory')
        reject(lambda:runner.advance(collect=lambda *a,**kw:dict(status=runner.WAIT,targets_read=True,output_created=False),score=forbidden,diagnose=forbidden),'WAIT with target access rejected')
        base=dict(status=runner.PASS,joint_weather_forecasts=96,primary_forecasts=48,proxy_forecasts=48,source_target_files_opened=False,accuracy_scored=False)
        for field,value in [('joint_weather_forecasts',95),('proxy_forecasts',47),('primary_forecasts',47),('source_target_files_opened',True),('accuracy_scored',True)]:
            bad=dict(base,**{field:value})
            reject(lambda:runner.advance(collect=lambda *a,**kw:bad,score=forbidden,diagnose=forbidden),'Global barrier rejects '+field)
        need(not calls,'All incomplete/invalid global barriers reject before scoring')
        reject(lambda:runner.advance(collect=lambda *a,**kw:base,score=lambda *a,**kw:dict(status='PARTIAL',uncertainty_intervals_computed=False,model_fits=0),diagnose=forbidden),'Incomplete primary score cannot authorize energy diagnostics')
        need(not calls,'No diagnostic call follows partial primary score')
        def collect(*a,**kw):
            calls.append('inventory');runner.INVENTORY.mkdir();(runner.INVENTORY/'completion.json').write_text('{}')
            (runner.INVENTORY/'primary_inventory.json').write_text('{}');return base
        def score(*a,**kw):
            calls.append('scoring');runner.SCORES.mkdir();(runner.SCORES/'summary.json').write_text('{}')
            return dict(status='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION',uncertainty_intervals_computed=True,model_fits=0)
        def diagnose(*a,**kw):
            calls.append('diagnostics');assert kw['summary_sha256']==runner.sha(runner.SCORES/'summary.json')
            runner.ENERGY.mkdir();(runner.ENERGY/'summary.json').write_text('{}')
            return dict(status='COMPLETE_DESCRIPTIVE48CELL_ENERGY_DIAGNOSTICS_AFTER_FROZEN_SCORING',original_primary_scores_replayed=True)
        result=runner.advance(collect=collect,score=score,diagnose=diagnose)
        need(calls==['inventory','scoring','diagnostics'] and result['model_fits']==0,'Full synthetic execution preserves global barrier then score then diagnostics order')
        reject(lambda:runner.advance(collect=collect,score=score,diagnose=diagnose),'Existing or partial closeout output never overwritten or restarted')
        need(calls==['inventory','scoring','diagnostics'],'Restart rejection calls no runner')
    with TemporaryDirectory(prefix='synthetic_jan_proof_',dir=H) as temporary:
        root=Path(temporary);runner.H=root;runner.RELEASE=root/'release.json';runner.JAN_CODE=root/'code.py';runner.JAN_REPLAY=root/'producer_proof.json'
        runner.JAN_CODE.write_text('# synthetic proof implementation')
        models=[dict(name=f'method{i}') for i in range(6)]
        runner.RELEASE.write_text(json.dumps(dict(models=models)))
        forecasts=[dict(scenario=s,model=m['name'],path=str(root/f'{s}_{m["name"]}.parquet'),sha256='synthetic',rows=2,role='control') for s in runner.bridge.SCENARIOS for m in models]
        receipt=root/'completion.json';target=root/'declared_proof.json'
        receipt.write_text(json.dumps(dict(status='SYNTHETIC_COMPLETE',release_sha256=runner.JAN_SHA,accuracy_scored=False,forecasts=forecasts)))
        report=dict(status='PASS12_BDG_FIXED_FORECASTS_ALL_ROWS_RAW_MAPPING_WEEKLY_FALLBACK_AND_WEIGHTS',origin='2017-01-01',recipe_sha256=runner.JAN_SHA,
                    accuracy_scored=False,energy_source_read=False,code_sha256=runner.sha(runner.JAN_CODE),forecast_roster_receipt_sha256=runner.sha(receipt),
                    forecasts=[dict(x,maximum_replay_difference=0) for x in forecasts])
        entry=dict(dataset='bdg2017',origin='2017-01-01',completion_path=str(receipt),verification_path=str(target),completion_status='SYNTHETIC_COMPLETE',
                   receipt_binding_key='release_sha256',receipt_binding_value=runner.JAN_SHA)
        def save(value):
            runner.JAN_REPLAY.write_text(json.dumps(value));os.utime(runner.JAN_REPLAY,(time.time()-5,time.time()-5))
        for field,value in [('recipe_sha256','wrong'),('code_sha256','wrong'),('forecast_roster_receipt_sha256','wrong'),('energy_source_read',True),('accuracy_scored',True)]:
            save(dict(report,**{field:value}));reject(lambda:runner.bind_january_proof([entry]),'Proof copy rejects '+field)
            need(not target.exists(),'Invalid '+field+' creates no declared proof')
        bad=json.loads(json.dumps(report));bad['forecasts'][0]['maximum_replay_difference']=1
        save(bad);reject(lambda:runner.bind_january_proof([entry]),'Proof copy rejects nonzero composition difference')
        bad=json.loads(json.dumps(report));bad['forecasts'][0]=bad['forecasts'][1]
        save(bad);reject(lambda:runner.bind_january_proof([entry]),'Proof copy rejects duplicate/missing weather-model cell')
        save(report);result=runner.bind_january_proof([entry])
        need(result=='BOUND_BYTE_IDENTICAL_JANUARY_PROOF' and target.read_bytes()==runner.JAN_REPLAY.read_bytes(),'Valid proof copied byte for byte without changing producer report')
        original_bytes=target.read_bytes();save(dict(report,accuracy_scored=True));runner.bind_january_proof([entry])
        need(target.read_bytes()==original_bytes,'Existing declared proof never overwritten')
finally:
    for k,value in original.items():setattr(runner,k,value)
report=dict(status='PASS_SYNTHETIC_ORCHESTRATION_ORDER_AND_JANUARY_PROOF_BINDING_GUARDS',checks=checks,check_count=len(checks),
            targets_read=False,real_predictions_created=False,real_scoring_executed=False,scope='Synthetic runner order and proof adapter guards only; not real independent accuracy.')
runner.write(H/'independent_closeout_checks_v1.json',report)
print(json.dumps({k:report[k] for k in ['status','check_count','targets_read']},ensure_ascii=False))
