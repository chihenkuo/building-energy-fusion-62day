"""Require completed frozen scoring and revalidate all forecasts before targets.

This is a separate descriptive runner. It changes no frozen scoring module,
model, hypothesis family or forecast. Only invoke after final_score_runner_v2.
"""
from pathlib import Path
from datetime import datetime
import argparse,hashlib,io,json
import numpy as np
import pandas as pd
import final_score_runner_v2 as scorer
import postscore_energy_diagnostics_v1 as diagnostics

H=Path(__file__).resolve().parent
STATUS='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def authorization(summary,release,*,release_sha256,inventory_sha256,commitment):
    need=scorer.kernel.need
    need(summary.get('status')==STATUS and summary.get('uncertainty_intervals_computed') is True,
         'Complete frozen independent scoring required before descriptive diagnostics')
    need(summary.get('release_sha256')==release_sha256, 'Score report belongs to another release')
    barrier=summary.get('barrier',{})
    need(barrier.get('status')=='PASS_COMPLETE_FORECAST_ARTIFACT_BARRIER' and barrier.get('windows')==8,
         'Complete eight-window barrier required')
    need(barrier.get('release_sha256')==release_sha256 and barrier.get('inventory_sha256')==inventory_sha256,
         'Score report inventory binding differs')
    names=[m['name'] for m in commitment['models']]
    need(release['models'] and [(m['name'],m['role']) for m in release['models']]==
         [(m['name'],m['role']) for m in commitment['models']], 'Frozen primary method roster changed')
    need(len(names)==6 and barrier.get('models')==6, 'All six fixed methods required')
    expected={(w['dataset'],w['origin'],n) for w in release['windows'] for n in names}
    need(len(expected)==48, 'Full48cell primary forecast grid required')
    def cells(records):return [(x['dataset'],x['origin'],x.get('model')) for x in records]
    for key,records in [('barrier',barrier.get('forecasts',[])),('scores',summary.get('per_origin_metrics',[]))]:
        keys=cells(records)
        need(len(keys)==48 and set(keys)==expected,'Incomplete or duplicate '+key+' cells')
    statistical=summary.get('statistical_analysis',{})
    contrasts=statistical.get('contrasts',[])
    frozen=scorer.analysis.validate(release)
    expected_contrasts={(f['name'],c['dataset'],c['candidate'],c['control'])
                       for f in frozen['families'] for c in f['contrasts']}
    actual=[(c.get('family_name'),c.get('dataset'),c.get('candidate'),c.get('control')) for c in contrasts]
    need(statistical.get('status')=='COMPLETE_ALL_FROZEN_CLUSTER_CONTRASTS' and
         statistical.get('count')==len(expected_contrasts) and len(actual)==len(expected_contrasts) and
         set(actual)==expected_contrasts, 'Complete frozen contrast output required')


def run(policy_path,*,policy_sha256,release_path,release_sha256,inventory_path,
        summary_path,summary_sha256,output_dir):
    need=scorer.kernel.need
    output=Path(output_dir).resolve();need(not output.exists(),'Never overwrite energy diagnostic outputs')
    need(sha(policy_path)==policy_sha256, 'Descriptive policy changed')
    policy=read(policy_path)
    need(policy['status']=='FROZEN_DESCRIPTIVE_DIAGNOSTICS_BEFORE_INDEPENDENT_SCORING', 'Unbound descriptive policy')
    for path,digest in policy['pins'].items():need(sha(path)==digest,'Pinned analysis artifact changed '+path)
    need(sha(summary_path)==summary_sha256 and sha(release_path)==release_sha256, 'Score report or release changed')
    summary=read(summary_path);release=read(release_path);commitment=read(policy['primary_method_commitment'])
    inventory_sha256=sha(inventory_path)
    authorization(summary,release,release_sha256=release_sha256,inventory_sha256=inventory_sha256,commitment=commitment)
    specs=scorer.bound_sources(release)
    need(set(release['scoring_implementation'])==set(scorer.MODULES), 'Complete scorer binding required')
    for name in scorer.MODULES:
        need(scorer.barrier.digest(scorer.barrier.blob(release['scoring_implementation'][name],Path(release_path).parent))==
             sha(H/name),'Scoring implementation changed '+name)
    verified=scorer.barrier.verify(release_path,expected_release_sha256=release_sha256,inventory_path=inventory_path)
    need(verified['inventory_sha256']==inventory_sha256,'Inventory changed during authorization')
    inventory=read(inventory_path)
    predmap={(x['dataset'],x['origin'],x['model']):x for x in inventory['forecasts']}
    original_metrics={(x['dataset'],x['origin'],x['model']):x for x in summary['per_origin_metrics']}
    audit=[dict(event='COMPLETE_SCORING_AND_ALL48_FORECASTS_REVERIFIED',
                release_sha256=release_sha256,summary_sha256=summary_sha256)]
    reports=[];streams=[];days=[];root=Path(release_path).resolve().parent
    # All authorization and global forecast checks precede the first target read.
    for window in release['windows']:
        ds,origin=window['dataset'],window['origin']
        ledger=pd.read_parquet(io.BytesIO(scorer.barrier.blob(window['ledger'],root)))
        truth,_=scorer.load_truth(specs[ds],ledger,dataset=ds,origin=origin,audit=audit)
        for model in release['models']:
            name=model['name'];key=(ds,origin,name)
            prediction=pd.read_parquet(io.BytesIO(scorer.barrier.blob(predmap[key]['prediction'],root)))
            check,_=scorer.kernel.score(ledger,prediction,truth,dataset=ds,origin=origin,target_unit=specs[ds]['target_unit'])
            original=original_metrics[key]
            need(check['observed_rows']==original['observed_rows'], 'Original score coverage differs')
            np.testing.assert_allclose(check['rmsle'],original['rmsle'],rtol=1e-12,atol=1e-12)
            report,stream,day=diagnostics.analyze(ledger,prediction,truth,dataset=ds,origin=origin,target_unit=specs[ds]['target_unit'])
            report['model']=name;reports.append(report)
            stream=stream.assign(dataset=ds,origin=origin,model=name)
            # Flatten nested stream metrics for inspectable data and later plots.
            for field in diagnostics.FIELDS:
                for metric in ['n','mae','rmse','mean_signed_error','aggregate_bias_pct','true_sum','predicted_sum']:
                    stream[field+'_'+metric]=stream[field].map(lambda x:x[metric])
                stream=stream.drop(columns=field)
            streams.append(stream);days.append(day.assign(dataset=ds,origin=origin,model=name))
        print('DESCRIPTIVE_ENERGY_WINDOW_COMPLETE',ds,origin,flush=True)
    need(sha(summary_path)==summary_sha256 and sha(inventory_path)==inventory_sha256,'Evaluation inputs changed')
    result=dict(status='COMPLETE_DESCRIPTIVE48CELL_ENERGY_DIAGNOSTICS_AFTER_FROZEN_SCORING',
        checked_at=datetime.now().astimezone().isoformat(),policy_sha256=policy_sha256,
        release_sha256=release_sha256,summary_sha256=summary_sha256,inventory_sha256=inventory_sha256,
        per_origin_model=reports,event_order=audit,model_fits=0,predictions_changed=False,
        original_primary_scores_replayed=True,confirmatory_hypothesis_families_changed=False,
        interpretation='Descriptive application error metrics; not evidence of actual energy or cost savings.')
    output.mkdir(parents=True,exist_ok=False)
    pd.concat(streams,ignore_index=True).to_csv(output/'stream_diagnostics.csv',index=False)
    pd.concat(days,ignore_index=True).to_csv(output/'daily_diagnostics.csv',index=False)
    (output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['policy_path','policy_sha256','release_path','release_sha256','inventory_path',
                 'summary_path','summary_sha256','output_dir']:
        p.add_argument('--'+name.replace('_','-'),required=True)
    a=p.parse_args();run(**vars(a))
