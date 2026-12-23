import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,argparse
ROOT=Path(__file__).resolve().parent;NF=ROOT.parent;sys.path.insert(0,str(NF))
from common import *
from sklearn.metrics import roc_auc_score,log_loss

ARMS=['tabm_cpu','tabm_positive_ungated','lgb_positive_ungated','hurdle_tabm','hurdle_lgb','half_lgb_tabm','lgb_all','tabm_gpu_control']
def run(digest):
    need(sha(ROOT/'release.json')==digest,'Changed release');verify(read(ROOT/'release.json')['pins'])
    done=read(ROOT/'prediction_completion.json');need(done['status']=='COMPLETE24_NEW_PREDICTION_SETS' and done['release_sha256']==digest,'Incomplete predictions')
    for item in done['results']:
        p=Path(item['path']);need(sha(p/'result.json')==item['result_sha256'],'Changed worker result');need(sha(p/'predictions.parquet')==read(p/'result.json')['predictions_sha256'],'Changed prediction')
    out=ROOT/'scoring';out.mkdir(exist_ok=False);records=[];classify=[];site=[];receipt=[]
    for meter in range(4):
        base=NF/'scaling_v1/prepared_v1'/f'meter{meter}';meta=pd.read_parquet(base/'eval_metadata.parquet');train=pd.read_parquet(base/'train_metadata.parquet');y=np.load(base/'eval_target.npy').astype('float64')
        f=pd.read_parquet(ROOT/'runs'/f'meter{meter}'/'predictions.parquet');pd.testing.assert_frame_equal(f[meta.columns],meta)
        for arm,path in [('lgb_all',NF/'cpu_recovery_v2/scaling'/f'lightgbm_n65536_meter{meter}'),('tabm_gpu_control',NF/'scaling_v1/runs/run_v1'/f'tabm_n65536_meter{meter}')]:
            old=read(path/'result.json');p=pd.read_parquet(path/'predictions.parquet');pd.testing.assert_frame_equal(p[meta.columns],meta)
            need(sha(path/'predictions.parquet')==old['predictions_sha256'],'Changed old prediction');f[arm]=np.maximum(p.prediction_log.to_numpy(),0)
            np.testing.assert_allclose(metrics(y,f[arm],meta,train)['rmsle'],old['metrics']['rmsle'],rtol=1e-12,atol=1e-12)
        probability=f.probability_positive.to_numpy();truth=(y>0).astype(int)
        classify.append({'meter':meter,'n':len(y),'positive_fraction':float(truth.mean()),'mean_predicted_probability':float(probability.mean()),'brier_score':float(np.mean((probability-truth)**2)),'binary_log_loss':float(log_loss(truth,probability)),'auroc':float(roc_auc_score(truth,probability))})
        for arm in ARMS:
            pred=f[arm].to_numpy();m=metrics(y,pred,meta,train);se=(pred-y)**2
            for stratum,mask in [('all',np.ones(len(y),bool)),('zero',y==0),('positive',y>0)]:
                records.append({'meter':meter,'arm':arm,'stratum':stratum,'n':int(mask.sum()),'sse':float(se[mask].sum()),'rmsle':float(np.sqrt(se[mask].mean())),'macro_stream_rmsle_all':m['macro_stream_rmsle']})
            for s,g in pd.DataFrame({'site':meta.site_id,'se':se}).groupby('site'):site.append({'site':int(s),'meter':meter,'arm':arm,'n':len(g),'sse':float(g.se.sum())})
        receipt.append({'path':str(base/'eval_target.npy'),'sha256':sha(base/'eval_target.npy'),'rows':len(y),'period_start':str(meta.timestamp.min()),'period_end':str(meta.timestamp.max()),'previously_used_development_labels':True})
    frame=pd.DataFrame(records);frame.to_csv(out/'per_meter_strata.csv',index=False);pd.DataFrame(classify).to_csv(out/'classification.csv',index=False);sites=pd.DataFrame(site);sites.to_csv(out/'per_site_meter_sse.csv',index=False)
    comparison=frame.groupby(['arm','stratum'])[['n','sse']].sum().reset_index();comparison['rmsle']=np.sqrt(comparison.sse/comparison.n);comparison.to_csv(out/'comparison.csv',index=False)
    rng=np.random.default_rng(SEED);ids=sorted(sites.site.unique());weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000);boot={}
    for arm,g in sites.groupby('arm'):
        g=g.groupby('site')[['n','sse']].sum().reindex(ids,fill_value=0);boot[arm]=np.sqrt((weights@g.sse.to_numpy())/(weights@g.n.to_numpy()))
    intervals=[]
    for ref in ['tabm_cpu','lgb_all','hurdle_lgb']:
        gain=100*(1-boot['hurdle_tabm']/boot[ref]);intervals.append({'reference':ref,'candidate':'hurdle_tabm','gain_pct_CI95':np.quantile(gain,[.025,.975]).tolist(),'clusters':len(ids),'replicates':2000})
    write(out/'summary.json',{'status':'COMPLETE_NEURAL_HURDLE_SAMPLED_DEVELOPMENT_COMPARISON','release_sha256':digest,'new_fits':16,'new_prediction_sets':24,'old_control_scores_replayed':8,'arms':ARMS,'evaluation_rows':8192,'paired_site_intervals':intervals,'target_access':receipt,'primary_promoted':False,'novelty_claim':False,'limitations':['Single seed and reused pre-July development sample; hypothesis chosen after examining these labels.','Equal evaluation rows per meter, not population prevalence.','Bootstrap conditions on fitted models and sampled evaluation cohort; no training randomness or multiplicity correction.','Positive-only subgroup at evaluation is descriptive and is never used as a deployable gate.','Probability gate is uncalibrated and no threshold is optimized.','CPU TabM control refit separates the hurdle intervention from GPU-versus-CPU numerical differences.']})
    print(comparison.loc[comparison.stratum.eq('all')].sort_values('rmsle').to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sha256',required=True);run(p.parse_args().sha256)
