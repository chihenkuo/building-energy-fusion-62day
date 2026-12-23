import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys, argparse, datetime
from pathlib import Path
DEST=Path(__file__).resolve().parent
sys.path.insert(0,str(DEST.parent))
from panel import *
from fixed_history_blends_v1 import packet, reference
from mechanism import ARMS,reliability,combine,checks
import pyarrow as pa

def panel_root(dataset,origin):
    return HERE/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin

def foundation_paths(dataset,origin,family):
    root=HERE/('runs/run_v2' if dataset=='main' else 'external_v1/runs/run_v1')
    return [root/f'{origin}_{family}_meter{m}' for m in range(4 if dataset=='main' else 3)]

def freeze():
    pins={str(p):sha(p) for p in [DEST/'mechanism.py',DEST/'run.py',DEST/'score.py',HERE/'panel.py',HERE/'fixed_history_blends_v1.py']}
    origins={}
    for dataset in ['main','external']:
        root,r,b,done=packet(dataset);origins[dataset]=r['origins']
        for p in [root/'release_v1.json',root/'prediction_completion.json',Path(r['reference_binding' if dataset=='main' else 'binding'])]:pins[str(p)]=sha(p)
        for origin in r['origins']:
            panel=panel_root(dataset,origin);manifest=read(panel/'manifest.json')
            pins[str(panel/'manifest.json')]=sha(panel/'manifest.json');pins.update(manifest['artifact_pins'])
            for item in b['references']:
                if item['origin']==origin and (dataset=='main' or item['method']=='reference'):pins[item['path']]=item['sha256']
            item=next(i for i in done['predictions'] if i['origin']==origin and i['arm']=='weekly_mean28d')
            pins[item['path']]=done['prediction_pins'][item['path']]
            for family in ['TimesFM3','Chronos2']:
                for path in foundation_paths(dataset,origin,family):
                    receipt=read(path/'result.json');need(not receipt['outer_target_values_read'],'Unsafe foundation boundary')
                    p=path/'predictions_with_fallback_required.parquet'
                    pins[str(p)]=receipt['prediction_sha256'];pins[str(path/'result.json')]=sha(path/'result.json')
    write(DEST/'checks.json',checks());verify(pins)
    write(DEST/'release_v1.json',{'status':'FROZEN_UNFITTED_RELIABILITY_HYBRID_SCREEN','origins':origins,'arms':ARMS,'pins':pins,
      'created_at':datetime.datetime.now().astimezone().isoformat(),'formula':'w_history=0.25+0.5*coverage/(1+phase_variance/scale+adjacent_week_drift/scale*(1+h/672)^2). Nonhistory weight shared equally among included experts.',
      'parameter_choice':'One heuristic rule, no tuning sweep, no fitted gate and no claim of calibrated predictive uncertainty.',
      'ablation_reference':'no_support, no_stability, no_horizon remove factors from reliability4; no_stability also removes the drift term.',
      'eligibility':'Same 168/672 support threshold and existing LGB127 fallback. Every branch equals fallback where history unavailable.',
      'scope':'77 full-origin prediction sets before any new combination scores; retrospective development. Expert parent scores already inspected. Score all arms.',
      'fit_count':0,'final_test_read':False,'novelty_proven':False,'learned_gate':False})
    print('FROZEN',sha(DEST/'release_v1.json'),flush=True)

def predict(digest):
    need(sha(DEST/'release_v1.json')==digest,'Changed release');r=read(DEST/'release_v1.json');verify(r['pins'])
    out=DEST/'predictions';out.mkdir(exist_ok=False);items=[];pins={};diagnostics=[]
    for dataset,origins in r['origins'].items():
        _,_,b,history_done=packet(dataset)
        for origin in origins:
            base=reference(b,origin,dataset);key='original_row_id' if dataset=='main' else 'row_id'
            root=panel_root(dataset,origin);mapping=pd.read_parquet(root/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
            np.testing.assert_array_equal(mapping.original_row_id,base[key]);cat=pd.read_parquet(root/'catalog.parquet')
            selected=cat.loc[cat.sequence_eligible,'series_index'].to_numpy();loc=pd.Index(selected).get_indexer(mapping.series_index);eligible=loc>=0
            h=mapping.horizon_hour.to_numpy();y=np.load(root/'past_log.npy',mmap_mode='r')[selected,-672:];mask=np.load(root/'past_mask.npy',mmap_mode='r')[selected,-672:]
            weights=[]
            for kw in [{},{'support':False},{'stability':False},{'distance':False}]:
                values=reliability(y,mask,**kw);w=np.full(len(base),.5);w[eligible]=values[loc[eligible],h[eligible]];weights.append(w)
            source=next(i for i in history_done['predictions'] if i['origin']==origin and i['arm']=='weekly_mean28d')
            hf=pd.read_parquet(source['path']).sort_values(key).reset_index(drop=True)
            np.testing.assert_array_equal(hf[key],base[key]);np.testing.assert_array_equal(hf.sequence_eligible,eligible)
            lgb=base.prediction_log.to_numpy(dtype='float64');history=np.where(eligible,hf.prediction_log,lgb)
            experts=[]
            for family in ['TimesFM3','Chronos2']:
                frame=pd.concat([pd.read_parquet(p/'predictions_with_fallback_required.parquet') for p in foundation_paths(dataset,origin,family)]).sort_values('original_row_id').reset_index(drop=True)
                np.testing.assert_array_equal(frame.original_row_id,base[key]);np.testing.assert_array_equal(frame.sequence_eligible,eligible)
                experts.append(np.where(eligible,frame.prediction_log,lgb))
            for arm,p in combine(lgb,history,*experts,*weights).items():
                np.testing.assert_allclose(p[~eligible],lgb[~eligible],rtol=1e-14,atol=1e-14)
                target=out/f'{dataset}_{origin}_{arm}.parquet'
                pd.DataFrame({key:base[key],'prediction_log':p}).to_parquet(target,index=False)
                pins[str(target)]=sha(target);items.append({'dataset':dataset,'origin':origin,'arm':arm,'path':str(target),'rows':len(p)})
            diagnostics.append({'dataset':dataset,'origin':origin,'eligible_rows':int(eligible.sum()),'history_weight_mean':float(weights[0][eligible].mean()),'history_weight_quantiles':np.quantile(weights[0][eligible],[0,.1,.5,.9,1]).tolist()})
            print('PREDICTED',dataset,origin,flush=True)
    need(len(items)==77,'Incomplete arms');write(DEST/'prediction_completion.json',{'status':'COMPLETE77HYBRID_PREDICTIONS','release_sha256':digest,'predictions':items,'pins':pins,'weight_diagnostics':diagnostics,'new_outer_targets_read':False,'fitted_gate':False})

if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','predict']);p.add_argument('--sha256');a=p.parse_args()
    if a.action=='freeze':freeze()
    else:predict(a.sha256)
