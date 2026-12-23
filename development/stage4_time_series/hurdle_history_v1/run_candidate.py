"""Prediction-only six-arm runner, reusing authenticated existing global heads."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,argparse,gc
from pathlib import Path
import pyarrow as pa
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from components import combine,ARMS
ROOT=Path(__file__).resolve().parent
MAIN=RESEARCH/'stage3/hurdle_replication_v1'
OLD=RESEARCH/'stage3/matched_hurdle'
EXT=RESEARCH/'external_candidates/cu_bems/hurdle_replication_v1'
METHODS=['global_hurdle']+list(ARMS)


def apply_heads(mapping,local,heads,original_prediction,chunk_size=262144):
    n=len(mapping);ns=len(heads);need(ns in [1,3],'Unexpectedseedcount')
    index=pd.Index(local['series_index']).get_indexer(mapping.series_index);eligible=index>=0
    result=mapping[META].copy();result['sequence_eligible']=eligible
    pred={m:np.zeros(n,dtype='float64') for m in METHODS};prob={m:np.zeros(n,dtype='float64') for m in METHODS}
    for gp,gm in heads:
        need(gp.shape==gm.shape==(n,),'Badglobalheadshape')
        need(np.isfinite(gp).all() and np.isfinite(gm).all() and ((gp>=0)&(gp<=1)).all(),'Invalidglobalheads')
        for start in range(0,n,chunk_size):
            stop=min(n,start+chunk_size);sl=slice(start,stop);keep=eligible[sl]
            pg=gp[sl];mu=gm[sl];base=np.maximum(pg*mu,0).astype('float32')
            pred['global_hurdle'][sl]+=base.astype('float64');prob['global_hurdle'][sl]+=pg
            ix=index[sl][keep];h=mapping.horizon_hour.to_numpy()[sl][keep];phase=h%168
            for arm in ARMS:
                output=combine(pg[keep],mu[keep],local['probability'][ix,phase],local['positive_log'][ix,phase],
                    local['observed_count'][ix,phase],local['positive_count'][ix,phase],h,arm)
                values=base.copy();probability=pg.copy()
                values[keep]=output['prediction_log'].astype('float32');probability[keep]=output['probability_positive']
                pred[arm][sl]+=values.astype('float64');prob[arm][sl]+=probability
    for method in METHODS:
        pred[method]/=ns;prob[method]/=ns
        need(np.isfinite(pred[method]).all() and (pred[method]>=0).all(),'Invalidaveragedprediction')
        need(np.isfinite(prob[method]).all() and ((prob[method]>=0)&(prob[method]<=1)).all(),'Invalidaveragedprobability')
        np.testing.assert_array_equal(pred[method][~eligible],original_prediction[~eligible])
        result['prediction_'+method]=pred[method];result['probability_'+method]=prob[method]
    np.testing.assert_array_equal(pred['global_hurdle'],original_prediction)
    return result


def main_heads(origin,mapping):
    folder=OLD/'runs/run_v1' if origin=='2016-07-01' else MAIN/'runs/run_v1'/origin
    completion=folder/'completion.json';c=read(completion)
    need(c['real_model_fits']==16 and not c['outer_targets_read'] and c['origin']==origin,'Incompleteglobalmainheads')
    if origin=='2016-07-01':
        need(sha(completion)=='28d8bf0b7d20e781626b68c748aa79f5a8b1e182343e287efcbfa2828113fba6','ChangedJulycompletion')
        pins={str(folder/item['path']):item['sha256'] for item in c['artifacts']}
    else:
        need(c['status']=='COMPLETE_UNCHANGED_HURDLE_ORIGIN' and c['release_sha256']=='8f23833fae5fa9ef235bdccc3a78c5d23c50e86d9515d7b686801ee8fad3a4e6','Wrongmainrelease')
        pins=c['artifact_pins']
    verify(pins);pins[str(completion)]=sha(completion)
    components=pd.concat([pd.read_parquet(folder/f'meter{m}_components.parquet') for m in range(4)],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    prediction=pd.concat([pd.read_parquet(folder/f'meter{m}_predictions.parquet') for m in range(4)],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    pd.testing.assert_frame_equal(components[META],mapping[META]);pd.testing.assert_frame_equal(prediction[META],mapping[META])
    return [(components.probability_positive.to_numpy(dtype='float64'),components.conditional_positive_log.to_numpy(dtype='float64'))],prediction.prediction_log.to_numpy(dtype='float64'),pins


def external_heads(origin,mapping,completion):
    item=next(x for x in completion['predictions'] if x['origin']==origin)
    for path,key in [(item['path'],'sha256'),(item['component_path'],'component_sha256')]:need(sha(path)==item[key],'Changedexternalheadoutput')
    c=pd.read_parquet(item['component_path']);p=pd.read_parquet(item['path'])
    np.testing.assert_array_equal(c.row_id,mapping.original_row_id);np.testing.assert_array_equal(p.row_id,mapping.original_row_id)
    heads=[(c[f'occurrence_{seed}'].to_numpy(dtype='float64'),c[f'positive_log_{seed}'].to_numpy(dtype='float64')) for seed in [20261009,20261010,20261011]]
    return heads,p.prediction_log.to_numpy(dtype='float64'),{item['path']:item['sha256'],item['component_path']:item['component_sha256']}


def run(digest):
    release=ROOT/'release_v1.json';need(sha(release)==digest,'Changednewrelease');r=read(release);verify(r['pins'])
    need(read(MAIN/'scoring_v1/summary.json')['status']=='COMPLETE_THREE_ORIGIN_HURDLE_DEVELOPMENT_COMPARISON','Mainhurdleparentnotcomplete')
    need(read(EXT/'scoring_v1/summary.json')['status']=='COMPLETE_EXTERNAL_HURDLE_REPLICATION','Externalhurdleparentnotcomplete')
    external_completion=EXT/'runs/run_v1/completion.json';ec=read(external_completion)
    need(ec['status']=='COMPLETE96EXTERNAL_HURDLE_FITS' and ec['real_model_fits']==96 and ec['release_sha256']=='b235129664de07b2cf24bdeab444731a941c58f17f0a2e4544b9dbd6fe610284','Wrongexternalparent')
    verify(ec['artifact_pins'])
    input_pins={str(external_completion):sha(external_completion)};out=ROOT/'runs/run_v1';out.mkdir(parents=True,exist_ok=False)
    records=[];output_pins={}
    prep=read(ROOT/'protocol_and_local_preparation_v1.json')
    for item in prep['prepared_local_components']:
        dataset,origin=item['dataset'],item['origin']
        panel=HERE/('prepared_main' if dataset=='main' else 'external_v1/prepared')/origin
        mapping=pd.read_parquet(panel/'future_mapping.parquet').sort_values('original_row_id').reset_index(drop=True)
        need(sha(item['path'])==item['sha256'],'Changedlocalheadartifact')
        with np.load(item['path'],allow_pickle=False) as f:local={k:f[k] for k in f.files}
        heads,prediction,pins=main_heads(origin,mapping) if dataset=='main' else external_heads(origin,mapping,ec)
        input_pins.update(pins)
        frame=apply_heads(mapping,local,heads,prediction)
        path=out/f'{dataset}_{origin}.parquet';frame.to_parquet(path,index=False);output_pins[str(path)]=sha(path)
        records.append({'dataset':dataset,'origin':origin,'path':str(path),'rows':len(frame),'seeds':len(heads),
            'eligible_rows':int(frame.sequence_eligible.sum()),'fallback_rows':int((~frame.sequence_eligible).sum()),'arms':list(ARMS)})
        print('PREDICTED_SIX_ARMS',dataset,origin,len(frame),flush=True)
        del heads,frame,mapping,local,prediction;gc.collect()
    need(len(records)==7,'Incompleteoriginroster');verify(r['pins'])
    write(out/'completion.json',{'status':'COMPLETE42HURDLE_HISTORY_FORECASTS','release_sha256':digest,'predictions':records,
        'artifact_pins':output_pins,'input_pins':input_pins,'outer_targets_read':False,'model_fits':0,'final_test_read':False,
        'global_parent_replay_exact':True,'seed_combination':'Eachseedlogpredictioncastfloat32 thenaveragedfloat64,matchingparent;probabilitiesaveragedfloat64.'})


if __name__=='__main__':
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    a=argparse.ArgumentParser();a.add_argument('--sha256',required=True);x=a.parse_args();run(x.sha256)
