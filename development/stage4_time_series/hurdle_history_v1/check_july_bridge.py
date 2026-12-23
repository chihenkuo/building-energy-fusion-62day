"""Use real completed July head outputs, without decoding outcome labels."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from components import combine,ARMS
ROOT=Path(__file__).resolve().parent


def main():
    old=RESEARCH/'stage3/matched_hurdle/runs/run_v1';completion=old/'completion.json'
    need(sha(completion)=='28d8bf0b7d20e781626b68c748aa79f5a8b1e182343e287efcbfa2828113fba6','ChangedJulycompletion')
    preparation=read(ROOT/'protocol_and_local_preparation_v1.json');verify(preparation['source_pins'])
    item=next(x for x in preparation['prepared_local_components'] if x['dataset']=='main' and x['origin']=='2016-07-01')
    need(sha(item['path'])==item['sha256'],'Changedlocalcomponents')
    with np.load(item['path'],allow_pickle=False) as f:local={k:f[k] for k in f.files}
    panel=HERE/'prepared_main/2016-07-01';mapping=pd.read_parquet(panel/'future_mapping.parquet')
    prior=read(RESEARCH/'stage3/matched_hurdle/scoring_v1/scoring_receipt.json')['source_sha256']
    records=[];points=0;eligible_points=0
    for meter in range(4):
        cp=old/f'meter{meter}_components.parquet';pp=old/f'meter{meter}_predictions.parquet'
        for f in [cp,pp]:need(sha(f)==prior[str(f.resolve())],'Changedcompletedheadoutput')
        c=pd.read_parquet(cp).sort_values('original_row_id').reset_index(drop=True)
        p=pd.read_parquet(pp).sort_values('original_row_id').reset_index(drop=True)
        m=mapping.loc[mapping.meter==meter].sort_values('original_row_id').reset_index(drop=True)
        pd.testing.assert_frame_equal(c[META],m[META]);pd.testing.assert_frame_equal(p[META],m[META])
        gp=c.probability_positive.to_numpy(dtype='float64');gm=c.conditional_positive_log.to_numpy(dtype='float64')
        np.testing.assert_array_equal(np.maximum(gp*gm,0).astype('float32'),p.prediction_log)
        index=pd.Index(local['series_index']).get_indexer(m.series_index);eligible=index>=0
        ix=index[eligible];h=m.horizon_hour.to_numpy()[eligible];phase=h%168
        args=[gp[eligible],gm[eligible],local['probability'][ix,phase],local['positive_log'][ix,phase],
              local['observed_count'][ix,phase],local['positive_count'][ix,phase],h]
        for arm in ARMS:
            result=combine(*args,arm);pred=np.maximum(gp*gm,0).astype('float32')
            pred[eligible]=result['prediction_log'].astype('float32')
            np.testing.assert_array_equal(pred[~eligible],p.loc[~eligible,'prediction_log'])
            if arm=='point_half':np.testing.assert_allclose(result['prediction_log'],
                (np.maximum(gp[eligible]*gm[eligible],0)+local['mean_log'][ix,phase])/2,rtol=1e-12,atol=1e-12)
            need(np.isfinite(pred).all() and (pred>=0).all(),'Invalidrealcandidateoutput')
            records.append({'meter':meter,'arm':arm,'rows':len(pred),'eligible_rows':int(eligible.sum()),
                'fallback_rows':int((~eligible).sum()),'mean_local_occurrence_weight':float(result['occurrence_local_weight'].mean()),
                'mean_local_positive_weight':float(result['positive_local_weight'].mean()) if result['positive_local_weight'] is not None else None})
        points+=len(m);eligible_points+=int(eligible.sum())
    write(ROOT/'july_bridge_checks_v1.json',{'status':'PASS_REAL_JULY_HEAD_BRIDGE_ALL_SIX_ARMS','all_rows':points,
        'eligible_rows':eligible_points,'candidate_row_calculations':points*6,'checks':records,
        'original_global_prediction_replay':True,'point_half_identity_verified':True,'fallback_unchanged':True,
        'scope':'Inputandpredictionalgebra validationonly;newcandidateforecastsnotpersisted;noaccuracycalculated.',
        'outer_target_values_read':False,'new_model_fits':0,'final_test_read':False,
        'source_pins':{str(Path(__file__).resolve()):sha(__file__),str(ROOT/'components.py'):sha(ROOT/'components.py'),str(completion):sha(completion)}})
    print('PASS_REAL_JULY_HEAD_BRIDGE_ALL_SIX_ARMS',points,points*6,flush=True)


if __name__=='__main__':main()
