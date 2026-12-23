from worker import *

def main():
    out=ROOT/'checks';out.mkdir(exist_ok=False)
    rng=np.random.default_rng(SEED);arrays={role:(rng.normal(size=(n,3)).astype('float32'),rng.integers(0,4,size=(n,1),dtype='int64')) for role,n in [('train',96),('early',32),('eval',16)]}
    y=np.maximum(arrays['train'][0][:,0]+.2,0);early=np.maximum(arrays['early'][0][:,0]+.2,0)
    positive=conditional_arrays(arrays,y,early)
    need(len(positive['train'][0])==int((y>0).sum()) and len(positive['eval'][0])==16,'Incorrect conditional slicing')
    for name in ['neural','tree','probability']:(out/name).mkdir()
    a,nd=neural_fit('tabm',positive,y[y>0],early[early>0],[4],out/'neural',max_epochs=2,patience=1)
    b,td=tree_fit('lightgbm',positive,y[y>0],early[early>0],out/'tree')
    p,pd_=probability_fit(arrays,y,early,out/'probability',cap=5)
    mix=combine(a,a,b,p,b);np.testing.assert_allclose(mix['hurdle_tabm'],p*a)
    full=np.array([2.,4.]);mu=np.array([8.,10.]);prob=np.array([0.,1.]);z=combine(full,mu,mu,prob,full)
    np.testing.assert_array_equal(z['hurdle_tabm'],[0.,10.]);np.testing.assert_array_equal(z['half_lgb_tabm'],full)
    periods=[]
    for meter in range(4):
        base=NF/'scaling_v1/prepared_v1'/f'meter{meter}'
        meta={r:pd.read_parquet(base/(r+'_metadata.parquet')) for r in ['train','early','eval']};roles_disjoint(meta)
        periods.append({'meter':meter,'train_end':str(meta['train'].timestamp.max()),'early_end':str(meta['early'].timestamp.max()),'evaluation_start':str(meta['eval'].timestamp.min()),'evaluation_end':str(meta['eval'].timestamp.max())})
    write(ROOT/'checks.json',{'status':'PASS_SYNTHETIC_THREE_FITS_CONDITIONAL_SPLIT_PROBABILITY_COMPOSITION_AND_REAL_TIME_BOUNDARIES','synthetic_fits':3,'synthetic_neural_reload':nd['checkpoint_roundtrip_exact'],'synthetic_classifier_reload':pd_['reloaded_prediction_parity'],'real_project_fits':0,'real_evaluation_targets_read':False,'periods':periods})
    print('PASS synthetic backend and actual time boundaries',flush=True)
if __name__=='__main__':main()
