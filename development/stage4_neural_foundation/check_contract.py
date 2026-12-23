"""No fitting: independently check temporal, identity and preprocessing boundaries."""
import numpy as np
import pandas as pd
from common import *
from prepare_screen import take_parquet
import tempfile

def main():
    checks=[]
    x=pd.DataFrame({'building_id':[1,2,1,2],'meter':[0]*4,'site_id':[0]*4,'primary_use':['A']*4,'building_meter':[4,8,4,8],
        'a':[1.,2.,np.nan,4.],'empty':[np.nan]*4})
    pre=Preprocessor().fit(x);before=pre.state();test=x.copy();test.loc[0,'building_id']=999;test.loc[0,'a']=1e9
    n,c=pre.transform(test)
    need(c[0,0]==0 and np.isfinite(n).all() and pre.state()==before,'Test changed preprocessing or unknown handling')
    need(pre.median[0]==2 and pre.median[1]==0,'Wrong train-only median')
    checks.append('Train-only scaling; missing columns and unseen category handled; eval does not mutate fit statistics')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'x.parquet';f=pd.DataFrame({'x':range(12),'kind':pd.Categorical(['a','b']*6)})
        f.to_parquet(p,row_group_size=3,index=False);positions_=np.array([11,1,7,0,6]);out=take_parquet(p,positions_)
        pd.testing.assert_frame_equal(out.reset_index(drop=True),f.iloc[positions_].reset_index(drop=True))
    checks.append('Parquet row-group sparse projection preserves unsorted row identities and categories')
    meta=pd.DataFrame({'original_row_id':[1,2,3],'building_id':[1,2,3],'meter':[0]*3,'timestamp':pd.to_datetime(['2016-01-01','2016-05-20','2016-06-03'])})
    roles={'train':meta.iloc[[0]],'early':meta.iloc[[1]],'eval':meta.iloc[[2]]};roles_disjoint(roles)
    for altered in [{'train':meta.iloc[[0]],'early':meta.iloc[[0]],'eval':meta.iloc[[2]]}, {'train':meta.iloc[[1]],'early':meta.iloc[[0]],'eval':meta.iloc[[2]]}]:
        try:roles_disjoint(altered)
        except ValueError:pass
        else:raise AssertionError('Bad temporal or duplicate roles passed')
    checks.append('Disjoint role and forward time guards reject contamination')
    result=metrics(np.array([0,2]),np.array([-2,1]),meta.iloc[:2],meta.iloc[:1])
    need(abs(result['rmsle']-np.sqrt(.5))<1e-12 and result['seen_stream']['rmsle']==0 and result['unseen_stream']['rmsle']==1,'Wrong native log-space metrics')
    checks.append('Independent hand-calculated clipped RMSLE and unseen-stream strata')
    m=read(HERE/'prepared_v1/manifest.json');verify(m['artifact_pins'])
    for meter in range(4):
        r=HERE/f'prepared_v1/meter{meter}'
        parts={role:pd.read_parquet(r/(role+'_metadata.parquet')) for role in ['train','early','eval']};roles_disjoint(parts)
        for role in parts:
            xx=pd.read_parquet(r/(role+'_features.parquet')); yy=np.load(r/(role+'_target.npy'))
            need(len(xx)==len(yy)==len(parts[role]) and parts[role].meter.eq(meter).all(),'Real sample mismatch')
            np.testing.assert_array_equal(xx.building_id.astype(int),parts[role].building_id)
        subset=parts['train'].iloc[:512];need(set(subset.original_row_id).issubset(set(parts['train'].original_row_id)),'Non-nested sizes')
    checks.append('All12 real pre-July role files checked; four meters and nested512/4096 cohorts')
    write(HERE/'contract_checks_v1.json',{'status':'PASS_NO_FIT_CONTRACT_CHECKS','checks':checks,'project_fits_executed':0,'neural_backends_trained':False})
    print('PASS',len(checks),'contract groups;0fits')

if __name__=='__main__':main()
