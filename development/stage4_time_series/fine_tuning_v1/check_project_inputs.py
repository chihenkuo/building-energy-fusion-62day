import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import gc,torch
from inputs import *
from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
torch.set_num_threads(1);np.random.seed(20261009)
checks=[]
for origin in ['2016-06-01','2016-07-01','2016-08-01']:
    panel=HERE/'prepared_main'/origin;m=read(panel/'manifest.json');verify(m['artifact_pins'])
    for meter in range(4):
        phases={}
        for phase in ['selection','validation','refit']:
            values,receipt=training_inputs(panel,meter,phase)
            expected=pd.Timestamp(origin)-pd.Timedelta(hours=HORIZON if phase=='selection' else 0)
            need(pd.Timestamp(receipt['last_target_time_exclusive'])==expected,'Incorrect phase boundary')
            need(all(set(x['future_covariates'])==set(EXOG) and all(v is None for v in x['future_covariates'].values()) for x in values),'Outer covariate values entered fitting')
            need(all(set(x['past_covariates'])==set(EXOG) and all(len(w)==len(x['target']) for w in x['past_covariates'].values()) for x in values),'Covariate/target mismatch')
            ds=Chronos2Dataset(values[:1],context_length=CONTEXT,prediction_length=HORIZON,batch_size=11,output_patch_size=16,min_past=CONTEXT,mode=DatasetMode.VALIDATION if phase=='validation' else DatasetMode.TRAIN)
            context,target,cov,n=ds._construct_slice(0)
            need(context.shape==(11,CONTEXT) and target.shape==(11,HORIZON) and n==1,'Unexpected native dimensions')
            need(torch.isnan(cov[0]).all() and torch.isnan(target[1:]).all(),'Target/covariate channel leak')
            phases[phase]={'series':len(values),'maximum_length':receipt['maximum_target_length'],'exclusive_boundary':receipt['last_target_time_exclusive'],
                'observed_target_values':sum(int(np.isfinite(x['target']).sum()) for x in values),
                'true_zero_target_values':sum(int((x['target']==0).sum()) for x in values)}
            del values,ds;gc.collect()
        checks.append({'origin':origin,'meter':meter,'phases':phases});print('PASS',origin,meter,flush=True)
write(Path(__file__).parent/'project_input_checks_v1.json',{'status':'PASS12MAIN_FINETUNING_INPUT_BOUNDARIES','checks':checks,
    'training_fits':0,'outer_target_values_read':False,'GPU_used':False,'final_test_read':False,
    'native_slices_checked':'First eligible series of every origin/meter/phase;all input shapes and cutoff metadata checked.'})
