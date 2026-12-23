import sys
from pathlib import Path
EXT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXT.parent))
from panel import *
from prepare_external import SOURCE,LOADS,ORIGINS
from monthly_target_store import metadata_grid

contract=read(SOURCE/'features_2018_v1/contract.json');checks=[]
for origin in ORIGINS:
    root=EXT/'prepared'/origin;manifest=read(root/'manifest.json');verify(manifest['artifact_pins'])
    access=read(root/'historical_access.json');need(access['future_target_partitions_opened']==0,'Future target access')
    need(all(pd.Timestamp(x['end_exclusive'])<=pd.Timestamp(origin) for x in access['opened_partitions']),'Access reached future months')
    values=np.load(root/'past_log.npy',mmap_mode='r');mask=np.load(root/'past_mask.npy',mmap_mode='r');ids=np.load(root/'past_row_ids.npy',mmap_mode='r')
    need(values.shape==mask.shape==ids.shape and np.isfinite(values).all(),'Invalid panel arrays')
    need(np.array_equal(ids>=0,mask) and np.all(values[~mask]==0),'Availability/identity mismatch')
    catalog=pd.read_parquet(root/'catalog.parquet');mapping=pd.read_parquet(root/'future_mapping.parquet')
    original=metadata_grid(contract,start=origin,end_exclusive=pd.Timestamp(origin)+pd.Timedelta(hours=HORIZON))
    np.testing.assert_array_equal(mapping.original_row_id,original.row_id)
    need(len(catalog)==120 and set(catalog.meter)==set(LOADS.values()),'Invalid stream/load mapping')
    need(mask.sum()==manifest['observed_prior_hours'] and ((values==0)&mask).sum()==manifest['true_zero_prior_hours'],'Missing rows or valid zeros changed')
    for meter in range(3):
        train=training_frame(root,meter);future=future_frame(root,meter)
        need(train.ds.max()<pd.Timestamp(origin) and future.ds.min()==pd.Timestamp(origin),'Training/inference boundary changed')
        need('y' not in future and train.available_mask.isin([0.,1.]).all(),'Future labels or invalid masks')
    checks.append({'origin':origin,'passed':True,'valid_zero_hours':manifest['true_zero_prior_hours'],'eligible_streams':manifest['eligible_streams'],'future_rows':len(mapping)})
write(EXT/'preparation_checks.json',{'status':'PASS_FOUR_EXTERNAL_SEQUENCE_PANELS','checks':checks,'model_fits':0,'future_target_values_read':False})
print('PASS4 external panel contracts',flush=True)
