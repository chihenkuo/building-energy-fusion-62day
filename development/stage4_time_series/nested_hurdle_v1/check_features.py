from worker import *
reports=[]
for dataset in ['main','external']:
    case=next(c for c in read(PARENT/'preparation_completion_v1.json')['cases'] if c['dataset']==dataset);panel=Path(case['panel']);meta,y,es=tree.prior_data(panel,0)
    future=pd.read_parquet(panel/'future_mapping.parquet');future=future.loc[future.meter.eq(0),META].iloc[:128].reset_index(drop=True)
    x=tree.make_features(dataset,meta.iloc[:128],pd.Timestamp(case['inner_origin']));px=tree.make_features(dataset,future,pd.Timestamp(case['inner_end_exclusive']))
    need(list(x)==list(px) and x.dtypes.equals(px.dtypes),'Historical/future feature contract mismatch')
    need(len(x.columns)==(67 if dataset=='main' else 57),'Wrong head dimension')
    reports.append({'dataset':dataset,'features':len(x.columns),'historical_rows':len(x),'future_rows':len(px),'columns_and_dtypes_identical':True})
write(HERE/'feature_checks.json',{'status':'PASS_REAL_MAIN67_EXTERNAL57_FEATURE_CONTRACTS','reports':reports,'project_model_fits':0,'calibration_targets_read':False,'outer_targets_read':False,'source_pins':{str(p):sha(p) for p in [Path(__file__),HERE/'worker.py',PARENT/'tree_worker.py']}})
print('PASS_REAL_MAIN67_EXTERNAL57_FEATURE_CONTRACTS',flush=True)
