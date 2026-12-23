"""All-row features only, no target column or target-array reads."""
from protocol import *
import numpy as np,pandas as pd,pyarrow as pa
sys.path.insert(0,str(ADAPTER))
import preparation_adapter as prep
pa.set_cpu_count(2);pa.set_io_thread_count(2)
def main():
    release=read(H/'release.json');verify(release['pins']);dest=H/'prepared';dest.mkdir(exist_ok=False)
    source=read(SOURCE/'manifest.json');contract=source['feature_contract']
    values=source['public_primary_use_values'];need(values==sorted(pd.read_csv(R.parent/'building_metadata.csv',usecols=['primary_use']).primary_use.dropna().unique()),'Changed public vocabulary')
    weather=pd.read_csv(R.parent/'weather_train.csv',usecols=['site_id','timestamp']+prep.WEATHER,parse_dates=['timestamp'])
    weather.timestamp+=pd.to_timedelta(weather.site_id.map(dict(enumerate(prep.OFFSETS))),unit='h')
    weather=weather.loc[weather.timestamp.lt(END)].copy()
    context=prep.load_weather_helper(R)(weather,grid_start='2016-01-01',grid_end_exclusive=pd.Timestamp(END))
    records=[];pins={}
    for meter in range(4):
        filters=[('timestamp','>=',pd.Timestamp(START)),('timestamp','<',pd.Timestamp(END)),('meter','==',meter)]
        raw=pd.concat([pd.read_parquet(path,columns=prep.INPUT,filters=filters) for path in CACHES],ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
        need(list(raw.columns)==prep.INPUT and raw.original_row_id.is_unique,'Bad raw feature projection')
        need(raw.timestamp.ge(START).all() and raw.timestamp.lt(END).all() and raw.meter.eq(meter).all(),'Wrong projection')
        meta=raw[prep.META].copy();x=prep.attach(raw,context,weather,values)
        need(prep.feature_contract(x)==contract,'Changed feature contract')
        for col in contract['categoricals']:x[col]=x[col].cat.codes.astype('int32')
        base=NF/'scaling_v1/prepared_v1'/f'meter{meter}';sample=pd.read_parquet(base/'eval_metadata.parquet')
        pos=pd.Index(meta.original_row_id).get_indexer(sample.original_row_id);need((pos>=0).all(),'Missing old sample rows')
        pd.testing.assert_frame_equal(meta.iloc[pos].reset_index(drop=True),sample,check_exact=True)
        pd.testing.assert_frame_equal(x.iloc[pos].reset_index(drop=True),pd.read_parquet(base/'eval_features.parquet'),check_exact=True)
        for role in ['train','early']:
            old=pd.read_parquet(base/(role+'_metadata.parquet'))
            need(old.timestamp.lt(START).all() and not old.original_row_id.isin(meta.original_row_id).any(),'Training/selection overlap')
        folder=dest/f'meter{meter}';folder.mkdir()
        for name,frame in [('metadata',meta),('features',x)]:
            path=folder/(name+'.parquet');frame.to_parquet(path,index=False,row_group_size=32768);pins[str(path)]=sha(path)
        record={'meter':meter,'rows':len(meta),'old_sample_rows_exact':len(sample),'first':str(meta.timestamp.min()),'last':str(meta.timestamp.max()),'sites':int(meta.site_id.nunique()),'streams':int(meta.building_id.nunique())}
        records.append(record);event('PREPARED_FULL_METER',**record)
    write(dest/'completion.json',{'status':'PASS_ALL_ROWS_FEATURES_8192_EXACT_SAMPLE_REPLAYS','release_sha256':sha(H/'release.json'),'records':records,'pins':pins,'target_columns_read':False,'target_arrays_read':False,'new_fits':0})
if __name__=='__main__':main()
