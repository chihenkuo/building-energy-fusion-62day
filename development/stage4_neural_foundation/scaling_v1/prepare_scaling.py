"""Sample only existing pre-July training/validation artifacts; no fitting."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sys
from pathlib import Path
SCALE=Path(__file__).resolve().parent
sys.path.insert(0,str(SCALE.parent))
from common import *

def take_parquet(path, positions):
    ordered=np.argsort(positions); sorted_pos=positions[ordered]; pieces=[]; base=0
    p=pq.ParquetFile(path)
    for g in range(p.num_row_groups):
        size=p.metadata.row_group(g).num_rows
        local=sorted_pos[(sorted_pos>=base)&(sorted_pos<base+size)]-base
        if len(local): pieces.append(p.read_row_group(g,use_threads=False).take(pa.array(local)))
        base+=size
    need(len(sorted_pos)>0,'Empty sample')
    return pa.concat_tables(pieces).take(pa.array(np.argsort(ordered))).to_pandas()

def main():
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    source=RESEARCH/'stage3/forward_validation_runner/runs/run_v1/pilot_july/2016-07-01/prepared'
    manifest=source/'manifest.json'
    need(sha(manifest)=='cab15ae69128188df355c8d598154ba65ce5814142254650f259b21002dfd1ce','Changed prepared manifest')
    m=read(manifest);pins={str(manifest):sha(manifest)}
    for role in ['inner_fit','inner_es']:
        for a in m['roles'][role].values():
            if isinstance(a,dict) and 'path' in a: pins[str(source/a['path'])]=a['sha256']
    verify(pins)
    root=SCALE/'prepared_v1';root.mkdir(exist_ok=False)
    source_meta={r:pd.read_parquet(source/m['roles'][r]['metadata']['path']) for r in ['inner_fit','inner_es']}
    source_y={r:np.load(source/m['roles'][r]['target']['path'],mmap_mode='r',allow_pickle=False) for r in source_meta}
    fit=source_meta['inner_fit']
    need(not (fit.building_id.eq(1099)|(fit.meter.eq(0)&fit.building_id.le(104)&fit.timestamp.lt('2016-05-20'))).any(),'Unclean fit rows')
    records=[]
    for meter in range(4):
        dest=root/f'meter{meter}';dest.mkdir();parts={}
        for role,src,start,end,n,offset in [('train','inner_fit','2016-01-01','2016-05-20',65536,0),('early','inner_fit','2016-05-20','2016-06-03',1024,10),('eval','inner_es','2016-06-03','2016-07-01',2048,20)]:
            pos=positions(source_meta[src],meter,start,end,n,SEED+meter+offset)
            meta=source_meta[src].iloc[pos].reset_index(drop=True);parts[role]=meta
            old=pd.read_parquet(HERE/'prepared_v1'/f'meter{meter}'/(role+'_metadata.parquet'))
            pd.testing.assert_frame_equal(meta.iloc[:len(old)].reset_index(drop=True),old)
            x=take_parquet(source/m['roles'][src]['features']['path'],pos)
            need(len(x)==len(meta) and len(x.columns)==67,'Bad projection')
            for c in ['building_id','meter','site_id']: np.testing.assert_array_equal(x[c].astype(int),meta[c].astype(int))
            y=np.asarray(source_y[src][pos]);need(np.isfinite(y).all() and (y>=0).all(),'Bad target')
            meta.to_parquet(dest/(role+'_metadata.parquet'),index=False);x.to_parquet(dest/(role+'_features.parquet'),index=False)
            np.save(dest/(role+'_target.npy'),y,allow_pickle=False)
            records.append({'meter':meter,'role':role,'n':len(meta),'start':str(meta.timestamp.min()),'end':str(meta.timestamp.max()),'streams':int(meta.building_id.nunique()),'ordered_ids_sha256':__import__('hashlib').sha256(meta.original_row_id.to_numpy().tobytes()).hexdigest()})
        roles_disjoint(parts)
    outputs={str(p.resolve()):sha(p) for p in root.rglob('*') if p.is_file()}
    write(root/'manifest.json',{'status':'PREPARED_PREJULY_EXPLORATORY_SCREEN','source_pins':pins,'artifact_pins':outputs,'roles':records,'outer_targets_read':False,'project_fits_executed':0,'nested_old_cohorts_verified':True,'training_rows_per_meter':65536})
    print('Prepared12roles:65536train nested with previous4096,1024early,2048evaluation per meter;0fits',flush=True)

if __name__=='__main__': main()
