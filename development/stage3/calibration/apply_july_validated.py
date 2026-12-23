"""Validated application to the authorized full native base; decode no targets."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import argparse,hashlib,json
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
from calibration import META,corrections
from validated_guard import load_verified,sha
ALLOWED_BASE_COLUMNS=('full_meter_lgb_native',)

def projection_sha(frame,base_column):
    h=hashlib.sha256(b'metadata-plus-authorized-base-v1;ordered-rows;little-endian64\n')
    for column in META+[base_column]:
        if column=='timestamp':values=frame[column].to_numpy(dtype='datetime64[ns]').view('int64').astype('<i8',copy=False)
        elif column==base_column:values=frame[column].to_numpy(dtype='<f8')
        else:values=frame[column].to_numpy(dtype='<i8')
        h.update(column.encode('utf-8')+b'\0'+values.tobytes())
    return h.hexdigest()

def apply_file(input_path,base_column,output):
    # Reject targets and all unregistered model columns before opening the input.
    if base_column not in ALLOWED_BASE_COLUMNS:raise ValueError('Unregistered base column; only full_meter_lgb_native is authorized')
    out=Path(output)
    if out.exists():raise RuntimeError('Refusing overwrite output')
    checked=load_verified();state=checked['state'];source=Path(input_path)
    before={'bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}
    frame=pd.read_parquet(source,columns=META+[base_column])
    assert list(frame.columns)==META+[base_column]
    assert frame.original_row_id.is_unique and len(frame)>0
    assert frame.timestamp.min()>=pd.Timestamp('2016-07-01') and frame.timestamp.max()<pd.Timestamp('2016-09-01')
    base=frame[base_column].to_numpy(dtype='float64');assert np.isfinite(base).all() and (base>=0).all()
    projected_hash=projection_sha(frame,base_column)
    delta=corrections(state,frame[META])
    for j,variant in enumerate(('C1','C2','C3')):
        frame[variant]=np.maximum(base+delta[:,j],0)
        frame['correction_'+variant]=delta[:,j]
        frame['actual_change_'+variant]=frame[variant].to_numpy()-base
    load_verified(checked['release_sha256'])
    assert before=={'bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}
    out.mkdir(parents=True)
    target=out/'predictions_without_targets.parquet';frame.to_parquet(target,index=False)
    after=load_verified(checked['release_sha256'])
    assert before=={'bytes':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns}
    result={'status':'applied_without_target_decoding_or_scoring','rows':len(frame),'base_column':base_column,
        'input_path':str(source.resolve()),'input_stat':before,'input_projection_sha256':projected_hash,
        'input_whole_file_hash_computed':False,'input_columns_decoded':META+[base_column],'target_columns_decoded':[],
        'guard_release_sha256':after['release_sha256'],'july_freeze_sha256':after['run_manifest']['july_freeze_sha256'],
        'july_state_sha256':after['freeze']['state_sha256'],'july_fit_ids_file_sha256':after['freeze']['fit_ids_file_sha256'],
        'sources_and_bundle_checked_before_and_after':True,'predictions_sha256':sha(target),
        'script_sha256':sha(Path(__file__)),'transfer_warning':after['freeze']['transfer_warning']}
    (out/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--base-column',choices=ALLOWED_BASE_COLUMNS,required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    print(json.dumps(apply_file(args.input,args.base_column,args.output),indent=2))
if __name__=='__main__':main()
