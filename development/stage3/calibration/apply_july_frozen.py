"""Apply frozen July state to a later supplied baseline file; NEVER read its targets."""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json
import numpy as np
import pandas as pd
from calibration import META,corrections
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',required=True);parser.add_argument('--base-column',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output)
    if out.exists():raise RuntimeError('Refusing overwrite output')
    freeze_folder=HERE/'run_v1/july_frozen'
    freeze=json.loads((freeze_folder/'freeze.json').read_text(encoding='utf-8'))
    assert sha(freeze_folder/'state.json')==freeze['state_sha256']
    assert sha(HERE/'registry_v1.json')==freeze['registry_sha256']
    for relative,digest in freeze['source_sha256'].items():assert sha(RESEARCH/relative)==digest
    state=json.loads((freeze_folder/'state.json').read_text(encoding='utf-8'))
    # Explicit column projection omits all target fields even if the input has them.
    frame=pd.read_parquet(Path(args.input),columns=META+[args.base_column])
    assert frame.original_row_id.is_unique
    assert frame.timestamp.min()>=pd.Timestamp('2016-07-01') and frame.timestamp.max()<pd.Timestamp('2016-09-01')
    base=frame[args.base_column].to_numpy(dtype='float64');assert np.isfinite(base).all() and (base>=0).all()
    delta=corrections(state,frame[META])
    for j,name in enumerate(('C1','C2','C3')):
        frame[name]=np.maximum(base+delta[:,j],0)
        frame['correction_'+name]=delta[:,j]
        frame['actual_change_'+name]=frame[name].to_numpy()-base
    out.mkdir(parents=True)
    frame.to_parquet(out/'predictions_without_targets.parquet',index=False)
    manifest={'status':'applied_without_target_access_or_scoring','rows':len(frame),'base_column':args.base_column,
        'input_path':str(Path(args.input).resolve()),'input_sha256':sha(Path(args.input)),
        'july_freeze_sha256':sha(freeze_folder/'freeze.json'),'predictions_sha256':sha(out/'predictions_without_targets.parquet'),
        'target_columns_read':[],'script_sha256':sha(Path(__file__)),
        'warning':freeze['transfer_warning']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
