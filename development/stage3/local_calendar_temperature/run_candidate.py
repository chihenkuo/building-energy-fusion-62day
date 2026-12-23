"""Prediction-only runner; all origins complete before the independent scorer."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import argparse
import gc
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits
import model
import io_contract as io


def align_reference(meta, parts):
    reference = pd.concat(parts,ignore_index=True).sort_values('original_row_id').reset_index(drop=True)
    io.need(reference.original_row_id.is_unique and len(reference) == len(meta), 'Reference identity mismatch')
    reference = reference.set_index('original_row_id').loc[meta.original_row_id].reset_index()
    io.need(reference[io.META].equals(meta.reset_index(drop=True)), 'Reference metadata mismatch')
    return reference.prediction_log.to_numpy(dtype='float32')


def run(release, digest, output):
    predecessor = io.lane_ready()
    packet = io.load_release(release,digest)
    output = Path(output).resolve()
    io.need(output.is_relative_to(io.HERE/'runs') and output != io.HERE/'runs', 'Output outside candidate runs')
    output.mkdir(parents=True,exist_ok=False)
    pa.set_cpu_count(1); pa.set_io_thread_count(1)
    io.dump(output/'started.json',{'status':'STARTED_PREDICTION_ONLY','predecessor':predecessor,
        'release_path':str(Path(release).resolve()),'release_sha256':digest,'outer_targets_read':False})
    fits, predictions, artifacts = [],[],[]
    for entry in packet['prepared']:
        origin = entry['origin']; root = Path(entry['path']).parent; m = io.read(entry['path'])
        dest = output/origin; dest.mkdir()
        role = m['roles']['full_refit']; outer = m['roles']['score_raw']
        train = pd.read_parquet(io.child(root,role['metadata']['path']),columns=io.META)
        tx = pd.read_parquet(io.child(root,role['features']['path']),columns=io.FEATURES)
        y = np.load(io.child(root,role['target']['path']),allow_pickle=False)
        meta = pd.read_parquet(io.child(root,outer['metadata']['path']),columns=io.META)
        vx = pd.read_parquet(io.child(root,outer['features']['path']),columns=io.FEATURES)
        bad = train.building_id.eq(1099) | (train.meter.eq(0)&train.building_id.le(104)&train.timestamp.lt('2016-05-20'))
        io.need(not bad.any() and train.timestamp.lt(origin).all(), 'Unclean or nonhistorical training rows')
        io.need(y.dtype == np.float32 and len(y) == len(train) == len(tx) and len(meta) == len(vx), 'Mismatched prepared rows')
        parts = [pd.read_parquet(p['path']) for p in packet['references'] if p['origin'] == origin]
        fallback = align_reference(meta,parts); del parts
        for arm in io.ARMS:
            print(origin,arm,'FITTING_LOCAL_SYSTEM',flush=True)
            start = time.perf_counter()
            with threadpool_limits(limits=1): fitted = model.fit(train,tx,y,origin,arm)
            fit_seconds = time.perf_counter()-start
            used = fitted.pop('used_original_row_ids')
            used_hash = hashlib.sha256(used.tobytes()).hexdigest(); used_n = len(used); del used
            path = dest/(arm+'.npz'); np.savez_compressed(path,**fitted)
            with np.load(path,allow_pickle=False) as archive: restored = {k:archive[k] for k in archive.files}
            for key in fitted: np.testing.assert_array_equal(fitted[key],restored[key])
            start = time.perf_counter()
            with threadpool_limits(limits=1): pred,seen = model.predict(restored,meta,vx,fallback)
            prediction_seconds = time.perf_counter()-start
            np.testing.assert_array_equal(pred[~seen],fallback[~seen])
            frame = meta.copy(); frame['prediction_log'] = pred
            pred_path = dest/(arm+'_predictions.parquet'); frame.to_parquet(pred_path,index=False)
            rr = {'origin':origin,'arm':arm,'local_regressions':len(fitted['keys']),
                  'training_rows_in_90_day_window':used_n,'training_ordered_ids_sha256':used_hash,
                  'training_seconds':fit_seconds,'prediction_seconds':prediction_seconds,
                  'serialized_coefficient_bytes':path.stat().st_size,'reference_fallback_rows':int((~seen).sum()),
                  'outer_rows':len(meta),'roundtrip_exact':True,'cpu_threads':1,'GPU_used':False,
                  'outer_targets_read':False,'model_path':str(path),'model_sha256':io.sha(path)}
            receipt = dest/(arm+'_fit.json'); io.dump(receipt,rr)
            fits.append({**rr,'receipt_path':str(receipt),'receipt_sha256':io.sha(receipt)})
            predictions.append({'origin':origin,'arm':arm,**io.record(pred_path,output),'rows':len(meta)})
            artifacts.extend(io.record(p,output) for p in (path,pred_path,receipt))
            del fitted,restored,frame,pred,seen; gc.collect()
        del train,tx,y,meta,vx,fallback; gc.collect()
    io.verify(packet['source_sha256']); io.verify(packet['input_sha256'])
    io.dump(output/'completion.json',{'status':'COMPLETE_LOCAL_BASELINE_PREDICTIONS',
        'release_path':str(Path(release).resolve()),'release_sha256':digest,
        'primary':packet['primary'],'origins':list(io.ORIGINS),'arms':list(io.ARMS),
        'fits':fits,'predictions':predictions,'artifacts':artifacts,
        'system_fits':len(fits),'local_regressions':sum(f['local_regressions'] for f in fits),
        'source_unchanged':True,'outer_targets_read':False,'final_test_accessed':False})
    print('COMPLETE_LOCAL_BASELINE_PREDICTIONS',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--release',required=True)
    parser.add_argument('--sha256',required=True); parser.add_argument('--output',required=True)
    a = parser.parse_args(); run(a.release,a.sha256,a.output)
