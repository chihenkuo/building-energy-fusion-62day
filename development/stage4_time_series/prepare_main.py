"""Prepare existing main origins without loading outer energy targets."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import argparse
import ast
import pyarrow as pa
import numpy as np
import pandas as pd
from panel import *

PATHS={'2016-06-01':'first_seed/2016-06-01','2016-07-01':'pilot_july/2016-07-01','2016-08-01':'first_seed/2016-08-01'}

def main(origin):
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    binding=RESEARCH/'stage3/local_calendar_temperature/release_v1.json'
    need(sha(binding)=='3a2893455653cfbc35e9d5387990fdf26bfe5467a84be2bbcd95d3f700fe8f7d','Changed source inventory')
    r=read(binding);source=RESEARCH/'stage3/forward_validation_runner/runs/run_v1'/PATHS[origin]/'prepared'
    manifest=source/'manifest.json';need(r['input_sha256'][str(manifest.resolve())]==sha(manifest),'Prepared manifest changed')
    m=read(manifest);pins={str(manifest.resolve()):sha(manifest),str(binding.resolve()):sha(binding)}
    for role in ['full_refit','score_raw']:
        for item in [m['roles'][role]['metadata'],m['roles'][role]['target']]:
            if item is not None:pins[str((source/item['path']).resolve())]=item['sha256']
    weather_file=RESEARCH.parent/'weather_train.csv';pins[str(weather_file.resolve())]=sha(weather_file)
    prep=RESEARCH/'stage3/forward_validation_runner/preparation_adapter.py'
    tree=ast.parse(prep.read_text(encoding='utf-8'))
    offsets=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OFFSETS' for t in n.targets))
    need(offsets==OFFSETS,'Weather shift differs from original representation');pins[str(prep.resolve())]=sha(prep)
    verify(pins)
    prior=pd.read_parquet(source/m['roles']['full_refit']['metadata']['path']);y=np.load(source/m['roles']['full_refit']['target']['path'],allow_pickle=False)
    outer=pd.read_parquet(source/m['roles']['score_raw']['metadata']['path'])
    bad=prior.building_id.eq(1099)|(prior.meter.eq(0)&prior.building_id.le(104)&prior.timestamp.lt('2016-05-20'))
    need(not bad.any(),'Unclean prior data')
    weather=pd.read_csv(weather_file,usecols=['site_id','timestamp']+WEATHER,parse_dates=['timestamp'])[['site_id','timestamp']+WEATHER]
    weather.timestamp+=pd.to_timedelta(weather.site_id.map(dict(enumerate(OFFSETS))),unit='h')
    result=save_panel(HERE/'prepared_main'/origin,prior,y,outer,origin,'2016-01-01',weather,pins)
    print({k:result[k] for k in ['origin','streams','eligible_streams','outer_rows','fallback_outer_rows','observed_prior_hours','missing_prior_hours']},flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--origin',choices=list(PATHS),required=True);args=a.parse_args();main(args.origin)
