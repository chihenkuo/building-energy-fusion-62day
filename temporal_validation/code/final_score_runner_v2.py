"""Bound final-scoring runner. Not invoked against real reserved sources yet.

All forecast artifacts must pass the complete eight-window barrier before any
target source is opened. Source schemas, units, paths and hashes are committed
in that same pre-fit release. This module never fits or selects a model.
"""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
import prediction_barrier_v2 as barrier
import target_row_parser as parser
import score_kernel_v2 as kernel
import frozen_analysis_v1 as analysis

MODULES=['final_score_runner_v2.py','frozen_analysis_v1.py','paired_cluster_intervals_v1.py','prediction_barrier_v2.py','history_cleaning_v1.py',
         'target_row_parser.py','score_kernel_v2.py','score_kernel.py','calendar_policy.py']

def source_hash(stream):
    stream.seek(0);h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    stream.seek(0);return h.hexdigest()

@contextmanager
def verified_source(spec, audit):
    path=Path(spec['path'])
    kernel.need(path.is_absolute(),'Target source requires committed absolute path')
    with path.open('rb') as f:
        audit.append(dict(event='SOURCE_OPENED_AFTER_BARRIER',path=str(path)))
        kernel.need(source_hash(f)==spec['sha256'],'Target source hash differs from frozen binding')
        yield f
        kernel.need(source_hash(f)==spec['sha256'],'Target source changed during reading')

def bound_sources(release):
    specs=release.get('target_sources')
    kernel.need(isinstance(specs,dict) and set(specs)==set(kernel.UNITS),'Both target sources must be bound')
    for ds,spec in specs.items():
        kernel.need(spec['target_unit']==kernel.UNITS[ds],'Target source unit differs')
        kernel.need(Path(spec['path']).is_absolute(),'Source path must be absolute')
        kernel.need(len(spec['sha256'])==64,'Missing source digest')
    b=specs['bdg2017']
    kernel.need(b['format']=='kaggle2017_csv' and
                b['header']=='row_id,building_id,meter,timestamp,meter_reading','Unexpected Kaggle source schema')
    c=specs['cofactor2021']
    kernel.need(c['format']=='cofactor_semicolon_zip' and c['source_unit']=='Wh','Unexpected COFACTOR source schema')
    buildings=c['buildings']
    kernel.need(len(buildings)>0 and len({x['building_id'] for x in buildings})==len(buildings) and
                len({x['member'] for x in buildings})==len(buildings),'Duplicate/empty COFACTOR source roster')
    kernel.need(all(isinstance(x['building_id'],int) and x['building_id']>=0 for x in buildings),'Bad source building identity')
    return specs

def target_rows(spec,*,dataset,origin,audit):
    with verified_source(spec,audit) as f:
        if dataset=='bdg2017':
            kernel.need(f.readline().decode('ascii').strip()==spec['header'],'Kaggle header differs')
            for raw in f:
                if not raw.strip():continue
                row=parser.bdg2017(raw,origin=origin,role='forecast_truth')
                if row is not None:
                    yield ((1<<48)+row['row_id'],row['building_id'],row['meter'],row['timestamp'],row['target_native'])
        else:
            with zipfile.ZipFile(f) as archive:
                names=[x.filename for x in archive.infolist() if not x.is_dir()]
                kernel.need(len(names)==len(set(names)) and set(names)=={x['member'] for x in spec['buildings']},'Archive roster differs')
                for item in spec['buildings']:
                    with archive.open(item['member']) as member:
                        head=member.readline().removeprefix(b'\xef\xbb\xbf').rstrip(b'\r\n').split(b';')
                        kernel.need(head[0]==b'Header_line' and not b''.join(head[2:]).strip(),'Malformed header length declaration')
                        n=int(head[1]);kernel.need(4<=n<=100,'Invalid COFACTOR header length')
                        header=[member.readline().decode('utf-8-sig').strip().split(';') for _ in range(n-1)]
                        columns=header[-1];kernel.need(columns.count('ElImp')==1,'Ambiguous ElImp header')
                        index=columns.index('ElImp')
                        kernel.need(index<len(header[-3]) and header[-3][index]==spec['source_unit'],'COFACTOR source unit differs')
                        for raw in member:
                            if not raw.strip():continue
                            row=parser.cofactor(raw,origin=origin,role='forecast_truth',target_index=index,
                                column_count=len(columns),source_unit=spec['source_unit'])
                            if row is not None:yield (None,item['building_id'],0,row['timestamp'],row['target_native'])

def load_truth(spec,ledger,*,dataset,origin,audit):
    ledger=kernel.validate_grid(ledger,dataset,origin)
    if dataset=='cofactor2021':
        kernel.need(set(ledger.building_id)=={x['building_id'] for x in spec['buildings']} and ledger.meter.eq(0).all(),
                    'COFACTOR ledger and source buildings differ')
    keys=['building_id','meter','timestamp']
    index=pd.MultiIndex.from_frame(ledger[keys]);values=np.full(len(ledger),np.nan);seen=np.zeros(len(ledger),bool)
    records=[];decoded=0
    def place(records):
        nonlocal decoded
        frame=pd.DataFrame.from_records(records,columns=['source_id']+keys+['target_native'])
        where=index.get_indexer(pd.MultiIndex.from_frame(frame[keys]))
        kernel.need((where>=0).all(),'Decoded target lies outside complete frozen ledger')
        kernel.need(len(np.unique(where))==len(where) and not seen[where].any(),'Duplicate target row')
        if dataset=='bdg2017':
            kernel.need(np.array_equal(frame.source_id.to_numpy(dtype='int64'),ledger.original_row_id.to_numpy()[where]),
                        'Kaggle row IDs differ from canonical ledger')
        values[where]=frame.target_native.to_numpy(dtype='float64');seen[where]=True;decoded+=len(frame)
    for record in target_rows(spec,dataset=dataset,origin=origin,audit=audit):
        records.append(record)
        if len(records)==50000:place(records);records=[]
    if records:place(records)
    kernel.need(seen.all(),'Missing source rows; source gaps are not missing-value tokens')
    result=ledger.copy();result['target_native']=values
    return result,dict(dataset=dataset,origin=origin,decoded_target_rows=decoded,
        missing_target_tokens=int(np.isnan(values).sum()),source_sha256=spec['sha256'])

def run(release_path,*,expected_release_sha256,inventory_path,output_dir):
    release_path=Path(release_path).resolve();root=release_path.parent
    output=Path(output_dir).resolve();kernel.need(not output.exists(),'Never overwrite final evaluation output')
    # Preflight checks use artifact/configuration bytes only, never source targets.
    raw=release_path.read_bytes();kernel.need(barrier.digest(raw)==expected_release_sha256,'Release commitment mismatch')
    release=json.loads(raw);specs=bound_sources(release);analysis.validate(release)
    implementation=release.get('scoring_implementation')
    kernel.need(isinstance(implementation,dict) and set(implementation)==set(MODULES),'Complete scorer implementation binding required')
    for name in MODULES:
        snapshot=barrier.blob(implementation[name],root)
        kernel.need(barrier.digest(snapshot)==barrier.digest((Path(__file__).parent/name).read_bytes()),'Scorer implementation changed: '+name)
    verified=barrier.verify(release_path,expected_release_sha256=expected_release_sha256,inventory_path=inventory_path)
    audit=[dict(event='ALL_PREDICTIONS_VERIFIED',release_sha256=expected_release_sha256,
                inventory_sha256=verified['inventory_sha256'],forecasts=len(verified['forecasts']))]
    inventory_raw=Path(inventory_path).read_bytes()
    kernel.need(barrier.digest(inventory_raw)==verified['inventory_sha256'],'Inventory changed after barrier')
    inventory=json.loads(inventory_raw)
    predmap={(x['dataset'],x['origin'],x['model']):x for x in inventory['forecasts']}
    metrics=[];groups=[];access=[];rosters={}
    for w in release['windows']:
        dataset,origin=w['dataset'],w['origin']
        ledger=pd.read_parquet(io.BytesIO(barrier.blob(w['ledger'],root)))
        roster=ledger[analysis.KEYS].drop_duplicates().sort_values(analysis.KEYS).reset_index(drop=True)
        if dataset in rosters:pd.testing.assert_frame_equal(rosters[dataset],roster,check_dtype=False)
        else:rosters[dataset]=roster
        # Verify this window's prediction snapshots again before its source read.
        snapshots={m['name']:barrier.blob(predmap[(dataset,origin,m['name'])]['prediction'],root) for m in release['models']}
        truth,receipt=load_truth(specs[dataset],ledger,dataset=dataset,origin=origin,audit=audit);access.append(receipt)
        for name,raw_prediction in snapshots.items():
            predictions=pd.read_parquet(io.BytesIO(raw_prediction))
            result,group=kernel.score(ledger,predictions,truth,dataset=dataset,origin=origin,target_unit=specs[dataset]['target_unit'])
            result['model']=name;metrics.append(result)
            group=group.assign(dataset=dataset,origin=origin,model=name);groups.append(group)
    primary=[x for x in metrics if x['origin'].endswith('-01-01')]
    secondary=[]
    for dataset in kernel.UNITS:
        origins=[w['origin'] for w in release['windows'] if w['dataset']==dataset]
        for model in release['models']:
            rows=[x for x in metrics if x['dataset']==dataset and x['model']==model['name']]
            secondary.append(dict(dataset=dataset,model=model['name'],four_origin_mean_rmsle=kernel.equal_origin_mean(rows,dataset=dataset,expected_origins=origins)))
    grouped=pd.concat(groups,ignore_index=True)
    intervals=analysis.analyze(release,grouped,rosters,metrics)
    report=dict(status='COMPLETE_BOUND_SCORING_AND_FROZEN_INTERVALS_NO_MODEL_SELECTION',release_sha256=expected_release_sha256,
        year_entry_primary=primary,four_origin_prequential_secondary=secondary,per_origin_metrics=metrics,
        source_access=access,barrier=verified,event_order=audit,
        checked_at=datetime.now().astimezone().isoformat(),model_fits=0,
        uncertainty_intervals_computed=True,statistical_analysis=intervals,
        limitation='Scoring does not establish preregistration, pretraining non-overlap or superiority. Intervals follow the frozen contrast families and remain approximate and conditional on these models and origins.')
    output.mkdir(parents=True,exist_ok=False)
    grouped.to_csv(output/'grouped_errors.csv',index=False)
    (output/'intervals.json').write_text(json.dumps(intervals,ensure_ascii=False,indent=2),encoding='utf8')
    (output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report
