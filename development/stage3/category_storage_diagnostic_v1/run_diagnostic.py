"""Category-only projected feature reads and model-structure counts; no predictions."""
from pathlib import Path
import os,sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import hashlib,json,time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(2);pa.set_io_thread_count(2)
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent.parent
PREP=OUT.parent/'rank1_comparator/prepared_v1'
RUN=OUT.parent/'rank1_comparator/run_v1'
CATS=['building_id','site_id','primary_use','hour','weekday','weekday_hour','building_weekday_hour','building_weekday','building_hour']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def parse_model(path):
    per_feature={};trees=[];feature_names=None
    byte_counts={'cat_threshold_lines':0,'cat_boundaries_lines':0,'feature_infos_line':0,'pandas_categorical_line':0}
    fields={}
    def finish():
        if not fields:return
        ncat=int(fields.get('num_cat','0'))
        nleaves=int(fields['num_leaves'])
        sf=np.fromstring(fields['split_feature'],sep=' ',dtype='int64')
        dt=np.fromstring(fields['decision_type'],sep=' ',dtype='int64')
        th=np.fromstring(fields['threshold'],sep=' ',dtype='float64')
        assert len(sf)==len(dt)==len(th)==nleaves-1
        which=np.flatnonzero((dt&1)!=0)
        assert len(which)==ncat
        bounds=np.fromstring(fields.get('cat_boundaries',''),sep=' ',dtype='int64')
        words=np.fromstring(fields.get('cat_threshold',''),sep=' ',dtype='uint64')
        if ncat:
            assert len(bounds)==ncat+1 and bounds[0]==0 and bounds[-1]==len(words)
            assert np.all(np.diff(bounds)>0) and np.all(words<=np.iinfo('uint32').max)
            np.testing.assert_array_equal(np.sort(th[which].astype('int64')),np.arange(ncat))
        else:assert not len(words)
        maxspan=0
        for node in which:
            cat=int(th[node]);assert th[node]==cat
            a,b=int(bounds[cat]),int(bounds[cat+1]);bits=words[a:b]
            name=feature_names[sf[node]];assert name in CATS
            nz=np.flatnonzero(bits);assert len(nz)>0
            highest=int(nz[-1])*32+int(bits[nz[-1]]).bit_length()-1
            r=per_feature.setdefault(name,{'categorical_splits':0,'uint32_words':0,'zero_words':0,'max_words_per_split':0,'highest_selected_category_id':0,'splits_with_trailing_zero_words':0})
            r['categorical_splits']+=1;r['uint32_words']+=len(bits);r['zero_words']+=int((bits==0).sum())
            r['max_words_per_split']=max(r['max_words_per_split'],len(bits))
            r['highest_selected_category_id']=max(r['highest_selected_category_id'],highest)
            r['splits_with_trailing_zero_words']+=int(nz[-1] != len(bits)-1)
            maxspan=max(maxspan,len(bits))
        trees.append({'tree_index':int(fields['Tree']),'leaves':nleaves,'categorical_splits':ncat,
            'cat_threshold_uint32_words':len(words),'zero_words':int((words==0).sum()),'max_words_per_cat_split':maxspan})
    with path.open('rb') as f:
        for raw in f:
            if raw.startswith(b'feature_names='):feature_names=raw.decode().strip().split('=',1)[1].split()
            for prefix,label in [(b'cat_threshold=', 'cat_threshold_lines'),(b'cat_boundaries=', 'cat_boundaries_lines'),
                                 (b'feature_infos=', 'feature_infos_line'),(b'pandas_categorical:', 'pandas_categorical_line')]:
                if raw.startswith(prefix):byte_counts[label]+=len(raw)
            if raw.startswith(b'Tree='):
                finish();fields={'Tree':raw.decode().strip().split('=',1)[1]}
            elif fields:
                key=raw.split(b'=',1)[0]
                if key in [b'num_leaves',b'num_cat',b'split_feature',b'decision_type',b'threshold',b'cat_boundaries',b'cat_threshold']:
                    fields[key.decode()]=raw.decode().strip().split('=',1)[1]
                elif raw.startswith(b'end of trees'):
                    finish();fields={}
        finish()
    assert len(trees)>0 and len(set(t['tree_index'] for t in trees))==len(trees)
    totalwords=sum(t['cat_threshold_uint32_words'] for t in trees)
    zero=sum(t['zero_words'] for t in trees)
    return {'model_bytes':path.stat().st_size,'trees':len(trees),'leaves':sum(t['leaves'] for t in trees),
        'categorical_splits':sum(t['categorical_splits'] for t in trees),
        'cat_threshold_uint32_words':totalwords,'zero_words':zero,'zero_word_fraction':zero/totalwords,
        'cat_threshold_uint32_payload_bytes':4*totalwords,
        'text_byte_counts':byte_counts,'cat_threshold_text_fraction':byte_counts['cat_threshold_lines']/path.stat().st_size,
        'per_categorical_feature':per_feature,'sample_first_tree':trees[0],
        'tree_with_most_threshold_words':max(trees,key=lambda t:t['cat_threshold_uint32_words'])}

def main():
    assert not (OUT/'manifest.json').exists(),'Preserve completed diagnostic'
    start=time.perf_counter();pm=read(PREP/'manifest.json')
    assert pm['status']=='completed_actual_feature_preparation'
    sources=[Path(__file__),OUT/'protocol.md',PREP/'manifest.json',RUN/'manifest.json',
        OUT.parent/'rank1_comparator/rank1_features.py',
        ROOT/'stage2/review/source_snapshots/solutions__rank-1__scripts__02_preprocess_data.py',
        ROOT/'stage2/review/source_snapshots/solutions__rank-1__scripts__03_train_lgb_meter.py',
        ROOT/'stage2/review/source_snapshots/solutions__rank-1__ashrae__utils.py',
        ROOT/'.venv-stage2/Lib/site-packages/lightgbm/basic.py']
    assert read(RUN/'manifest.json')['status']=='completed'
    for m in range(4):
        sources.append(RUN/f'meter{m}.txt')
        for part in ('train','dev'):sources.append(PREP/f'{part}_meter{m}_features.parquet')
    frozen={str(p):sha(p) for p in sources}
    for m in range(4):
        for part in ('train','dev'):
            n=f'{part}_meter{m}_features.parquet';assert frozen[str(PREP/n)]==pm['artifacts_sha256'][n]
    dump(OUT/'input_hashes_before.json',frozen)
    rows=[];readlog=[]
    for m in range(4):
        for part in ('train','dev'):
            p=PREP/f'{part}_meter{m}_features.parquet'
            table=pq.read_table(p,columns=CATS,use_threads=False)
            assert table.column_names==CATS
            x=table.to_pandas(use_threads=False)
            readlog.append({'file':str(p),'columns':CATS,'rows':len(x)})
            for c in CATS:
                a=x[c].to_numpy();assert a.dtype==np.dtype('int32')
                u=np.unique(a);positive=u[u>=0]
                lo=int(positive.min()) if len(positive) else None;hi=int(positive.max()) if len(positive) else None
                rows.append({'meter':m,'split':part,'feature':c,'rows':len(a),'min':int(u.min()),'max':int(u.max()),
                    'nunique':len(u),'nonnegative_unique':len(positive),'negative_missing_rows':int((a<0).sum()),
                    'nonnegative_min':lo,'nonnegative_max':hi,
                    'occupancy_in_zero_to_max':len(positive)/(hi+1) if hi is not None else None,
                    'occupancy_in_observed_minmax':len(positive)/(hi-lo+1) if hi is not None else None})
            del x,table
        print(f'meter {m} categorical projections counted',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'category_spans.csv',index=False)
    dump(OUT/'projection_log.json',readlog)
    models=[]
    for m in range(4):
        r=parse_model(RUN/f'meter{m}.txt');r['meter']=m;models.append(r)
        print(json.dumps({k:r[k] for k in ['meter','model_bytes','trees','cat_threshold_text_fraction','zero_word_fraction']}),flush=True)
    dump(OUT/'model_bitset_structure.json',models)
    totalbytes=sum(r['model_bytes'] for r in models);textbytes=sum(r['text_byte_counts']['cat_threshold_lines'] for r in models)
    words=sum(r['cat_threshold_uint32_words'] for r in models);zeros=sum(r['zero_words'] for r in models)
    for p,d in frozen.items():assert sha(p)==d,p
    result={'status':'completed_category_and_structure_only','model_bytes':totalbytes,'trees':sum(r['trees'] for r in models),
        'cat_threshold_text_bytes':textbytes,'cat_threshold_text_fraction':textbytes/totalbytes,
        'cat_threshold_uint32_words':words,'zero_words':zeros,'zero_word_fraction':zeros/words,
        'category_columns_decoded':CATS,'target_columns_decoded':[],'prediction_columns_decoded':[],
        'gte_columns_decoded':[],'models_retrained':0,'models_reencoded':0,'model_predictions_run':0,
        'all_input_hashes_unchanged':True,'elapsed_seconds':time.perf_counter()-start,
        'artifacts_sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}}
    dump(OUT/'manifest.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
