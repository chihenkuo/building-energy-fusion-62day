"""Check frozen output contracts using metadata arrays only; no cache access."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
OUT = HERE / 'run_v2'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    config = json.loads((HERE/'preparation_config.json').read_text(encoding='utf-8'))
    frozen = json.loads((HERE/'preparation_freeze_v2.json').read_text(encoding='utf-8'))
    assert sha(HERE/'preparation_freeze_v2.json') == manifest['freeze_sha256']
    for relative, digest in frozen['source_sha256'].items():
        assert sha(RESEARCH/relative) == digest
    for name, digest in manifest['artifacts_sha256'].items():
        assert sha(OUT/name) == digest
    ids = np.load(OUT/'train_row_ids.npy', allow_pickle=False)
    original = np.load(RESEARCH/'stage3/preparation/full_clean_train_row_ids.npy', allow_pickle=False)
    np.testing.assert_array_equal(ids, original)
    assert len(ids) == 9543337 and np.all(np.diff(ids)>0)
    chosen = np.load(OUT/'train_origin_index.npy', allow_pickle=False)
    lead = np.load(OUT/'train_horizon_hours.npy', allow_pickle=False)
    count = np.load(OUT/'train_valid_origin_count.npy', allow_pickle=False)
    history = np.load(OUT/'train_eligible_prior_row_count.npy', allow_pickle=False)
    assert all(len(a)==len(ids) for a in [chosen,lead,count,history])
    assert chosen.dtype == np.dtype('int8') and lead.dtype == np.dtype('uint16')
    origins = np.array([(pd.Timestamp(s)-pd.Timestamp('2016-01-01')).total_seconds()/3600
                        for s in config['train_origin_timestamps']], dtype='int64')
    t = origins[chosen] + lead
    # Independently compute selected rank and candidate count, without using the assignment function.
    rank = np.zeros(len(ids), dtype='int64')
    computed_count = np.zeros(len(ids), dtype='uint8')
    for i, c in enumerate(origins):
        valid = (t >= c) & (t < c+1488)
        computed_count += valid.astype('uint8')
        rank += valid & (i < chosen)
    np.testing.assert_array_equal(count, computed_count)
    draws = np.random.Generator(np.random.PCG64(20261009)).integers(0,count.astype('int64'),dtype='int64')
    np.testing.assert_array_equal(rank, draws)
    assert np.all((chosen>=0)&(chosen<6)) and np.all(lead<1488)
    assert np.all(history[chosen==0]==0)
    summary = json.loads((OUT/'support_summary.json').read_text(encoding='utf-8'))
    assert int((history>0).sum()) == summary['train']['actual_pair_history_nonempty_rows']
    support = pd.read_csv(OUT/'train_origin_day_meter_support.csv')
    assert support.rows.sum() == len(ids)
    assert support.actual_pair_history_nonempty_rows.sum() == int((history>0).sum())
    for day in [61,62]:
        frame = support.loc[support.horizon_day.eq(day)]
        assert frame.rows.sum() == summary['train']['day61_day62'][str(day)]['rows']
        assert frame.actual_pair_history_nonempty_rows.sum() == summary['train']['day61_day62'][str(day)]['actual_pair_history_nonempty_rows']
    dev_ids = np.load(OUT/'dev_row_ids.npy',allow_pickle=False)
    dev_origin = np.load(OUT/'dev_origin_index.npy',allow_pickle=False)
    dev_lead = np.load(OUT/'dev_horizon_hours.npy',allow_pickle=False)
    assert len(dev_ids)==3460272 and len(dev_ids)==len(dev_origin)==len(dev_lead)
    assert np.all(np.diff(dev_ids)>0) and np.all(dev_origin==6)
    assert np.all(dev_lead<1488) and np.unique(dev_lead).size==1488
    assert np.intersect1d(ids,dev_ids,assume_unique=True).size==0
    result = {'status':'passed', 'manifest_sha256':sha(OUT/'manifest.json'),
        'all_frozen_source_and_output_hashes_match':True,
        'exact_original_fullclean_train_ids_once_sorted':True,
        'independent_saved_array_rank_candidate_and_seed_replay':True,
        'day61_day62_and_allrow_support_reconciles':True,
        'dev_fixed_origin_and_disjoint_ids':True,
        'raw_cache_read_during_this_check':False,
        'target_or_prediction_columns_read':False,
        'limitation':'Saved origin+horizon consistency checked here; actual timestamp alignment was checked in the original five-column metadata preparation, whose projection/source hashes are preserved.'}
    (HERE/'delivery_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
