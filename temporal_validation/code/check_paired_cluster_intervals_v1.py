"""Synthetic statistical checks only. Does not open reserved targets."""
from pathlib import Path
from datetime import datetime
import hashlib
import itertools
import json
import numpy as np
import pandas as pd
import paired_cluster_intervals_v1 as pc

H = Path(__file__).resolve().parent


def fixture(dataset, four=True):
    year = '2017' if dataset == 'bdg2017' else '2021'
    origins = [year+x for x in ('-01-01', '-04-01', '-07-01', '-10-01')][:4 if four else 1]
    roster = pd.DataFrame(dict(building_id=[0, 1, 2, 3, 4, 5], meter=[0]*6, site_id=[0, 0, 1, 1, 2, 2]))
    records = []
    for o, origin in enumerate(origins):
        for model in ['control', 'candidate']:
            for b in range(6):
                n = (b+1)*100 + o
                residual = .2 + b*.11 + o*.06
                if model == 'candidate':
                    residual *= .5 + b*.08 - o*.01
                records.append(dict(building_id=b, meter=0, site_id=b//2, dataset=dataset,
                                    origin=origin, model=model, n=n, sse=n*residual**2))
    return pd.DataFrame(records), roster, origins


def direct(frame, dataset, origins, sampled):
    """Independent calculation from stream records and sampled cluster copies."""
    cluster = 'site_id' if dataset == 'bdg2017' else 'building_id'
    means = []
    for model in ['control', 'candidate']:
        rmsles = []
        for origin in origins:
            part = frame.loc[(frame.model == model) & (frame.origin == origin)]
            copies = [part.loc[part[cluster] == c] for c in sampled]
            combined = pd.concat(copies)
            rmsles.append(float(np.sqrt(combined.sse.sum()/combined.n.sum())))
        means.append(float(np.mean(rmsles)))
    return means[0]-means[1], 100*(1-means[1]/means[0])


def main():
    cases = []; rejected = []
    for dataset in ['bdg2017', 'cofactor2021']:
        for four in [False, True]:
            frame, roster, origins = fixture(dataset, four)
            args = dict(dataset=dataset, candidate='candidate', control='control', origins=origins,
                        replicates=800, seed=17031, family_size=2)
            result = pc.paired_intervals(frame, roster, **args)
            ids = list(range(3 if dataset == 'bdg2017' else 6))
            assert result['cluster_ids'] == ids
            a, b = direct(frame, dataset, origins, ids)
            np.testing.assert_allclose([result['point']['rmsle_reduction'], result['point']['gain_pct']], [a, b], rtol=1e-13)
            # Enumerate all 27 draws on the three-site case independently.
            if dataset == 'bdg2017':
                matrix, _, _ = pc.prepare(frame, roster, **{k:args[k] for k in ['dataset','candidate','control','origins']})
                for sample in itertools.product(ids, repeat=3):
                    expected = direct(frame, dataset, origins, sample)
                    got = pc.metrics(matrix[:, sample].sum(axis=1))
                    np.testing.assert_allclose([got['rmsle_reduction'], got['gain_pct']], expected, rtol=1e-13)
            # Replay quantiles via duplicated original stream rows, not matrix sums.
            rng = np.random.default_rng(args['seed'])
            draws = np.array([direct(frame, dataset, origins, rng.integers(0, len(ids), len(ids)))
                              for _ in range(args['replicates'])])
            np.testing.assert_allclose(result['intervals']['rmsle_reduction'], np.quantile(draws[:,0], [.0125,.9875]), rtol=1e-12)
            np.testing.assert_allclose(result['intervals']['gain_pct'], np.quantile(draws[:,1], [.0125,.9875]), rtol=1e-12)
            shuffled = pc.paired_intervals(frame.sample(frac=1, random_state=1), roster.sample(frac=1, random_state=2), **args)
            assert shuffled == result
            swapped = pc.paired_intervals(frame, roster, **dict(args,candidate='control',control='candidate'))
            np.testing.assert_allclose(swapped['intervals']['rmsle_reduction'], -np.array(result['intervals']['rmsle_reduction'])[::-1])
            cases.append(dict(dataset=dataset, origins=len(origins), clusters=len(ids), checked_draws=800))

    frame, roster, origins = fixture('bdg2017', False)
    args = dict(dataset='bdg2017', candidate='candidate', control='control', origins=origins,
                replicates=800, seed=17031, family_size=2)
    def bad(name, changed=None, meta=None, **overrides):
        try:
            pc.paired_intervals(frame if changed is None else changed, roster if meta is None else meta,
                                **dict(args, **overrides))
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('Unexpected acceptance: '+name)
    x=frame.copy();x.loc[0,'n']+=1;bad('unpaired_counts',x)
    bad('missing_candidate_stream',frame.drop(frame.index[-1]))
    bad('duplicated_group',pd.concat([frame,frame.iloc[:1]]))
    x=frame.copy();x.loc[0,'sse']=-1;bad('negative_sse',x)
    x=frame.copy();x.loc[0,'sse']=np.inf;bad('infinite_sse',x)
    x=frame.copy();x.loc[0,'n']=0;bad('zero_count_group',x)
    x=frame.copy();x.loc[0,'n']=1489;bad('impossible_stream_count',x)
    x=frame.copy();x['n']=x.n.astype(float);bad('noninteger_counts',x)
    x=frame.copy();x.loc[0,'building_id']=100;bad('unknown_stream',x)
    bad('missing_origin',origins=['2017-04-01'])
    bad('undeclared_origin_sequence',origins=['2017-01-01','2017-04-01'])
    bad('same_models',candidate='control')
    bad('missing_control',control='absent')
    bad('zero_family_size',family_size=0)
    bad('insufficient_adjusted_tail_draws',family_size=100)
    bad('invalid_alpha',family_alpha=1)
    bad('invalid_seed',seed=-1)
    bad('duplicate_roster',meta=pd.concat([roster,roster.iloc[:1]]))

    # Retain all-missing metadata sites, suppress rather than discard empty draws.
    x=frame.loc[frame.site_id!=2]
    empty=pc.paired_intervals(x,roster,**args)
    assert empty['cluster_ids']==[0,1,2] and empty['coverage'][0]['observed_clusters']==2
    assert empty['empty_resamples']>0 and empty['intervals']==dict(rmsle_reduction=None,gain_pct=None)
    # Perfect controls: absolute difference defined, relative improvement undefined.
    x=frame.copy();x.loc[x.model=='control','sse']=0
    perfect=pc.paired_intervals(x,roster,**args)
    assert perfect['point']['gain_pct'] is None and perfect['intervals']['gain_pct'] is None
    assert perfect['intervals']['rmsle_reduction'] is not None and perfect['zero_control_resamples']==800
    return dict(status='PASS_SYNTHETIC_PAIRED_CLUSTER_AND_ADJUSTED_INTERVAL_ARITHMETIC',
                checked_at=datetime.now().astimezone().isoformat(), cases=cases,
                enumerated_three_site_draws=54, independent_stream_level_draw_replays=3200,
                rejected_cases=rejected, empty_resample_intervals_suppressed=True,
                zero_control_relative_gain_undefined=True, permutation_and_model_swap_checks=True,
                actual_reserved_files_opened=False, final_protocol_frozen=False,
                source_pins={name:hashlib.sha256((H/name).read_bytes()).hexdigest()
                             for name in ['paired_cluster_intervals_v1.py',Path(__file__).name,'calendar_policy.py']},
                limitations='Synthetic arithmetic and rejection checks; no empirical coverage study or final-model evidence.')


if __name__=='__main__':
    result=main()
    with (H/'paired_cluster_interval_checks_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))
