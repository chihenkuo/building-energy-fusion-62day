"""Pure paired cluster bootstrap; no source readers or model selection.

This is an analysis component, not a frozen hypothesis/model roster. The caller
must bind the complete contrast family, parameters and this code before scoring.
"""
import numpy as np
import pandas as pd
from calendar_policy import window

KEYS = ['building_id', 'meter', 'site_id']


def need(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(groups, roster, *, dataset, candidate, control, origins):
    need(dataset in ('bdg2017', 'cofactor2021'), 'Unknown dataset')
    need(isinstance(candidate, str) and isinstance(control, str) and
         candidate and control and candidate != control, 'Distinct named models required')
    need(len(origins) in (1, 4) and len(set(origins)) == len(origins), 'One or four unique origins required')
    expected = ['2017-01-01'] if dataset == 'bdg2017' else ['2021-01-01']
    if len(origins) == 4:
        expected += [expected[0][:4] + x for x in ('-04-01', '-07-01', '-10-01')]
    need(list(origins) == expected, 'Use January primary or ordered four-origin secondary')
    for origin in origins:
        window(dataset, origin)
    need(list(roster) == KEYS and len(roster) > 0, 'Exact target-free stream roster required')
    need(roster.notna().all().all(), 'Missing roster key')
    need(all(roster[k].dtype.kind in 'iu' for k in KEYS), 'Integer roster keys required')
    need(not roster.duplicated(['building_id', 'meter']).any(), 'Duplicate roster stream')
    need(roster.groupby('building_id').site_id.nunique().eq(1).all(), 'Building changes site')
    cluster = 'site_id' if dataset == 'bdg2017' else 'building_id'
    ids = sorted(roster[cluster].unique().tolist())
    need(len(ids) >= 2, 'At least two metadata clusters required')
    required = KEYS + ['dataset', 'origin', 'model', 'n', 'sse']
    need(all(k in groups for k in required), 'Incomplete grouped-error schema')
    selected = groups.loc[(groups.dataset == dataset) & groups.origin.isin(origins)
                          & groups.model.isin([candidate, control]), required].copy()
    need(not selected.empty and selected.notna().all().all(), 'Missing grouped errors')
    need(all(selected[k].dtype.kind in 'iu' for k in KEYS + ['n']), 'Integer counts and keys required')
    need((selected.n > 0).all() and (selected.n <= 1488).all(), 'Invalid observed stream counts')
    need(np.isfinite(selected.sse).all() and (selected.sse >= 0).all(), 'Invalid squared errors')
    need(not selected.duplicated(['origin', 'model'] + KEYS).any(), 'Duplicate grouped error')
    allowed = pd.MultiIndex.from_frame(roster)
    need(pd.MultiIndex.from_frame(selected[KEYS]).isin(allowed).all(), 'Unknown metadata stream')
    matrices = []
    coverage = []
    for origin in origins:
        frames = []
        for model in (control, candidate):
            frame = selected.loc[(selected.origin == origin) & (selected.model == model)]
            need(not frame.empty, 'Missing model-origin errors')
            frames.append(frame.set_index(KEYS).sort_index())
        a, b = frames
        need(a.index.equals(b.index) and np.array_equal(a.n, b.n), 'Candidate/control observation populations differ')
        # Reindex on the complete metadata roster: all-missing clusters remain zero.
        counts = a.reset_index().groupby(cluster).n.sum().reindex(ids, fill_value=0)
        x = a.reset_index().groupby(cluster).sse.sum().reindex(ids, fill_value=0)
        y = b.reset_index().groupby(cluster).sse.sum().reindex(ids, fill_value=0)
        need((counts > 0).sum() >= 2, 'At least two observed clusters per origin required')
        matrices.append(np.column_stack([counts, x, y]))
        coverage.append(dict(origin=origin, metadata_clusters=len(ids),
                             observed_clusters=int((counts > 0).sum()), observed_rows=int(counts.sum())))
    return np.stack(matrices), ids, coverage


def metrics(sums):
    """Equal-origin mean of pooled RMSLE; never mean of cluster RMSLEs."""
    if (sums[:, 0] <= 0).any():
        return None
    reference = float(np.sqrt(sums[:, 1] / sums[:, 0]).mean())
    candidate = float(np.sqrt(sums[:, 2] / sums[:, 0]).mean())
    return dict(control_rmsle=reference, candidate_rmsle=candidate,
                rmsle_reduction=reference - candidate,
                gain_pct=100 * (1 - candidate / reference) if reference > 0 else None)


def paired_intervals(groups, roster, *, dataset, candidate, control, origins,
                     replicates, seed, family_size=1, family_alpha=0.05):
    need(isinstance(replicates, int) and not isinstance(replicates, bool) and replicates >= 100,
         'At least 100 explicitly specified replicates required')
    need(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0, 'Explicit nonnegative integer seed required')
    need(isinstance(family_size, int) and not isinstance(family_size, bool) and family_size >= 1,
         'Positive prespecified contrast family size required')
    need(np.isfinite(family_alpha) and 0 < family_alpha < 1, 'Invalid family alpha')
    tail = family_alpha / (2 * family_size)
    need(replicates * tail >= 10, 'Insufficient replicates for requested adjusted tails')
    matrices, ids, coverage = prepare(groups, roster, dataset=dataset, candidate=candidate,
                                     control=control, origins=origins)
    point = metrics(matrices.sum(axis=1))
    rng = np.random.default_rng(seed)
    draws = []; empty = 0; zero_reference = 0
    for _ in range(replicates):
        # The SAME cluster sample is used in both models and every origin.
        sample = rng.integers(0, len(ids), len(ids))
        result = metrics(matrices[:, sample].sum(axis=1))
        if result is None:
            empty += 1
        else:
            draws.append(result)
            zero_reference += result['gain_pct'] is None
    intervals = dict(rmsle_reduction=None, gain_pct=None)
    # Do not silently condition the interval on nonempty resamples.
    if empty == 0:
        intervals['rmsle_reduction'] = np.quantile(
            [r['rmsle_reduction'] for r in draws], [tail, 1-tail], method='linear').tolist()
        if zero_reference == 0:
            intervals['gain_pct'] = np.quantile(
                [r['gain_pct'] for r in draws], [tail, 1-tail], method='linear').tolist()
    return dict(dataset=dataset, candidate=candidate, control=control, origins=list(origins),
                scope='year_entry_primary' if len(origins) == 1 else 'four_origin_prequential_secondary',
                point=point, intervals=intervals, cluster_unit='site' if dataset == 'bdg2017' else 'building',
                cluster_ids=ids, coverage=coverage, replicates_requested=replicates,
                replicates_nonempty=len(draws), empty_resamples=empty, zero_control_resamples=zero_reference,
                seed=seed, family_size=family_size, family_alpha=family_alpha, quantile_tails=[tail, 1-tail],
                method='Paired nonparametric cluster percentile bootstrap with Bonferroni tail allocation',
                same_cluster_weights_across_origins=True,
                limitations=['Family size alone does not freeze or verify the complete contrast family.',
                             'Bootstrap coverage is approximate; tail adjustment is not an exact significance test.',
                             'Intervals condition on observed origins, weather and fitted models; no city/season or training-seed uncertainty.',
                             'All-missing clusters are retained; any empty resample suppresses intervals instead of being silently removed.'])
