"""Collect, from files only, the development scores and recorded timings of the sixteen trainable deep families.

Reads stored score summaries, run receipts (result.json, selected_steps.json) and controller summaries of the
original experiments; opens no prediction or target array and fits nothing.  Writes family_facts.json and
family_facts_jobs.csv next to this script (overwritten on purpose: they are derived tables, not results).

    python collect_family_facts.py
"""
import csv
import json
import math
import statistics
from t24_common import (BATCHES, DATASETS, FAMILIES, HERE, RESEARCH, STAGE4, original_run_dir, read_json)

REL = lambda p: str(p).replace(str(RESEARCH), 'R').replace('\\', '/')

# Files that carry the equal-origin development mean quoted in the manuscript (Fig. 2 / Table 2).
REPORTED = {
    'base': STAGE4 / 'two_dataset_comparisons_v1' / '20261009_225342' / 'comparison.csv',
    'additional_sequence_v1': STAGE4 / 'additional_sequence_v1' / 'completed_development_review_v1' / 'validation.json',
    'tslib_expansion_v1': STAGE4 / 'tslib_expansion_v1' / 'completed_development_review_v3' / 'equal_origin_comparison.csv',
    'paper_models_v1': STAGE4 / 'paper_models_v1' / 'completed_development_review_v1' / 'all11_equal_origin_scores.csv',
    'autotimes_v1': STAGE4 / 'autotimes_v1' / 'completed_development_review_v1' / 'all9_equal_origin_scores.csv',
}
LABEL = {'main': 'ASHRAE development', 'external': 'CU-BEMS development'}


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def reported(batch, family):
    path = REPORTED[batch]
    if batch == 'base':
        r = next(x for x in rows(path) if x['method'] == family)
        return {'main': float(r['main_rmsle']), 'external': float(r['external_rmsle'])}
    if batch == 'additional_sequence_v1':
        m = read_json(path)['means']
        return {d: float(m[LABEL[d]][family]) for d in DATASETS}
    key, value = ('method', 'equal_origin_rmsle') if batch == 'tslib_expansion_v1' else ('model', 'equal_origin_rmsle')
    table = rows(path)
    return {d: float(next(x for x in table if x['dataset'] == LABEL[d] and x[key] == family)[value]) for d in DATASETS}


def per_origin(batch, dataset, family):
    """Primary per-origin scoring outputs written by the original scorers."""
    out = {}
    if dataset == 'main':
        root = STAGE4 / 'scoring_v2' if batch == 'base' else BATCHES[batch]['dir'] / 'main_scoring_v1'
        for origin in DATASETS[dataset]['origins']:
            p = root / f'{origin}_{family}' / 'summary.json'
            out[origin] = (read_json(p)['metrics']['sequence_plus_fixed_fallback']['rmsle'], REL(p))
    else:
        p = (STAGE4 / 'external_v1' / 'scoring_v1' if batch == 'base' else BATCHES[batch]['dir'] / 'external_scoring_v1') / 'per_origin_metrics.json'
        for r in read_json(p)[family]:
            out[r['origin']] = (r['rmsle_kw'], REL(p))
    assert list(out) == DATASETS[dataset]['origins'], (family, dataset, list(out))
    return out


def main():
    facts, jobs = {}, []
    for family, info in FAMILIES.items():
        batch = info['batch']
        rep = reported(batch, family)
        entry = {'paper_name': info['paper'], 'batch': batch, 'original_step_cap': info['cap'],
                 'reported_equal_origin_rmsle': rep, 'reported_source': REL(REPORTED[batch]), 'datasets': {}}
        for dataset, d in DATASETS.items():
            po = per_origin(batch, dataset, family)
            mean = statistics.fmean(v for v, _ in po.values())
            assert math.isclose(mean, rep[dataset], rel_tol=0, abs_tol=1e-9), (family, dataset, mean, rep[dataset])
            summary_path = BATCHES[batch]['summary'][dataset]
            controller = {}
            for r in read_json(summary_path)['results']:
                if r['family'] == family and r.get('dataset', dataset) == dataset and r['origin'] in d['origins']:
                    assert r['status'] == 'COMPLETE'
                    controller[(r['origin'], r['meter'])] = r['seconds']
            n = cap_hits = 0
            tot = dict(controller_seconds=0.0, wall_seconds=0.0, selection_seconds=0.0, refit_seconds=0.0, prediction_seconds=0.0)
            gpus = set()
            for origin in d['origins']:
                for meter in d['meters']:
                    run = original_run_dir(dataset, family, origin, meter)
                    r = read_json(run / 'result.json'); s = read_json(run / 'selected_steps.json'); x = r['details']
                    assert r['family'] == family and r['meter'] == meter and r['origin'][:10] == origin and r['final_test_read'] is False
                    row = dict(dataset=dataset, family=family, origin=origin, meter=meter,
                               controller_seconds=controller[(origin, meter)], wall_seconds=r['wall_seconds'],
                               selection_seconds=x['selection_seconds'], refit_seconds=x['refit_seconds'],
                               prediction_seconds=x['prediction_seconds'], selected_steps=s['steps'],
                               selection_final_step=s['selection_final_step'], cap_binding=s['budget_cap_binding'],
                               best_validation_loss=s['best_validation_loss'], forecast_series=x['forecast_series'],
                               parameter_count=x['parameter_count'], gpu=r.get('gpu'), result_json=REL(run / 'result.json'))
                    jobs.append(row); n += 1; cap_hits += int(s['budget_cap_binding']); gpus.add(r.get('gpu'))
                    for k in tot:
                        tot[k] += row[k]
            entry['datasets'][dataset] = {
                'per_origin_rmsle': {o: v for o, (v, _) in po.items()}, 'per_origin_source': sorted({s for _, s in po.values()}),
                'equal_origin_rmsle_recomputed_from_per_origin': mean, 'jobs': n, 'selected_step_equals_cap_jobs': cap_hits,
                'seconds_sum': tot, 'controller_summary': REL(summary_path), 'gpu': sorted(gpus),
                'runs_root': REL(BATCHES[batch]['runs'][dataset])}
        facts[family] = entry
    (HERE / 'family_facts.json').write_text(json.dumps(
        {'note': 'Generated by collect_family_facts.py from stored summaries and receipts only. Timings were recorded on a '
                 'shared RTX 3090 and are not benchmarks. controller_seconds includes interpreter start-up and imports; '
                 'wall_seconds is the in-job timer of sequence_job_v2.run.',
         'families': facts}, indent=1, ensure_ascii=False), encoding='utf-8')
    with (HERE / 'family_facts_jobs.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(jobs[0])); w.writeheader(); w.writerows(jobs)
    print('| family | paper label | ASHRAE | CU-BEMS | s/seed ASHRAE | s/seed CU-BEMS | cap-hit jobs (A/C) |')
    print('|---|---|---|---|---|---|---|')
    total = {d: 0.0 for d in DATASETS}
    for family, e in facts.items():
        a, c = e['datasets']['main'], e['datasets']['external']
        total['main'] += a['seconds_sum']['controller_seconds']; total['external'] += c['seconds_sum']['controller_seconds']
        print(f"| {family} | {e['paper_name']} | {e['reported_equal_origin_rmsle']['main']:.6f} | {e['reported_equal_origin_rmsle']['external']:.6f} | "
              f"{a['seconds_sum']['controller_seconds']:.1f} | {c['seconds_sum']['controller_seconds']:.1f} | {a['selected_step_equals_cap_jobs']}/{c['selected_step_equals_cap_jobs']} |")
    print('controller seconds per seed:', {k: round(v, 1) for k, v in total.items()}, 'sum', round(sum(total.values()), 1),
          'hours per seed', round(sum(total.values()) / 3600, 2))


if __name__ == '__main__':
    main()
