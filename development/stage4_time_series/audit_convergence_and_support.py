"""Completed-job audit and prior-mask-only training support; never changes a fit."""
import os
for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '1'
import datetime
from panel import HERE, CONTEXT, HORIZON, read, write, sha, need, np, pd


def run():
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    dest = HERE / 'convergence_support_audit' / stamp
    dest.mkdir(parents=True, exist_ok=False)
    records, pins = [], {}
    # Capture only atomically completed result files at this snapshot.
    result_files = sorted((HERE / 'runs/run_v2').glob('*/result.json'))
    for file in result_files:
        result = read(file)
        if result['family'] in ['Chronos2', 'TimesFM3']:
            continue
        root = file.parent
        selected = read(root / 'selected_steps.json')
        curves = [read_line for line in (root / 'selection_curve.jsonl').read_text().splitlines()
                  if (read_line := __import__('json').loads(line))]
        valid = [r for r in curves if r['phase'] == 'validation' and 'ptl/val_loss' in r]
        train = [r['train_loss'] for r in curves if r['phase'] == 'train']
        best = min(valid, key=lambda r: r['ptl/val_loss'])
        need(best['step'] == selected['steps'], 'Selected step differs from persisted curve')
        np.testing.assert_allclose(best['ptl/val_loss'], selected['best_validation_loss'], rtol=0, atol=0)
        detail = result['details']
        records.append(dict(origin=result['origin'][:10], family=result['family'], meter=result['meter'],
            selected_step=selected['steps'], final_step=selected['selection_final_step'],
            best_at_budget_cap=selected['steps'] == 200,
            first_valid_log_mse=valid[0]['ptl/val_loss'], best_valid_log_mse=best['ptl/val_loss'],
            last_valid_log_mse=valid[-1]['ptl/val_loss'],
            valid_improvement_from_first=1-best['ptl/val_loss']/valid[0]['ptl/val_loss'],
            sampled_train_standardized_mse_max=max(train),
            sampled_train_standardized_mse_median=float(np.median(train)),
            selection_training_series=detail['selection_training_series'],
            refit_training_series=detail['refit_training_series'], forecast_series=detail['forecast_series']))
        for source in [file, root/'selected_steps.json', root/'selection_curve.jsonl']:
            expected = result.get('artifact_pins', {}).get(str(source.resolve()))
            actual = sha(source)
            if expected:
                need(actual == expected, 'Changed completed-job artifact')
            pins[str(source.resolve())] = actual
    curves_df = pd.DataFrame(records)
    curves_df.to_csv(dest/'completed_neural_curves.csv', index=False)
    support = []
    for origin in ['2016-06-01', '2016-07-01', '2016-08-01']:
        root = HERE/'prepared_main'/origin
        manifest = read(root/'manifest.json')
        cat = pd.read_parquet(root/'catalog.parquet')
        mask = np.load(root/'past_mask.npy', mmap_mode='r')
        for source in [root/'manifest.json', root/'catalog.parquet', root/'past_mask.npy']:
            actual = sha(source)
            if source.name != 'manifest.json':
                need(actual == manifest['artifact_pins'][str(source.resolve())], 'Changed panel')
            pins[str(source.resolve())] = actual
        ntime = mask.shape[1]
        for row in cat.loc[cat.sequence_eligible].itertuples():
            observed = mask[row.series_index]
            cumulative = np.r_[0, np.cumsum(observed)]
            item = dict(origin=origin, series_index=row.series_index, building_id=row.building_id,
                        meter=row.meter, site_id=row.site_id, observed_context_hours=int(observed[-CONTEXT:].sum()))
            for phase, validation in [('selection', HORIZON), ('refit', 0)]:
                end = ntime-validation
                starts = np.arange(0, end-CONTEXT-HORIZON+1, 24)
                usable = ((cumulative[starts+CONTEXT]-cumulative[starts]) > 0) & (
                    (cumulative[starts+CONTEXT+HORIZON]-cumulative[starts+CONTEXT]) > 0)
                val_supported = (not validation) or (observed[end-CONTEXT:end].any() and observed[end:].any())
                item[phase+'_candidate_windows'] = len(starts)
                item[phase+'_usable_windows'] = int(usable.sum())
                item[phase+'_included'] = bool(usable.any() and val_supported)
                item[phase+'_latest_input_end'] = str(pd.Timestamp(manifest['history_start'])+
                    pd.Timedelta(hours=int(starts[-1])+CONTEXT)) if len(starts) else None
            support.append(item)
    support_df = pd.DataFrame(support)
    support_df.to_csv(dest/'eligible_stream_prior_support.csv', index=False)
    groups = support_df.groupby(['origin', 'meter', 'site_id'], as_index=False).agg(
        forecast_series=('series_index', 'size'), selection_training_series=('selection_included', 'sum'),
        refit_training_series=('refit_included', 'sum'),
        selection_candidate_windows_per_series=('selection_candidate_windows', 'first'),
        refit_candidate_windows_per_series=('refit_candidate_windows', 'first'))
    groups.to_csv(dest/'prior_support_by_site_meter.csv', index=False)
    totals = support_df.groupby(['origin', 'meter']).agg(
        forecast_series=('series_index','size'), selection_training_series=('selection_included','sum'),
        refit_training_series=('refit_included','sum'))
    for row in records:
        expected = totals.loc[(row['origin'],row['meter'])]
        for key in ['forecast_series','selection_training_series','refit_training_series']:
            need(int(expected[key]) == row[key], 'Mask replay differs from actual training series receipt')
    family_summary = curves_df.groupby(['origin','family'], as_index=False).agg(
        completed_meters=('meter','size'), best_at_budget_cap=('best_at_budget_cap','sum'),
        max_sampled_standardized_train_mse=('sampled_train_standardized_mse_max','max'))
    family_summary.to_csv(dest/'convergence_by_family.csv', index=False)
    july_june_lstm = {}
    for origin in ['2016-06-01','2016-07-01']:
        source=HERE/'scoring_v2'/f'{origin}_LSTM'/'sequence_plus_fixed_fallback_groups.csv'
        reference=source.with_name('fixed_LGB127_groups.csv')
        if not source.exists(): continue
        model=pd.read_csv(source);base=pd.read_csv(reference)
        keys=['building_id','meter','site_id']
        joined=base.merge(model,on=keys,validate='one_to_one',suffixes=('_base','_model'))
        need(len(joined)==len(base)==len(model),'Unequal scored stream coverage')
        np.testing.assert_array_equal(joined.n_base,joined.n_model)
        selected=(joined.site_id==0)&(joined.meter==0)
        strata=[]
        for name, subgroup in [('site0_electricity',joined.loc[selected]),('other_streams',joined.loc[~selected])]:
            a=float(subgroup.sse_base.sum());b=float(subgroup.sse_model.sum());n=int(subgroup.n_base.sum())
            strata.append(dict(stratum=name, rows=n, baseline_rmsle=float(np.sqrt(a/n)),
                lstm_rmsle=float(np.sqrt(b/n)), sse_change=b-a))
        july_june_lstm[origin]=strata
        for f in [source,reference]:pins[str(f.resolve())]=sha(f)
    summary=dict(status='PASS_COMPLETED_CURVE_AND_PRIOR_SUPPORT_REPLAY', snapshot=stamp,
        completed_neural_jobs=len(records), best_at_cap_jobs=int(curves_df.best_at_budget_cap.sum()),
        family_summary=family_summary.to_dict('records'),
        site0_electricity_support=groups.loc[(groups.site_id==0)&(groups.meter==0)].to_dict('records'),
        lstm_descriptive_support_strata=july_june_lstm, source_pins=pins,
        interpretation=[
            'Training losses are sampled every25steps on standardized targets; validation losses are on original log1p target scale. Do not compare their magnitudes directly.',
            'Best at200steps suggests an active budget constraint; it does not prove that longer training improves outer error.',
            'Counts replay the exact24hour-stride input/output mask eligibility, not independent statistical sample counts.',
            'Forecast-eligible series excluded from fitting still receive global-model forecasts using their own preorigin context.',
            'Site0 electricity support follows prior cleaning and long forecast windows. Descriptive error attribution cannot establish causality.',
            'Neural sequence models receive energy history absent from tabular baseline features. Architecture superiority is not isolated by this comparison.',
            'Snapshot includes only completed runs; no partial results are used to alter running configurations.'],
        new_model_fits=0, final_test_read=False)
    pins[str(__file__)]=sha(__file__)
    write(dest/'summary.json',summary)
    print(__import__('json').dumps({k:v for k,v in summary.items() if k not in ['source_pins','family_summary']},ensure_ascii=False),flush=True)
    print(str(dest),flush=True)


if __name__ == '__main__':
    run()
