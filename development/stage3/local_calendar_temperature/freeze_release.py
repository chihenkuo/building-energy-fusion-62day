"""Freeze the bounded comparator and authenticate existing data without scoring."""
import io_contract as io


def main():
    oldpath = io.RUN/'continuation_supervisor_v1/scoring_first_seed/scoring_receipt.json'
    old = io.read(io.checked(oldpath,io.SCORE_SHA))
    source = {str(p.resolve()):io.sha(p) for p in io.HERE.glob('*.py')}
    for name in ('protocol_v1.json','continue_candidate.ps1','model_checks_v1.json','pipeline_checks_v1.json'):
        p = io.HERE/name; source[str(p)] = io.sha(p)
    checks = io.read(io.HERE/'model_checks_v1.json')
    io.need(checks['status'] == 'PASS_SYNTHETIC_NUMERICAL_AND_TEMPORAL_CHECKS' and checks['real_project_model_fits'] == 0,'Numerical checks absent')
    io.verify(checks['source_sha256'])
    checks2 = io.read(io.HERE/'pipeline_checks_v1.json')
    io.need(checks2['status'] == 'PASS_SYNTHETIC_COMPLETE_PIPELINE' and checks2['real_project_model_fits'] == 0,'Pipeline checks absent')
    io.verify(checks2['source_sha256'])
    pins = {str(oldpath):io.SCORE_SHA}
    cp = io.RUN/'first_seed/completion_manifest.json'; pins[str(cp)] = old['input_sha256'][str(cp)]
    complete = io.read(io.checked(cp,pins[str(cp)]))
    prepared = []
    for entry in complete['prepared_origins']:
        p = io.child(io.RUN,entry['manifest_path']); pins[str(p)] = entry['manifest_sha256']
        m = io.read(io.checked(p,entry['manifest_sha256']))
        io.need(m['origin'] == entry['origin'] and m['complete'] and not m['mock_only'] and not m['outer_targets_stored'],'Wrong prepared manifest')
        for role in ('full_refit','score_raw'):
            for kind in ('metadata','features','target'):
                artifact = m['roles'][role][kind]
                if artifact is not None: pins[str(io.child(p.parent,artifact['path']))] = artifact['sha256']
        prepared.append({'origin':entry['origin'],'path':str(p),'sha256':entry['manifest_sha256']})
    references = []
    for p in complete['predictions']:
        if p['family'] != io.REFERENCE: continue
        path = io.child(io.RUN,p['path']); pins[str(path)] = p['sha256']
        references.append({'origin':p['origin'],'meter':p['meter'],'path':str(path),'sha256':p['sha256']})
    io.need(len(references) == 12 and {(x['origin'],x['meter']) for x in references} == {(o,m) for o in io.ORIGINS for m in range(4)},'Incomplete reference roster')
    caches = [io.RESEARCH/'data_cache'/name for name in ('train_month01_06.parquet','dev_month07_08.parquet','select_month09_10.parquet')]
    for p in caches: pins[str(p)] = old['input_sha256'][str(p)]
    metric = io.HERE.parent/'forward_validation_scoring/score_forward.py'
    io.checked(metric,io.METRIC_SHA); source[str(metric)] = io.METRIC_SHA
    io.verify(pins); io.verify(source)
    io.dump(io.HERE/'release_v1.json',{'status':'FROZEN_LOCAL_CALENDAR_TEMPERATURE_RELEASE',
        'origins':list(io.ORIGINS),'arms':list(io.ARMS),'primary':'local_temperature',
        'source_sha256':source,'input_sha256':pins,'prepared':prepared,'references':references,
        'original_scoring_path':str(oldpath),'scoring_caches':[str(p) for p in caches],
        'expected_system_fits':6,'expected_prediction_files':6,'outer_scoring_after_all_predictions':True,
        'final_test_authorized':False,'real_project_model_fits_at_freeze':0,
        'numerical_checks':len(checks['checks']),'pipeline_checks':checks2['checks']})
    print(io.sha(io.HERE/'release_v1.json'))


if __name__ == '__main__': main()
