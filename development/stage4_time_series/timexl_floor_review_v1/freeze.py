import datetime,psutil,py_compile
from pathlib import Path
import report as r
ROOT=Path(__file__).resolve().parent
checks=r.read(ROOT/'checks_v2.json');r.verify(checks['source_pins'])
assert checks['status']=='PASS_COMPLETION_BARRIER_AND_PAIRED_METRIC_FIXTURES'
paths=list(ROOT.glob('*.py'))+[ROOT/'checks_v2.json',r.TS/'fixed_history_blends_v1.py',r.TS/'analyse_fixed_history_blends_v1.py',r.TS/'panel.py',ROOT/'derivation.json']
for exp in r.EXPS.values():paths.append(exp/'release_v1.json')
for name in ['external_metrics.py','monthly_target_store.py','paired_block_bootstrap.py','energy_application_diagnostics.py','score_external.py']:
    paths.append(r.RESEARCH/'external_candidates/cu_bems'/name)
for ds in ['main','external']:
    root,release,binding,done=r.packet(ds)
    paths.extend([root/'release_v1.json',Path(release['reference_binding' if ds=='main' else 'binding'])])
for p in ROOT.glob('*.py'):py_compile.compile(str(p),doraise=True)
process=psutil.Process(46284);assert abs(process.create_time()-1791582518.4431655)<.01
r.write(ROOT/'plan.json',dict(status='FROZEN_TWO_ARCHITECTURES_TWO_NORMALIZATIONS_16_PAIRED_CONTRASTS',
    pins={str(p):r.sha(p) for p in paths},created=datetime.datetime.now().astimezone().isoformat(),
    predecessor_pid=process.pid,predecessor_created=process.create_time(),arms=r.ARMS,contrasts=r.PAIRS,
    score_cells=35,training_jobs=96,model_fits_in_source_studies=192,new_fits_for_report=0,
    uncertainty='Main paired site bootstrap, external paired7day circular block bootstrap,2000 draws; uncorrected exploratory intervals.',
    target_access='No main target decoding. Same four2019 external windows reread only after both48job studies finish and are independently scored.',
    limitations=['Adaptive development; one training seed; not full TimeXL; no final test or novelty claim.','Wall-clock measurements on shared host are descriptive, not controlled speed benchmarks.'],
    primary_promoted=False,final_test_read=False))
print('FROZEN',r.sha(ROOT/'plan.json'),flush=True)
