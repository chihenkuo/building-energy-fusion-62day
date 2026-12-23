from common import *
need(not (HERE/'release_v2.json').exists(),'Existing release')
p=read(HERE/'release_v1.json')
p['supervision_repair']={'failure':'psutil absent from isolated stage2 environment; original controller failed at import before waiting or creating any fit output.',
    'change':'Native PowerShell process identity/wait; unchanged Python estimator, origin runner, scorer, rows and parameters.',
    'old_release_sha256':sha(HERE/'release_v1.json'),'old_run_created':(HERE/'runs/run_v1').exists(),
    'wall_limits':'Each unchanged estimator head retains5400second wall limit; PowerShell supervisor has no additional origin-level timeout.'}
need(not p['supervision_repair']['old_run_created'],'Unexpected previous fits')
p.pop('origin_wall_seconds')
for f in [HERE/'release_v1.json',HERE/'continue_replication_v2.ps1',Path(__file__)]:p['source_pins'][str(f.resolve())]=sha(f)
write(HERE/'release_v2.json',p);print(sha(HERE/'release_v2.json'),flush=True)
