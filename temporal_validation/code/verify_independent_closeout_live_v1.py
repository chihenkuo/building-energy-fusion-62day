from pathlib import Path
from datetime import datetime
import json,psutil
import independent_closeout_v1 as runner
H=Path(__file__).resolve().parent
expected='30f744617118ddec3857c3414e3446b4553be08c871bd343bdde14cea222d505'
config,entries=runner.authenticate(expected)
absent=runner.missing(entries)
runner.need(bool(absent),'This audit expects current incomplete forecast inventory')
live=runner.require_live_wait(config,absent)
launch=runner.read(H/'independent_closeout_launch_v1.json')
process=psutil.Process(launch['pid'])
runner.need(process.is_running() and Path(process.cmdline()[4]).resolve()==(H/'independent_closeout_v1.py').resolve(),'Closeout process identity differs')
stdout=Path(launch['stdout']).read_text(encoding='utf8');stderr=Path(launch['stderr']).read_text(encoding='utf8')
runner.need(runner.WAIT in stdout and not stderr,'Closeout not successfully waiting')
for path in [runner.INVENTORY,runner.SCORES,runner.ENERGY]:runner.need(not path.exists(),'Premature evaluation output')
jan=runner.J/'bdg2017_01_pipeline_v2'
counts={kind:sum((jan/kind/f'meter{m}'/'completion.json').is_file() for m in range(4)) for kind in ['tree','hurdle']}
counts['foundation']=sum((jan/'foundation'/s/f/f'meter{m}'/'completion.json').is_file() for s in runner.bridge.SCENARIOS for f in ['Chronos2','TimesFM3'] for m in range(4))
cof=runner.J/'cofactor_year_forecast_inventory_verification_v1.json'
cofactor=runner.read(cof)
report=dict(status='PASS_FROZEN_CLOSEOUT_27_GUARDS_AND_REAL_LIVE_WAIT_NO_PREMATURE_SCORING',checked_at=datetime.now().astimezone().isoformat(),
            closeout_pid=process.pid,closeout_create_time=process.create_time(),closeout_commandline=process.cmdline(),
            closeout_release_sha256=expected,synthetic_checks_sha256=runner.sha(H/'independent_closeout_checks_v1.json'),
            authenticated_waiting_producers={n:dict(config['waiting_producers'][n],cpu_times=psutil.Process(config['waiting_producers'][n]['pid']).cpu_times()._asdict()) for n in live},
            missing_native_completion_or_replay_files=[e[k] for e,k in absent],january_completed_meter_jobs=counts,
            cofactor_four_origin_verification=dict(path=str(cof),sha256=runner.sha(cof),status=cofactor['status']),
            frozen_scorer_pins_unchanged=True,score_outputs_exist=False,independent_accuracy_complete=False,
            targets_read_by_this_audit=False,models_restarted=False,new_model_search_added=False,
            next='Authenticated January replay is copied to the declared binding when ready; all96 grids then pass the existing bridge before any independent target scoring.')
runner.write(H/'independent_closeout_live_verification_v1.json',report)
print(json.dumps({k:report[k] for k in ['status','closeout_pid','january_completed_meter_jobs','independent_accuracy_complete']},ensure_ascii=False))
