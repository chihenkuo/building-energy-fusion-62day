from pathlib import Path
from datetime import datetime
import json,psutil
import independent_closeout_v1 as runner

H=Path(__file__).resolve().parent
need=runner.need
need(not runner.CONFIG.exists(),'Preserve frozen closeout release')
checks=runner.read(H/'independent_closeout_checks_v1.json')
need(checks['status']=='PASS_SYNTHETIC_ORCHESTRATION_ORDER_AND_JANUARY_PROOF_BINDING_GUARDS' and
     checks['check_count']==27 and checks['targets_read'] is False,'Missing orchestration guard checks')
need(runner.sha(runner.RELEASE)==runner.RELEASE_SHA and runner.sha(runner.POLICY)==runner.POLICY_SHA,'Changed immutable evaluation')
names={ 'january_gpu_handoff':36464, 'prequential_cpu':62024, 'prequential_gpu':36588 }
producers={}
for name,pid in names.items():
    process=psutil.Process(pid)
    need(process.is_running(),'Producer not live at dispatch freeze '+name)
    producers[name]=dict(pid=pid,created=process.create_time(),commandline=process.cmdline())
paths=[H/'independent_closeout_v1.py',H/'check_independent_closeout_v1.py',H/'freeze_independent_closeout_v1.py',
       H/'independent_closeout_checks_v1.json',H/'evaluation_inventory_bridge_v1.py',
       H/'evaluation_inventory_bridge_checks_v2.json',runner.RELEASE,runner.POLICY,runner.JAN_CODE]
report=dict(status='FROZEN_ORCHESTRATION_OF_EXISTING_FINAL_EVALUATION_NO_NEW_MODEL',created_at=datetime.now().astimezone().isoformat(),
            pins={str(p):runner.sha(p) for p in paths},waiting_producers=producers,poll_seconds=20,maximum_wait_seconds=86400,
            january_proof_adaptation='Authenticate original prequential replay then copy byte for byte to already-bound January verification path.',
            execution_order=['all96_forecasts_and_eight_composition_proofs','frozen_primary48_scoring_and20_contrasts','descriptive_energy48_with_original_score_replay'],
            predictions_changed=False,model_search_added=False,retries=0,
            disclosure='Interface frozen after permitted history access and partial fits, before independent scoring; not preregistration. No proxy accuracy scored by this runner.')
runner.write(runner.CONFIG,report)
print(json.dumps(dict(path=str(runner.CONFIG),sha256=runner.sha(runner.CONFIG),status=report['status']),ensure_ascii=False))
