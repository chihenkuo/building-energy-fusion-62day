"""Verify sealed July outputs and exact producer identities without scoring."""
from pathlib import Path
from datetime import datetime
import json,psutil
import independent_closeout_v1 as runner

H=Path(__file__).resolve().parent
BASE=runner.J/'bdg2017_prequential_pipeline_v2'
RECIPE='2a3741d12c461812ed00f2ae916c393a3029a4179659ab69dbc0aaf97c647568'
def main():
    out=H/'july_completed_artifact_audit_v4.json';runner.need(not out.exists(),'Preserve existing audit')
    config,entries=runner.authenticate('30f744617118ddec3857c3414e3446b4553be08c871bd343bdde14cea222d505')
    absent=runner.missing(entries);runner.need(bool(absent),'Inspect final evaluation outputs instead')
    required=runner.require_live_wait(config,absent)
    verified=[]
    for path in (BASE/'2017-07-01').rglob('completion.json'):
        if path.parent.name in ('inputs','primary_roster'):continue
        receipt=runner.read(path)
        runner.need(receipt.get('accuracy_scored') is False and receipt.get('release_sha256')==RECIPE,'Unbound or scored producer output')
        pins=dict(receipt.get('artifact_pins',{}))
        pins.update(receipt.get('fit_receipt',{}).get('artifact_pins',{}))
        for item in receipt.get('forecasts',[]):pins[item['path']]=item['sha256']
        for name,digest in pins.items():runner.need(runner.sha(name)==digest,'Changed completed prediction artifact '+name)
        verified.append(dict(path=str(path),receipt_sha256=runner.sha(path),status=receipt['status'],family=receipt.get('family',receipt.get('kind')),scenario=receipt.get('scenario','both'),meter=receipt['meter'],artifact_count=len(pins),all_recorded_artifact_hashes_verified=True,forecast_values_decoded=False))
    live=[]
    for pid,iso,name in [(62024,'2026-10-10T15:41:33.100513+08:00','bdg_prequential_pipeline_v2.py'),(36588,'2026-10-10T15:42:12.439777+08:00','bdg_prequential_gpu_queue_v2.py'),(65696,'2026-10-10T17:48:43.353789+08:00','independent_closeout_v1.py'),(6504,'2026-10-10T18:22:58.946118+08:00','watch_independent_figures_v1.py')]:
        p=psutil.Process(pid);cmd=p.cmdline()
        runner.need(p.is_running() and abs(p.create_time()-datetime.fromisoformat(iso).timestamp())<0.001 and any(Path(c).name==name for c in cmd),'Wrong process identity')
        children=[]
        for child in p.children(recursive=True):
            try:children.append(dict(pid=child.pid,created=child.create_time(),commandline=child.cmdline()))
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        live.append(dict(pid=pid,created=p.create_time(),commandline=cmd,children=children))
    runner.need(not runner.SCORES.exists() and not runner.ENERGY.exists(),'Final output appeared; inspect it')
    result=dict(status='VERIFIED_JULY_COMPLETED_FORECAST_ARTIFACTS_AND_LIVE_FIXED_PRODUCERS_NO_SCORING',time=datetime.now().astimezone().isoformat(),verified_receipts=verified,live_producers=live,required_waiting_producers=required,missing_final_completion_or_replay=[e[k] for e,k in absent],target_source_files_opened=False,forecast_values_decoded=False,accuracy_scored=False,model_fits=0,primary_method_changed=False)
    runner.write(out,result)
    print(json.dumps({'status':result['status'],'verified_meter_receipts':len(verified),'missing_final_completion_or_replay':len(absent)},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
