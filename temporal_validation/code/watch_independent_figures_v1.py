"""Wait for the identified closeout process, then render authenticated results."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import time
import psutil
import plot_independent_closeout_v1 as plots

H=Path(__file__).resolve().parent
def event(state,**details):
    print(json.dumps({'time':datetime.now().astimezone().isoformat(),'state':state,**details}),flush=True)

def run(receipt_path):
    receipt=plots.read(receipt_path)
    for path,digest in receipt['implementation_pins'].items():
        plots.need(plots.sha(path)==digest,'Figure implementation changed')
    checks=plots.read(receipt['synthetic_checks_path'])
    plots.need(checks['status']=='PASS_SYNTHETIC_THREE_FIGURE_RENDERER_AND_COMPLETE_OUTPUT_CONTRACT_GUARDS','Missing synthetic checks')
    plots.need(checks['implementation_sha256']==plots.sha(plots.__file__),'Checks belong to another renderer')
    output=H/'final_independent_scientific_figures_v1'
    plots.need(not output.exists(),'Preserve existing or partial figure output')
    started=time.monotonic();announced=False
    while True:
        loaded=plots.load_real()
        if loaded is not None:break
        try:process=psutil.Process(receipt['closeout_pid'])
        except psutil.NoSuchProcess:raise RuntimeError('Closeout process stopped before complete results; no automatic restart')
        plots.need(abs(process.create_time()-receipt['closeout_created'])<1e-3 and process.is_running(),'Closeout process identity changed')
        plots.need(time.monotonic()-started<86400,'Figure observation window expired; no producer restart')
        if not announced:
            event('WAIT_IDENTIFIED_CLOSEOUT_BEFORE_REAL_FIGURES',closeout_pid=process.pid,real_results_plotted=False)
            announced=True
        time.sleep(20)
    for path,digest in receipt['implementation_pins'].items():
        plots.need(plots.sha(path)==digest,'Figure implementation changed while waiting')
    release,score,energy,pins=loaded
    event('COMPLETE_CLOSEOUT_AUTHENTICATED_START_THREE_FIGURES')
    result=plots.render(release,score,energy,output,source_pins=pins)
    completion={'status':result['status'],'completed_at':datetime.now().astimezone().isoformat(),
        'manifest_path':str(output/'manifest.json'),'manifest_sha256':plots.sha(output/'manifest.json'),
        'real_result_visual_qa_complete':False,'model_selection':False,'new_target_access':False}
    with (H/'independent_figures_generation_completion_v1.json').open('x',encoding='utf-8') as f:
        json.dump(completion,f,ensure_ascii=False,indent=2)
    event(result['status'],real_result_visual_qa_complete=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    try:run(args.receipt)
    except Exception as exc:
        event('TERMINAL_FIGURE_WATCH_FAILURE_NO_RESTART',error_type=type(exc).__name__,message=str(exc));raise
