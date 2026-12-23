"""Record the live producer identity and reviewed synthetic layout artifacts."""
from pathlib import Path
from datetime import datetime
import json
import psutil
import plot_independent_closeout_v1 as plots

H=Path(__file__).resolve().parent
OUT=H/'synthetic_independent_figure_check_v1'
checks=plots.read(OUT/'checks.json')
assert checks['implementation_sha256']==plots.sha(plots.__file__)
for name,digest in checks['outputs'].items():
    assert plots.sha(OUT/name)==digest
assert checks['check_count']==13
inspected=[OUT/f'SYNTHETIC_{name}_{suffix}.png'
    for name in ('independent_origin_rmsle','independent_h4_cluster_intervals','independent_cofactor_energy_errors')
    for suffix in ('preview','grayscale')]
review={'status':'PASS_SYNTHETIC_THREE_FIGURE_COLOR_AND_GRAYSCALE_LAYOUT_REVIEW',
    'checked_at':datetime.now().astimezone().isoformat(),
    'inspected':{str(p):plots.sha(p) for p in inspected},
    'checks':['All methods and origins visible','Labels and legends readable without clipping',
        'Negative gains and bias retained','Undefined gain and suppressed intervals distinguished',
        'Missing daily points remain gaps','Markers and line styles distinguish methods in grayscale',
        'Synthetic watermark visible on every figure'],
    'actual_independent_results_plotted':False,'real_result_visual_qa_complete':False}
with (OUT/'visual_review.json').open('x',encoding='utf-8') as f:
    json.dump(review,f,ensure_ascii=False,indent=2)
process=psutil.Process(65696)
assert process.is_running() and 'independent_closeout_v1.py' in ' '.join(process.cmdline())
receipt={'status':'PREPARED_IDENTIFIED_CLOSEOUT_FIGURE_WATCH_NO_NEW_MODELS',
    'prepared_at':datetime.now().astimezone().isoformat(),
    'closeout_pid':process.pid,'closeout_created':process.create_time(),
    'synthetic_checks_path':str(OUT/'checks.json'),
    'implementation_pins':{str(p):plots.sha(p) for p in (
        Path(plots.__file__),H/'watch_independent_figures_v1.py',OUT/'checks.json',OUT/'visual_review.json')},
    'real_results_plotted':False,'source_targets_read':False}
with (H/'independent_figure_watch_receipt_v1.json').open('x',encoding='utf-8') as f:
    json.dump(receipt,f,ensure_ascii=False,indent=2)
print(json.dumps({'status':receipt['status'],'closeout_pid':process.pid,'closeout_created':process.create_time()}))
