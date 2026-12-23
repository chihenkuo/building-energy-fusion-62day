"""Prior-validation-only eligibility. Never import an outer score loader."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from panel import *
from sequence_models_v2 import FAMILIES

def select_jobs():
    summary=read(HERE/'summary_v2.json')
    need(summary['status']=='COMPLETE_SEQUENCE_PREDICTIONS' and summary['completed_jobs']==96,'Baseline roster incomplete')
    originals={(j['origin'],j['family'],j['meter']):j for j in summary['results']}
    jobs=[];roster=[];pins={str((HERE/'summary_v2.json').resolve()):sha(HERE/'summary_v2.json')}
    for origin in ['2016-07-01','2016-06-01','2016-08-01']:
        for family in FAMILIES[:6]:
            for meter in range(4):
                root=HERE/'runs/run_v2'/f'{origin}_{family}_meter{meter}';path=root/'result.json'
                need(sha(path)==originals[origin,family,meter]['result_sha256'],'Changed original receipt')
                receipt=read(path);verify(receipt['artifact_pins'])
                need(not receipt['outer_target_values_read'],'Wrong original target boundary')
                choice=read(root/'selected_steps.json')
                curve=[json.loads(x) for x in (root/'selection_curve.jsonl').read_text().splitlines()]
                valid=[x for x in curve if x['phase']=='validation' and 'ptl/val_loss' in x]
                need(valid and all(np.isfinite(x['ptl/val_loss']) for x in valid),'Invalid prior validation')
                best=min(valid,key=lambda x:x['ptl/val_loss']);last=max(x['step'] for x in curve)
                need(choice['selection_final_step']==last and choice['steps']==best['step'] and 0<last<=200,'Selector replay mismatch')
                selected=last==200
                job={'origin':origin,'family':family,'meter':meter}
                if selected:jobs.append(job)
                roster.append({**job,'extend':selected,'original_path':str(root),'selected_steps':choice['steps'],
                    'final_step':last,'best_at_cap':choice['steps']==200})
                for p in [path,root/'selected_steps.json',root/'selection_curve.jsonl']:pins[str(p.resolve())]=sha(p)
    need(len(roster)==72,'Wrong neural roster')
    return {'jobs':jobs,'all72':roster,'source_pins':pins,'outer_scores_used_for_gate':False,
        'rule':'Extend iff prior-validation selector final executed step equals200; includes best-before-cap cases.',
        'scope':'Main3developmentorigins only; no outer-error gate, no external replication or final test in this stage.'}
