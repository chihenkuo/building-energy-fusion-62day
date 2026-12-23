"""Real metadata/snapshot/preflight audit, with no native energy decoding."""
from pathlib import Path
from datetime import datetime
import io,json
import pandas as pd
import evaluation_inventory_bridge_v1 as bridge
H=Path(__file__).resolve().parent
RELEASE=H/'final_evaluation_release_v1.json'
DIGEST='5985c58da202192e3bc2a6cefe4046793000505c1d12d0135fb2eab85a0f8e97'


def run():
    need=bridge.need;need(bridge.sha(RELEASE)==DIGEST,'Changed evaluation interface')
    release=bridge.read(RELEASE);entries=bridge.validate_bindings(release)
    windows=[]
    for window in release['windows']:
        ds,origin=window['dataset'],window['origin']
        frame=pd.read_parquet(io.BytesIO(bridge.scorer.barrier.blob(window['ledger'],H)))
        ledger=bridge.validate_grid(frame,ds,origin)
        need(len(ledger)==window['expected_metadata_rows'],'Different metadata population')
        if ds=='cofactor2021':
            need(ledger.meter.eq(0).all() and set(ledger.building_id)==
                 {x['building_id'] for x in release['target_sources'][ds]['buildings']},'COFACTOR metadata/source roster differs')
        windows.append(dict(dataset=ds,origin=origin,rows=len(ledger),streams=ledger.groupby(['building_id','meter']).ngroups,
            unique_row_ids=True,complete1488hours=True,metadata_only=True))
        print('REAL_EVALUATION_METADATA_GRID',ds,origin,len(ledger),flush=True)
    artifacts={p['path']:p for m in release['models'] for p in m['artifacts']}
    for item in artifacts.values():bridge.scorer.barrier.blob(item,H)
    for name,pin in release['scoring_implementation'].items():
        raw=bridge.scorer.barrier.blob(pin,H)
        need(bridge.scorer.barrier.digest(raw)==bridge.sha(H/name),'Scoring code changed '+name)
    for item in release['metadata_recipe_snapshot_provenance']:
        need(bridge.sha(item['source_path'])==item['sha256']==bridge.sha(item['snapshot_path']),'Changed source or snapshot')
    output=H/'final_evaluation_inventory_v1'
    preflight=bridge.collect(RELEASE,release_sha256=DIGEST,output_dir=output)
    need(preflight['status'].startswith('WAIT_') and not output.exists(),'Unexpected current inventory completion; inspect before any scoring')
    report=dict(status='PASS_REAL_EIGHT_METADATA_GRIDS_SNAPSHOT_AND_SCORER_PINS_WITH_CORRECT_INCOMPLETE_INVENTORY_WAIT',
        checked_at=datetime.now().astimezone().isoformat(),release_sha256=DIGEST,windows=windows,
        metadata_rows_checked=sum(w['rows'] for w in windows),preflight=preflight,
        native_target_tokens_decoded=False,accuracy_scored=False,all96forecasts_complete=False,
        fit_parameters_changed=False,primary_method_changed=False,
        scope='Real target-free grid/snapshot validation and pending-inventory guard. Does not establish final forecasts, accuracy or untouched/pretraining-excluded data.',
        pins={str(p.resolve()):bridge.sha(p) for p in [Path(__file__),RELEASE,H/'evaluation_inventory_bridge_v1.py',H/'evaluation_inventory_bridge_checks_v2.json']})
    bridge.write(H/'real_evaluation_interface_verification_v1.json',report)
    print(report['status'],report['metadata_rows_checked'],flush=True)


if __name__=='__main__':run()
