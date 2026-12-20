"""Machine-stamped hash list of the CPU expert forecasts (tree, hurdle, TOWT) of C22, OSL and BNC. Reads no target."""
import sys, json, hashlib, datetime
from pathlib import Path
import pandas as pd
E = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


rows = []
for o in ['2017-01-01', '2017-04-01', '2017-07-01', '2017-10-01']:
    for m in range(4):
        r = json.loads((E / f'bnc/outputs_{o}/experts/meter{m}/receipt.json').read_text(encoding='utf8'))
        rows.append(dict(origin=o, meter=m, streams=r['streams'], refit_rows=r['refit_rows'], tree_rounds=r['tree_rounds'], hurdle=r['hurdle'][:44],
                         tree_s=round(r['tree_seconds']), hurdle_s=round(r['hurdle_seconds'])))
pd.DataFrame(rows).to_csv(E / 'bnc/fit_receipts_summary.csv', index=False); print(pd.DataFrame(rows).to_string())
files = sorted((E / 'bnc').glob('outputs_*/experts/meter*/*_tree_hurdle.parquet')) + sorted((E / 'oslo').glob('outputs_*/tree/*.parquet')) \
    + sorted((E / 'oslo').glob('outputs_*/hurdle/*.parquet')) + sorted((E / 'cofactor/outputs_2022-01-01/tree').glob('*.parquet')) \
    + sorted((E / 'cofactor/outputs_2022-01-01/hurdle').glob('*.parquet')) \
    + [p for c in ['BNC', 'OSL', 'C22'] for p in sorted((E.parent / 'T1C_towt/forecasts' / c).glob('*/*_W.npy'))]
h = pd.DataFrame([dict(file=p.relative_to(E.parent).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files])
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
h.to_csv(E / f'cpu_expert_hash_manifest{TAG}.csv', index=False)
stamp = dict(written_at=datetime.datetime.now().astimezone().isoformat(), files=len(h), manifest_sha256=sha(E / f'cpu_expert_hash_manifest{TAG}.csv'),
             note='Tree, hurdle and TOWT forecasts of C22, OSL and BNC. No forecast-window target has been decoded.')
(E / f'cpu_expert_hash_seal{TAG}.json').write_text(json.dumps(stamp, indent=2), encoding='utf8'); print(stamp)
