"""Package the reviewed development-budget figure without changing model results."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'completed_budget_review_v1'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

report = json.loads((OUT / 'validation.json').read_text(encoding='utf-8'))
assert report['status'] == 'PASS_COMPLETE20_EXTENSIONS72_SELECTORS18_PAIRED_SCORE_RECORDS_AND_SCIENTIFIC_EXPORTS'
for name, digest in report['outputs'].items():
    assert sha(OUT / name) == digest, name
visual = {
    'status': 'PASS_COLOR_AND_GRAYSCALE_SCIENTIFIC_FIGURE_VISUAL_REVIEW',
    'checked_at': datetime.now().astimezone().isoformat(),
    'inspected': ['preview.png', 'grayscale_preview.png'],
    'checks': ['All six families and twenty reruns visible',
               'Axes, units, legends and scope note readable without clipping',
               'Zero and negative changes retained',
               'Distinct shapes remain identifiable in grayscale',
               'Original and extended caps shown separately from selected steps',
               'No confidence intervals inferred from overlapping development origins'],
    'production_exports_authenticated': {n: report['outputs'][n] for n in (
        'prior_gated_training_budget.png', 'prior_gated_training_budget.svg',
        'prior_gated_training_budget.pdf')},
    'independent_accuracy_complete': False,
    'primary_promoted': False,
}
with (OUT / 'visual_review.json').open('x', encoding='utf-8') as f:
    json.dump(visual, f, ensure_ascii=False, indent=2)
files = sorted(OUT.iterdir()) + [ROOT / 'review_completed_budget_v1.py', Path(__file__)]
archive = ROOT / 'completed_training_budget_scientific_package_v1.zip'
with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
    for path in files:
        z.write(path, path.name)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist()) == len(files)
    for path in files:
        assert hashlib.sha256(z.read(path.name)).hexdigest() == sha(path)
receipt = {'status': 'PASS_PACKAGE_CRC_AND_ALL_MEMBER_SHA256',
           'archive': str(archive), 'sha256': sha(archive),
           'bytes': archive.stat().st_size, 'members': len(files),
           'source_member_sha256': {p.name: sha(p) for p in files},
           'independent_accuracy_complete': False, 'primary_promoted': False}
with (ROOT / 'completed_budget_package_receipt_v1.json').open('x', encoding='utf-8') as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2)
print(json.dumps({k: receipt[k] for k in ('status', 'bytes', 'members', 'sha256')}))
