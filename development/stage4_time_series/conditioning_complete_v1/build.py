"""Derive immutable origin reviews from the previously checked aggregate audit."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;TS=ROOT.parent
source=TS/'conditioning_snapshot_v3/analyse.py';original=source.read_text(encoding='utf8')
origins=['2016-06-01','2016-07-01','2016-08-01'];records=[]
for origin in origins:
    text=original
    replacements=[
        ('Partial, read-only June factorial review from completed aggregate scores.', 'Read-only single-origin factorial review within the completed three-origin study.'),
        ('this is not a fresh prediction-to-label audit or complete three-origin result.', 'this individual file is not a fresh prediction-to-label audit or the combined three-origin result.'),
        ("ORIGIN = '2016-06-01'", f"ORIGIN = '{origin}'"),
        ("OUT = HERE / 'results'", f"OUT = HERE / '{origin}'"),
        ("'COMPLETE_JUNE_SIX_FAMILY_AGGREGATE_REPLAY'", "'COMPLETE_ONE_ORIGIN_SIX_FAMILY_AGGREGATE_REPLAY'"),
        ("'24 June arm-family scores: 18 completed new conditioning scores plus 6 native controls.'", "'24 arm-family scores for the named origin:18 conditioning scores plus6 native controls.'"),
        ("'This artifact includes June only. July is separately complete; August remains pending.'", "'This is one origin within a package whose run controller requires all216 conditioning jobs to complete.'"),
    ]
    for before,after in replacements:
        assert text.count(before)==1,before
        text=text.replace(before,after)
    path=ROOT/f'analyse_{origin}.py'
    with path.open('x',encoding='utf8') as f:f.write(text)
    records.append(dict(origin=origin,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),replacements=replacements))
with (ROOT/'derivation.json').open('x',encoding='utf8') as f:
    json.dump(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),outputs=records),f,indent=2,ensure_ascii=False)

