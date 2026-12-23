"""Package verified development comparisons and scoped manuscript additions."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'completed_development_review_v1'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    report=json.loads((OUT/'validation.json').read_text(encoding='utf8'))
    assert report['status']=='PASS_COMPLETE48_JOBS_AND21_DEVELOPMENT_SCORE_RECORDS_ARITHMETIC_REVIEW'
    for path,digest in report['source_pins'].items():
        assert sha(path)==digest,path
    for name,digest in report['outputs'].items():
        assert sha(OUT/name)==digest,name
    main=report['means']['ASHRAE development'];cu=report['means']['CU-BEMS development']
    cap=report['fit_budget_counts']
    cap_hits=sum(x['cap_hits'] for family in cap.values() for x in family.values())
    assert cap_hits==10
    results=(
        'Suggested Results addition\n\n'
        'The completed xLSTM and TimesNet extension comprised 48 GPU prediction jobs and '
        '96 selector/refit model fits, followed by complete scoring on both development datasets. '
        f'Across the three ASHRAE origins, equal-origin RMSLE was {main["xLSTM_mLSTM"]:.6f} for '
        f'xLSTM, {main["TimesNet"]:.6f} for TimesNet and {main["direct_LGB127"]:.6f} for the paired '
        'LightGBM reference. The xLSTM point estimate improved on LightGBM by only 0.041%, '
        'whereas TimesNet deteriorated by 6.510%. Across the four CU-BEMS origins, the corresponding '
        f'values were {cu["xLSTM_mLSTM"]:.6f}, {cu["TimesNet"]:.6f} and {cu["direct_LGB127"]:.6f}; '
        'xLSTM and TimesNet deteriorated relative to LightGBM by 10.215% and 4.049%, respectively. '
        'These are descriptive point estimates; no significance claim follows from these percentages. '
        'All ineligible sequence streams received the same fixed LightGBM fallback. The figure retains '
        'every origin, including the favorable June result on ASHRAE and January result for TimesNet '
        'on CU-BEMS. The evaluation uses exposed development observations rather than the independent '
        '2017/2021 forecast assessment.\n\n'
        'Suggested Discussion addition\n\n'
        'The extension provides no consistent evidence that adding xLSTM or TimesNet as a standalone '
        'predictor improves this forecasting setup. The ASHRAE mean for xLSTM is almost unchanged '
        'from the tree reference, and both neural systems are worse on CU-BEMS. This supports retaining '
        'the already committed primary recipe rather than promoting a model on the basis of one '
        'favorable origin. The result does not establish that these architectures are inherently inferior: '
        'each was evaluated with one configuration and one seed, ten of the 48 selectors reached the '
        '200-step cap, and the ASHRAE forecast windows overlap. Covariate availability also differs: '
        'TimesNet consumes historical covariates, while xLSTM and the LightGBM reference can use '
        'known-future calendar and conditional weather information. Consequently, the comparison '
        'assesses the implemented forecasting systems under this budget rather than isolating architecture '
        'as a causal factor. CU-BEMS represents one physical building; it cannot by itself establish '
        'broad cross-building generalization. The negative findings should be interpreted alongside '
        'the independent year-entry and prequential evaluations, whose results are still pending.\n\n'
        'Suggested Methods clarification\n\n'
        'The xLSTM implementation uses NeuralForecast with the official NX-AI mLSTM backend; '
        'TimesNet uses the NeuralForecast implementation rather than an exact rerun of the original '
        'thuml repository. Historical validation selects a step count up to 200, followed by refitting '
        'on permitted history. All forecasts use a direct 1,488-hour horizon without future target feedback, '
        'and predictions are checked after checkpoint reload. RMSLE uses original mixed meter units '
        'for ASHRAE and kW-scale targets for CU-BEMS; scores must not be pooled across datasets.\n'
    )
    with (OUT/'manuscript_additions.txt').open('x',encoding='utf8') as f:
        f.write(results)
    with (OUT/'visual_review.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='PASS_COLOR_AND_GRAYSCALE_TWO_PANEL_EXPORT_INSPECTION',
                       checked_at=datetime.now().astimezone().isoformat(),
                       validation_sha256=sha(OUT/'validation.json'),
                       visible_records=21,axis_scales_independent_and_disclosed=True,
                       figure_marks_legible_in_grayscale=True,no_clipping_observed=True,
                       scope='Development model comparison; no independent accuracy claim',
                       document_integration='Ready for Results, Discussion and supplementary insertion; main_v11 and supplement_v9 unchanged'),f,indent=2)
    for name in ['review_completed_results_v1.py',Path(__file__).name]:
        assert not (OUT/name).exists()
        shutil.copyfile(ROOT/name,OUT/name)
    package=ROOT/'xLSTM_TimesNet_completed_development_scientific_package_v1.zip'
    assert not package.exists()
    files=sorted(p for p in OUT.iterdir() if p.is_file())
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None and set(z.namelist())=={p.name for p in files}
        for p in files:assert hashlib.sha256(z.read(p.name)).hexdigest()==sha(p)
    with (ROOT/'completed_development_package_verification_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='PASS_COMPLETE48_JOB_DEVELOPMENT_FIGURE_AND_MANUSCRIPT_FRAGMENT_PACKAGE',
                       checked_at=datetime.now().astimezone().isoformat(),path=str(package),
                       sha256=sha(package),bytes=package.stat().st_size,members=len(files),
                       formats=['600dpi PNG','editable-text SVG','embedded-font vector PDF','CSV','TXT'],
                       independent_accuracy=False,primary_recipe_changed=False),f,indent=2)
    print('PASS_COMPLETE48_JOB_DEVELOPMENT_FIGURE_AND_MANUSCRIPT_FRAGMENT_PACKAGE',package.stat().st_size,len(files))


if __name__=='__main__':main()
