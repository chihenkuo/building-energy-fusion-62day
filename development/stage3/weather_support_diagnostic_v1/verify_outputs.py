"""Independent arithmetic and receipt audit of diagnostic outputs only."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE/'run_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    dest=HERE/'delivery_checks.json';assert not dest.exists()
    manifest=read(RUN/'manifest.json');frozen=read(HERE/'freeze.json')
    assert manifest['status']=='completed' and manifest['source_freeze_sha256']==sha(HERE/'freeze.json')
    for name,digest in manifest['artifacts_sha256'].items():assert sha(RUN/name)==digest
    for name,digest in frozen['source_sha256'].items():assert sha(name)==digest
    log=read(RUN/'projection_read_log.json');cfg=read(HERE/'config.json')
    assert len(log)==16
    for entry in log:
        expected=cfg['metadata_columns'] if entry['path'].endswith('_rows.parquet') else cfg['feature_columns']
        assert entry['columns']==expected
    d=pd.read_csv(RUN/'distributions.csv');s=pd.read_csv(RUN/'support_by_group.csv')
    a=pd.read_csv(RUN/'conditional_support_overall.csv');c=pd.read_csv(RUN/'row_coverage.csv')
    assert (d.n==d.n_finite+d.n_missing).all()
    np.testing.assert_allclose(d.missing_fraction,d.n_missing/d.n,equal_nan=True,rtol=1e-12,atol=1e-15)
    nonempty=d.n_finite.gt(0)
    assert (d.loc[nonempty,'minimum']<=d.loc[nonempty,'q01']).all()
    assert (d.loc[nonempty,'q01']<=d.loc[nonempty,'q99']).all()
    assert (d.loc[nonempty,'q99']<=d.loc[nonempty,'maximum']).all()
    for frame in [s,a]:
        assert (frame.dev_rows==frame.dev_missing+frame.assessable_dev_finite+frame.unassessable_dev_finite).all()
        assert (frame.minmax_outside<=frame.q01q99_outside).all()
        for tag in ['minmax','q01q99']:
            assert (frame[tag+'_outside']==frame[tag+'_below']+frame[tag+'_above']).all()
            np.testing.assert_allclose(frame[tag+'_outside_fraction_assessable'],
                frame[tag+'_outside']/frame.assessable_dev_finite.replace(0,np.nan),equal_nan=True,rtol=1e-12,atol=1e-15)
    for part,total in [('train',9543337),('dev',3460272)]:
        assert c.loc[c.split.eq(part),'n_rows'].sum()==total
        detail=d.loc[d.weight_scope.eq('prediction_rows')&d.group_scope.eq('site_meter')&d.split.eq(part)]
        assert detail.groupby('feature').n.sum().eq(total).all()
        full=d.loc[d.weight_scope.eq('prediction_rows')&d.group_scope.eq('overall_global_bounds')&d.split.eq(part)]
        assert full.n.eq(total).all()
    for row in a.itertuples():
        scope='site' if row.weight_scope=='unique_site_time_across_meters' else 'site_meter'
        z=s.loc[s.weight_scope.eq(row.weight_scope)&s.group_scope.eq(scope)&s.feature.eq(row.feature)]
        assert len(z)==row.groups
        for name in ['train_rows','dev_rows','dev_finite','dev_missing','assessable_dev_finite',
                     'unassessable_dev_finite','minmax_outside','q01q99_outside']:
            assert int(z[name].sum())==getattr(row,name)
    checks=manifest['checks']
    assert checks['energy_columns_decoded']==[] and checks['gte_columns_decoded']==[]
    assert checks['prediction_files_opened']==[] and checks['model_fits']==checks['density_model_fits']==0
    report=dict(status='PASS_OUTPUT_ARITHMETIC_AND_PROVENANCE',
        source_sha256=sha(Path(__file__)),manifest_sha256=sha(RUN/'manifest.json'),
        freeze_sha256=sha(HERE/'freeze.json'),distribution_records=len(d),support_records=len(s),
        aggregate_records=len(a),all_output_hashes_verified=True,all_counts_and_fraction_denominators_verified=True,
        exact_projection_log_verified=True,inputs_decoded='Saved diagnostic CSV/JSON only',
        target_or_prediction_data_read=False,model_fits=0)
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
