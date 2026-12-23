"""Post-hoc error accounting of the OLD sampled hurdle's saved July predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'experiments/hurdle_v1'
PINS = {'dev_predictions.parquet':'291e2e73de812c0fd9bc26ad8765ea154ce5f3659b380e4a4998ef3f76d3152e',
        'dev_components.parquet':'434d84180d84b4d2f2592f2dc2d18d9332857682e6fd1eda56fde0989fa3496f',
        'manifest.json':'057f031af8a40aba79fe2efcc575c5d9bce4dac505eb1f3b6dd352015ae0375d'}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for name,value in PINS.items(): assert sha(INPUT/name)==value
    frame = pd.read_parquet(INPUT/'dev_predictions.parquet')
    heads = pd.read_parquet(INPUT/'dev_components.parquet')
    assert frame.original_row_id.is_unique and heads.original_row_id.is_unique
    np.testing.assert_array_equal(frame.original_row_id,heads.original_row_id)
    assert frame.timestamp.ge('2016-07-01').all() and frame.timestamp.lt('2016-09-01').all()
    y = frame.target_log.to_numpy(dtype='float64')
    saved = frame.hurdle_lgb_clean.to_numpy(dtype='float64')
    p = heads.probability_positive.to_numpy(dtype='float64')
    s = np.maximum(heads.conditional_positive_prediction_log.to_numpy(dtype='float64'),0)
    assert np.isfinite(y).all() and np.isfinite(p).all() and np.isfinite(s).all()
    assert (y>=0).all() and ((p>=0)&(p<=1)).all()
    a = (y>0).astype('float64')
    reconstructed = p*s
    diff = reconstructed-saved
    assert np.max(np.abs(diff)) <= 5e-6
    occurrence = (p-a)*s
    amount = a*(s-y)
    residual = reconstructed-y
    np.testing.assert_allclose(occurrence+amount,residual,rtol=1e-12,atol=1e-12)
    probability_bin = np.minimum(np.floor(p*10).astype('int8'),9)
    severity_bin = np.searchsorted([2.,4.,6.,8.],s,side='right')
    stats = pd.DataFrame({'meter':frame.meter.to_numpy(), 'probability_bin':probability_bin,
        'severity_bin':severity_bin,'rows':1,'positive_rows':a.astype('int64'), 'zero_rows':(1-a).astype('int64'),
        'probability_sum':p, 'positive_log_estimate_sum':s,
        'occurrence_squared_term':occurrence**2,'positive_amount_squared_term':amount**2,
        'signed_interaction_term':2*occurrence*amount,'reconstructed_sse':residual**2,
        'saved_model_sse':(saved-y)**2,'zero_sse':(1-a)*residual**2,
        'occurrence_signed_error_sum':occurrence,'amount_signed_error_sum':amount})
    sums = [x for x in stats if x not in ('meter','probability_bin','severity_bin')]
    cells = stats.groupby(['meter','probability_bin','severity_bin'],observed=True)[sums].sum().reset_index()
    meters = stats.groupby('meter',observed=True)[sums].sum().reset_index()
    totals = stats[sums].sum().to_dict()
    for table in (cells,meters):
        np.testing.assert_allclose(table.occurrence_squared_term+table.positive_amount_squared_term+table.signed_interaction_term,
                                   table.reconstructed_sse,rtol=1e-12,atol=1e-6)
        assert int(table.rows.sum())==len(frame)
        assert abs(table.reconstructed_sse.sum()-totals['reconstructed_sse']) < 1e-6
        table['mean_probability'] = table.probability_sum/table.rows
        table['observed_positive_fraction'] = table.positive_rows/table.rows
        table['rmsle'] = np.sqrt(table.reconstructed_sse/table.rows)
        table['fraction_of_total_sse'] = table.reconstructed_sse/totals['reconstructed_sse']
    rounding_bound = float(np.sum(np.abs(diff)*(2*np.abs(saved-y)+np.abs(diff))))
    assert abs(totals['reconstructed_sse']-totals['saved_model_sse']) <= rounding_bound+1e-6
    for name,value in PINS.items(): assert sha(INPUT/name)==value
    dest = ROOT/'stage3/old_hurdle_risk_terms_v1'; dest.mkdir(exist_ok=False)
    cells.to_csv(dest/'probability_severity_cells.csv',index=False)
    meters.to_csv(dest/'by_meter.csv',index=False)
    fractions = {k:totals[k]/totals['reconstructed_sse'] for k in
        ('occurrence_squared_term','positive_amount_squared_term','signed_interaction_term')}
    result = {'status':'PASS_SAVED_COMPONENT_RISK_ACCOUNTING', 'model':'OLD hurdle_lgb_clean',
        'source_sha256':PINS,'script_sha256':sha(__file__),'rows':len(frame),'totals':totals,
        'fractions_of_total_sse':fractions, 'saved_model_rmsle':float(np.sqrt(totals['saved_model_sse']/len(frame))),
        'reconstructed_rmsle':float(np.sqrt(totals['reconstructed_sse']/len(frame))),
        'maximum_log_prediction_reconstruction_difference':float(np.max(np.abs(diff))),
        'sse_rounding_difference_bound':rounding_bound,
        'identity':'(p*s-z)^2 = ((p-A)*s)^2 + (A*(s-z))^2 + 2*(p-A)*s*A*(s-z), with A=I(z>0), s=max(saved positive-log head,0)',
        'joint_bins':{'probability':'10 equal-width bins, final includes 1','predicted_positive_log':[0,2,4,6,8,'infinity'],
                      'meter':'Separate 0,1,2,3; observed cells only'},
        'top_cells':cells.sort_values('reconstructed_sse',ascending=False).head(10).to_dict('records'),
        'limits':['Exact empirical signed error accounting, not causal attribution or pure calibration error.',
                  'Occurrence squared term is magnitude-weighted Brier and includes irreducible outcome variation.',
                  'Interaction is signed and may offset or amplify either component; fractions need not lie in [0,1].',
                  'Old pooled sampled model with outer-development early stopping; not the new aligned full-data hurdle.',
                  'Bins were specified for this post-hoc descriptive analysis; no thresholds, calibration, weights or models were fitted.',
                  'Native meter units differ. Log-severity bins do not define common physical energy across meter types.',
                  'Saved heads are float32; reconstruction differences from the saved product are explicitly bounded.',
                  'Concentration of error on zeros does not prove a reducible error or a realizable gain.'],
        'new_model_fits':0,'new_period_labels_read':False}
    (dest/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:result[k] for k in ('status','rows','fractions_of_total_sse','saved_model_rmsle','reconstructed_rmsle',
        'maximum_log_prediction_reconstruction_difference')}))
    print(meters[['meter','occurrence_squared_term','positive_amount_squared_term','signed_interaction_term','reconstructed_sse']].to_json(orient='records'))


if __name__=='__main__': main()
