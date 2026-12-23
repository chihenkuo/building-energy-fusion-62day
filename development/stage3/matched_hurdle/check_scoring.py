"""Small numerical and label-boundary checks; no project target reads or fits."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import score_control as s


def fixture():
    meta = pd.DataFrame({'original_row_id':np.arange(8,dtype='int64'),
        'building_id':np.repeat(np.arange(4,dtype='int64'),2), 'meter':np.repeat(np.arange(4,dtype='int64'),2),
        'site_id':np.zeros(8,dtype='int64'), 'timestamp':pd.date_range('2016-07-01',periods=8,freq='h')})
    component = meta.copy(); component['probability_positive'] = np.tile([.25,.75],4)
    component['conditional_positive_log'] = np.log(4.)
    combined = (component.probability_positive.to_numpy()*np.log(4.)).astype('float32').astype('float64')
    return meta,component,combined


class ScoringChecks(unittest.TestCase):
    def test_components_align_by_identity(self):
        meta,comp,pred = fixture()
        p,_ = s.align_components(meta,comp.iloc[::-1],pred)
        np.testing.assert_array_equal(p,np.tile([.25,.75],4))

    def test_duplicate_ids_rejected(self):
        meta,comp,pred = fixture(); comp.loc[1,'original_row_id'] = 0
        with self.assertRaisesRegex(ValueError,'Duplicate component IDs'): s.align_components(meta,comp,pred)

    def test_changed_combined_prediction_rejected(self):
        meta,comp,pred = fixture(); pred[0] += .01
        with self.assertRaises(AssertionError): s.align_components(meta,comp,pred)

    def test_invalid_probability_rejected(self):
        meta,comp,pred = fixture(); comp.loc[0,'probability_positive'] = 1.1
        with self.assertRaisesRegex(ValueError,'Invalid component predictions'): s.align_components(meta,comp,pred)

    def test_independent_metric_oracle(self):
        meta,comp,pred = fixture(); raw = np.tile([0.,3.],4)
        result,groups,strata,occ = s.summarize(meta,raw,{'fixture':pred},comp.probability_positive.to_numpy())
        logs = np.log1p(raw.astype('float32')).astype('float64')
        expected = np.sqrt(sum((float(p)-float(y))**2 for p,y in zip(pred,logs))/8)
        self.assertAlmostEqual(result['fixture']['rmsle'],expected,places=14)
        self.assertAlmostEqual(occ['brier'],.0625,places=14)
        self.assertAlmostEqual(occ['binary_logloss'],-np.log(.75),places=14)
        self.assertEqual(len(groups['fixture']),4)
        zero,positive = [x for x in strata if x['stratum'] in ('zero','positive')]
        self.assertAlmostEqual(zero['sse']+positive['sse'],result['fixture']['squared_log_error_sum'],places=14)

    def test_incomplete_run_rejected_before_any_parquet(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); out = root/'runs/fixture'; out.mkdir(parents=True)
            completion = out/'completion.json'; completion.write_text(json.dumps({'status':'RUNNING'}),encoding='utf8')
            with patch.object(s,'HERE',root), patch.object(s.pd,'read_parquet') as reader:
                with self.assertRaisesRegex(ValueError,'Hurdle predictions incomplete'):
                    s.score(completion,s.metric.file_sha(completion),root/'scores')
                reader.assert_not_called()
            self.assertFalse((root/'scores').exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScoringChecks))
    print(json.dumps({'status':'PASS_SYNTHETIC_SCORING_CHECKS' if result.wasSuccessful() else 'FAIL',
                      'tests':result.testsRun,'real_model_fits':0,'project_targets_read':False,
                      'real_completed_hurdle_scoring_validated':False}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
