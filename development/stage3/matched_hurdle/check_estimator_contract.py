"""No-fit checks for target leakage guards and log-loss prediction semantics."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import estimator as e


class ContractChecks(unittest.TestCase):
    def test_bayes_log_prediction(self):
        # 75% zero, 25% load 3: optimal squared-log prediction is E[log1p(Y)].
        logs = np.log1p([0., 0., 0., 3.])
        pred = float(e.combine([.25], [np.log(4)])[0])
        self.assertAlmostEqual(pred, logs.mean(), places=7)
        self.assertLess(np.mean((logs-pred)**2), np.mean((logs-np.log1p(.75))**2))
        np.testing.assert_array_equal(e.combine([0., 1., .5], [4., 2., -1.]), [0., 2., 0.])

    def test_invalid_probabilities_rejected(self):
        for p in ([float('nan')], [-.01], [1.01]):
            with self.assertRaises(ValueError): e.combine(p, [1.])

    def test_head_label_definitions(self):
        frame = pd.DataFrame({'row': [10, 11, 12]})
        x, y = e.subset_for_head(frame, [0., .1, 2.], 'positive_log')
        self.assertEqual(x.row.tolist(), [11, 12])
        np.testing.assert_array_equal(y, [.1, 2.])
        _, labels = e.subset_for_head(frame, [0., .1, 2.], 'occurrence')
        np.testing.assert_array_equal(labels, [0, 1, 1])

    def test_outer_target_rejected_before_model_io(self):
        frame = pd.DataFrame(np.zeros((2, 67)), columns=['x'+str(i) for i in range(67)])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'must_not_exist'
            with self.assertRaisesRegex(ValueError, 'must not receive outer labels'):
                e.fit_head(head='occurrence', phase='refit', train_features=frame,
                    train_log_target=[0., 1.], predict_features=frame, destination=out,
                    inner_es_log_target=[0., 1.], fixed_rounds=1)
            self.assertFalse(out.exists())

    def test_selector_refuses_fixed_rounds(self):
        frame = pd.DataFrame(np.zeros((2, 67)), columns=['x'+str(i) for i in range(67)])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/'must_not_exist'
            with self.assertRaisesRegex(ValueError, 'Selector needs prior ES targets only'):
                e.fit_head(head='occurrence', phase='selector', train_features=frame,
                    train_log_target=[0., 1.], predict_features=frame, destination=out,
                    inner_es_log_target=[0., 1.], fixed_rounds=1)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractChecks))
    print(json.dumps({'status':'PASS_NO_FIT_CONTRACT_CHECKS' if result.wasSuccessful() else 'FAIL',
                      'tests':result.testsRun, 'model_fits':0, 'project_targets_read':False,
                      'real_backend_fit_validated':False}))
    raise SystemExit(0 if result.wasSuccessful() else 1)
