"""Small hand-labelled metadata oracle; no model backends or project labels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eligibility import META, validation_mask

def metadata(rows):
    frame = pd.DataFrame(rows, columns=META)
    frame['timestamp'] = pd.to_datetime(frame.timestamp)
    return frame

fit = metadata([(1, 200, 0, 2, '2016-05-01'), (2, 300, 0, 3, '2016-05-02')])
es = metadata([(3, 200, 0, 2, '2016-05-10'), (4, 0, 0, 0, '2016-05-10'),
               (5, 0, 0, 0, '2016-05-25'), (6, 1099, 0, 12, '2016-05-25'),
               (7, 400, 0, 4, '2016-05-25'), (8, 300, 0, 3, '2016-05-25')])
checks = {}
np.testing.assert_array_equal(validation_mask(fit, es, '2016-06-01', 'clean_validation'), [1, 0, 1, 0, 1, 1])
np.testing.assert_array_equal(validation_mask(fit, es, '2016-06-01', 'clean_seen_validation'), [1, 0, 0, 0, 0, 1])
checks['independent_hand_labelled_masks'] = True
order = np.array([5, 3, 1, 4, 0, 2])
for arm in ('clean_validation', 'clean_seen_validation'):
    result = validation_mask(fit, es.iloc[order], '2016-06-01', arm)
    np.testing.assert_array_equal(result, validation_mask(fit, es, '2016-06-01', arm)[order])
checks['row_permutation_equivariance'] = True

def rejects(name, a, b, origin='2016-06-01', arm='clean_validation'):
    try:
        validation_mask(a, b, origin, arm)
    except ValueError:
        checks[name] = True
    else:
        raise AssertionError(name)

rejects('target_columns_forbidden', fit, es.assign(target=1))
future = es.copy(); future.loc[0, 'timestamp'] = pd.Timestamp('2016-06-01')
rejects('future_validation_forbidden', fit, future)
overlap = es.copy(); overlap.loc[0, 'original_row_id'] = 1
rejects('overlapping_ids_forbidden', fit, overlap)
rejects('sealed_origin_forbidden', fit, es, origin='2016-11-01')
rejects('unsupported_meter_forbidden', fit, es.assign(meter=1))
rejects('empty_eligible_subset_stops', fit, es.iloc[[1, 2, 3, 4]], arm='clean_seen_validation')
with Path(__file__).with_name('eligibility_checks_v1.json').open('x', encoding='utf8') as f:
    json.dump(dict(status='PASS_SYNTHETIC_ELIGIBILITY_CONTRACT', checks=checks,
        project_target_reads=0, model_fits=0), f, indent=2)
print(json.dumps(checks))
