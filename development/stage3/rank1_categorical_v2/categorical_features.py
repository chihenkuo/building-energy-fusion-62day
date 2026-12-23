"""Pure faithful category identities/vocabulary; no data reads or fitted models."""
import numpy as np
import pandas as pd

CATS = ['building_id', 'site_id', 'primary_use', 'hour', 'weekday', 'weekday_hour',
        'building_weekday_hour', 'building_weekday', 'building_hour']
INTERACTIONS = ['weekday_hour', 'building_weekday_hour', 'building_weekday', 'building_hour']


def decode_categories(encoded, primary_use_values, metadata=None):
    """Invert v1 identities, then apply the pinned original string formulas exactly."""
    a = {c: encoded[c].to_numpy(dtype='int64') for c in CATS}
    for c in CATS:
        np.testing.assert_array_equal(encoded[c].to_numpy(), a[c])
    b, s, h, w = a['building_id'], a['site_id'], a['hour'], a['weekday']
    assert (b >= 0).all() and (s >= 0).all() and ((h >= 0) & (h < 24)).all() and ((w >= 0) & (w < 7)).all()
    bm = a['building_weekday_hour'] // 168
    m = bm % 4
    np.testing.assert_array_equal(bm // 4, b)
    np.testing.assert_array_equal(a['weekday_hour'], w * 24 + h)
    np.testing.assert_array_equal(a['building_weekday_hour'], bm * 168 + w * 24 + h)
    np.testing.assert_array_equal(a['building_weekday'], bm * 7 + w)
    np.testing.assert_array_equal(a['building_hour'], bm * 24 + h)
    if metadata is not None:
        np.testing.assert_array_equal(metadata.building_id.to_numpy(), b)
        np.testing.assert_array_equal(metadata.site_id.to_numpy(), s)
        np.testing.assert_array_equal(metadata.meter.to_numpy(), m)
        timestamp = pd.DatetimeIndex(metadata.timestamp)
        np.testing.assert_array_equal(timestamp.hour, h)
        np.testing.assert_array_equal(timestamp.dayofweek, w)
    code = a['primary_use']; vocabulary = list(primary_use_values)
    assert ((code >= -1) & (code < len(vocabulary))).all()
    primary = np.empty(len(encoded), dtype='object'); primary[:] = None
    known = code >= 0; primary[known] = np.asarray(vocabulary, dtype='object')[code[known]]
    out = pd.DataFrame(index=encoded.index)
    for c, value in [('building_id', b), ('site_id', s), ('hour', h), ('weekday', w)]:
        out[c] = value.astype('int32')
    out['primary_use'] = pd.Series(primary, index=encoded.index, dtype='str')
    def string(value): return pd.Series(value, index=encoded.index).astype(str)
    weekday_hour = string(w) + '-' + string(h)
    bm_prefix = string(b) + '-' + string(m) + '-'
    out['weekday_hour'] = weekday_hour
    out['building_weekday_hour'] = bm_prefix + weekday_hour
    out['building_weekday'] = bm_prefix + string(w)
    out['building_hour'] = bm_prefix + string(h)
    return out[CATS]


def fit_global_vocabulary(decoded_parts):
    """Union all training parts, then pandas category ordering; never per-meter codes."""
    unique_parts = {c: [] for c in CATS}
    count = 0
    for part in decoded_parts:
        assert list(part.columns) == CATS
        count += 1
        for c in CATS: unique_parts[c].append(part[c].dropna().drop_duplicates().reset_index(drop=True).copy())
    assert count > 0
    result = {}
    for c in CATS:
        # Per-part unique extraction reduces memory; the final category order equals
        # .astype('category') on the concatenated full training values.
        values = pd.concat(unique_parts[c], ignore_index=True)
        categories = pd.Categorical(values).categories
        result[c] = {'values': categories.tolist(), 'dtype': str(categories.dtype), 'ordered': False}
    return result


def apply_global_vocabulary(encoded, primary_use_values, vocabulary, metadata=None):
    assert list(vocabulary) == CATS
    values = decode_categories(encoded, primary_use_values, metadata)
    out = encoded.copy()
    unknown = {}
    for c in CATS:
        spec = vocabulary[c]
        categories = pd.Index(spec['values'], dtype=spec['dtype'])
        assert categories.is_unique and not categories.hasnans and spec['ordered'] is False
        codes = categories.get_indexer(values[c])
        out[c] = pd.Categorical(values[c], categories=categories, ordered=False)
        np.testing.assert_array_equal(out[c].cat.codes.to_numpy(dtype='int64'), codes)
        unknown[c] = {'unknown_nonmissing': int(((codes < 0) & values[c].notna().to_numpy()).sum()),
                      'original_missing': int(values[c].isna().sum()), 'total_encoded_missing': int((codes < 0).sum())}
    assert out.index.equals(encoded.index) and list(out.columns) == list(encoded.columns)
    numeric = [c for c in encoded if c not in CATS]
    pd.testing.assert_frame_equal(out[numeric], encoded[numeric], check_exact=True)
    return out, unknown
