"""Remove only the 30 trailing-weather columns from frozen aligned features.

This creates a fixed feature ablation, not a new capacity-search candidate.
No model libraries are imported and no labels are read by this module.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import numpy as np

BASE_COLUMNS = [
    "building_id", "meter", "site_id", "primary_use", "square_feet", "year_built", "floor_count",
    "air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr", "sea_level_pressure", "wind_direction", "wind_speed",
    "hour", "dow", "month", "dayofyear", "weekend", "hour_sin", "hour_cos", "year_sin", "year_cos", "hour_of_week",
    "air_temperature_missing", "cloud_coverage_missing", "dew_temperature_missing", "precip_depth_1_hr_missing",
    "sea_level_pressure_missing", "wind_direction_missing", "wind_speed_missing", "heating_degree_18", "cooling_degree_18",
    "dew_gap", "wind_sin", "wind_cos", "building_meter",
]


def context_columns():
    result = []
    for variable in ["air_temperature", "dew_temperature"]:
        result.append(f"{variable}_delta24")
        for lag in [3, 24, 72]:
            result.extend(f"{variable}_{kind}{lag}" for kind in ["lag", "mean", "range", "support"])
    result.extend(f"{kind}_degree_mean{lag}" for kind in ["heating", "cooling"] for lag in [24, 72])
    return sorted(result)


def restore_frozen_categories(frame, full_schema, *, verify_full_hashes):
    result = frame.copy()
    for column, meta in full_schema["categoricals"].items():
        if meta["index_type"] == "RangeIndex":
            index = pd.RangeIndex(meta["start"], meta["stop"], meta["step"], name=meta["index_name"])
        else:
            dtype = meta["dtype"]["name"]
            if "storage" in meta["dtype"]:
                dtype = pd.StringDtype(storage=meta["dtype"]["storage"], na_value=pd.NA if meta["dtype"]["na_value"] == "pd.NA" else np.nan)
            index = pd.Index(meta["values"], dtype=dtype, name=meta["index_name"])
        if index.tolist() != meta["values"]:
            raise ValueError("Frozen categorical vocabulary differs")
        missing = result[column].isna().to_numpy(bool)
        if not result.loc[~missing, column].isin(index).all():
            raise ValueError("Unknown decoded category")
        result[column] = pd.Categorical(result[column], categories=index, ordered=meta["ordered"])
        if not np.array_equal(result[column].isna().to_numpy(bool), missing):
            raise ValueError("Categorical restoration changed missingness")
        if verify_full_hashes:
            codes = result[column].cat.codes.to_numpy(dtype="int64")
            if hashlib.sha256(np.ascontiguousarray(codes).tobytes()).hexdigest() != meta["codes_int64_sha256"]:
                raise ValueError("Full categorical code checksum differs")
            if hashlib.sha256(np.ascontiguousarray(missing).tobytes()).hexdigest() != meta["missing_mask_sha256"]:
                raise ValueError("Full categorical missing-mask checksum differs")
    return result


def project_aligned_current(frame, full_schema):
    expected = BASE_COLUMNS + context_columns()
    if list(frame.columns) != expected or full_schema["columns"] != expected:
        raise ValueError("Unexpected source67-column definition/order")
    if len(BASE_COLUMNS) != 37 or len(context_columns()) != 30:
        raise ValueError("Feature count definition changed")
    projected = restore_frozen_categories(frame[BASE_COLUMNS], full_schema, verify_full_hashes=len(frame) == full_schema["rows"])
    for column in projected:
        if str(projected[column].dtype) != full_schema["dtypes"][column]:
            raise ValueError(f"Feature dtype differs: {column}")
    # Current aligned weather, missingness flags, calendar and categories are
    # carried forward verbatim. There is no date shift or re-imputation here.
    return projected


def read_projected(path, schema_path):
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    if schema["columns"] != BASE_COLUMNS + context_columns():
        raise ValueError("Unexpected source feature schema")
    frame = pd.read_parquet(path, columns=BASE_COLUMNS)
    if len(frame) != schema["rows"]:
        raise ValueError("Projection changed source row count")
    frame = restore_frozen_categories(frame, schema, verify_full_hashes=True)
    for column in frame:
        if str(frame[column].dtype) != schema["dtypes"][column]:
            raise ValueError("Projection changed dtype")
    return frame
