"""Exercise full-column reader on the smallest complete train/dev meter pair."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from project_features import BASE_COLUMNS, read_projected

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
here = Path(__file__).resolve().parent
prepared = here.parent / "capacity_search/prepared_v1"
manifest_path = prepared / "manifest.json"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == "07d666aabda86ab7eda1f7d13dec91d24b8731b3a1ed97841ba62dd8ab27f077"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


records = []
for role in ["train", "dev"]:
    path = prepared / f"{role}_meter3_features.parquet"
    schema_path = path.with_suffix(".schema.json")
    assert digest(path) == manifest["artifacts_sha256"][path.name]
    assert digest(schema_path) == manifest["artifacts_sha256"][schema_path.name]
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    projected = read_projected(path, schema_path)
    numeric = [c for c in BASE_COLUMNS if c not in schema["categoricals"]]
    direct = pd.read_parquet(path, columns=numeric)
    pd.testing.assert_frame_equal(projected[numeric], direct, check_exact=True)
    assert set(projected.select_dtypes("category")) == set(schema["categoricals"])
    records.append({"role": role, "meter": 3, "rows": len(projected), "features": len(projected.columns),
                    "all_numeric_values_exact": True, "all_categorical_codes_and_missing_masks_hash_match": True,
                    "source_sha256": digest(path)})
    del projected, direct
result = {"status": "PASS_FULL_METER3_PROJECTION_ONLY", "partitions": records,
          "total_rows_checked": sum(r["rows"] for r in records), "full_other_meter_partitions_checked": False,
          "energy_target_rows_read": 0, "model_fits": 0,
          "performance_evidence": "None; projected control has not been trained or scored"}
(here / "full_meter3_projection_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
