"""Inspect real frozen parquet batches, without fitting or decoding targets."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from project_features import BASE_COLUMNS, context_columns, project_aligned_current, restore_frozen_categories

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
here = Path(__file__).resolve().parent
prepared = here.parent / "capacity_search/prepared_v1"
manifest_path = prepared / "manifest.json"
expected_manifest = "07d666aabda86ab7eda1f7d13dec91d24b8731b3a1ed97841ba62dd8ab27f077"
assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == expected_manifest
records = []
for meter in range(4):
    for role in ["train", "dev"]:
        stem = f"{role}_meter{meter}_features"
        schema_path = prepared / f"{stem}.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        source = prepared / f"{stem}.parquet"
        file = pq.ParquetFile(source)
        assert file.metadata.num_rows == schema["rows"]
        sample = next(file.iter_batches(batch_size=1024)).to_pandas()
        projected = project_aligned_current(sample, schema)
        # Independently exercise parquet column projection, including dictionary
        # category preservation; no recomputation of numeric weather features.
        direct = next(pq.ParquetFile(source).iter_batches(batch_size=1024, columns=BASE_COLUMNS)).to_pandas()
        direct = restore_frozen_categories(direct, schema, verify_full_hashes=False)
        pd.testing.assert_frame_equal(projected, direct, check_exact=True)
        records.append({"meter": meter, "role": role, "source_total_rows": file.metadata.num_rows,
                        "batch_rows_compared": len(projected), "all_37_columns_exact_in_batch": True,
                        "schema_sha256": hashlib.sha256(schema_path.read_bytes()).hexdigest()})
result = {"status": "PASS_REAL_BATCH_PROJECTION_ONLY_NO_MODEL_FIT", "source_manifest_sha256": expected_manifest,
          "base_feature_count": len(BASE_COLUMNS), "removed_history_columns": context_columns(), "partitions": records,
          "comparison_scope": "1024 rows per train/dev meter partition, 8192 rows total; full projected matrices not separately materialized or re-audited",
          "raw_target_rows_read": 0, "model_fits": 0,
          "numeric_categories": "Explicit frozen vocabulary/index/order restored after parquet decode; full reader additionally verifies complete categorical code/missing-mask hashes",
          "interpretation": "Fixed aligned-current-weather37 control to isolate trailing-context addition from weather timestamp alignment; not a new model mechanism."}
(here / "projection_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k not in ["partitions", "removed_history_columns"]}, indent=2))
