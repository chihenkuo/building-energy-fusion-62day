# -*- coding: utf-8 -*-
"""Print key metadata of every message in a GRIB2 file (debug helper)."""
import sys
import eccodes as ec
import numpy as np

KEYS = ["discipline", "parameterCategory", "parameterNumber", "shortName", "typeOfLevel", "level",
        "dataDate", "dataTime", "stepRange", "stepType", "forecastTime", "gridType", "Ni", "Nj",
        "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees", "longitudeOfLastGridPointInDegrees",
        "iDirectionIncrementInDegrees", "jDirectionIncrementInDegrees", "jScansPositively",
        "iScansNegatively", "packingType", "bitmapPresent", "numberOfMissing", "typeOfEnsembleForecast",
        "perturbationNumber", "productDefinitionTemplateNumber", "derivedForecast", "totalLength"]
maxn = int(sys.argv[2]) if len(sys.argv) > 2 else 3
with open(sys.argv[1], "rb") as f:
    i = 0
    while True:
        gid = ec.codes_grib_new_from_file(f)
        if gid is None:
            break
        i += 1
        if i <= maxn:
            d = {}
            for k in KEYS:
                try:
                    d[k] = ec.codes_get(gid, k)
                except Exception as ex:
                    d[k] = f"<{type(ex).__name__}>"
            v = ec.codes_get_values(gid)
            mv = ec.codes_get(gid, "missingValue")
            vv = v[v != mv]
            print(i, d)
            print("   values:", v.shape, "min", float(np.min(vv)), "max", float(np.max(vv)), "mean", float(np.mean(vv)), "n_missing", int((v == mv).sum()))
        ec.codes_release(gid)
    print("messages:", i)
