"""Target-free proposed evaluation calendar; not an experiment release.

This module neither opens meter files nor grants access to reserved targets.
The runner must bind a separately frozen model, preprocessing and score release.
"""
from datetime import datetime, timedelta

HORIZON = timedelta(hours=1488)
CONTEXT = timedelta(hours=672)
DATASETS = {
    "bdg2017": (2017, datetime(2016, 1, 1)),
    "cofactor2021": (2021, datetime(2018, 1, 1)),
}


def as_hour(value):
    t = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(t, datetime) or t.tzinfo is not None:
        raise ValueError("Use the dataset's existing naive source clock")
    if t.minute or t.second or t.microsecond:
        raise ValueError("Timestamp must lie on the hourly grid")
    return t


def window(dataset, origin):
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    year, history_start = DATASETS[dataset]
    t = as_hour(origin)
    allowed = [datetime(year, month, 1) for month in (1, 4, 7, 10)]
    if t not in allowed:
        raise ValueError("Origin outside proposed calendar")
    return dict(
        dataset=dataset,
        origin=t,
        end_exclusive=t + HORIZON,
        history_start=history_start,
        history_end_exclusive=t,
        context_start=t - CONTEXT,
        local_validation_start=t - HORIZON,
        evaluation_role="untouched_year_entry" if t.month == 1 else "prequential_secondary",
    )


def permits_timestamp(dataset, origin, timestamp, role):
    """Temporal membership only, never a read authorization."""
    w = window(dataset, origin)
    t = as_hour(timestamp)
    if role == "history":
        return w["history_start"] <= t < w["origin"]
    if role == "forecast_truth":
        return w["origin"] <= t < w["end_exclusive"]
    if role == "context":
        return w["context_start"] <= t < w["origin"]
    raise ValueError("Unknown temporal role")


def calibration_windows(dataset, origin):
    """Reuse current two historical offsets, without selecting a final gate."""
    w = window(dataset, origin)
    rows = []
    for days in (90, 62):
        inner = w["origin"] - timedelta(days=days)
        end = inner + HORIZON
        if end > w["origin"] or inner - CONTEXT < w["history_start"]:
            raise ValueError("Historical calibration crosses allowed boundary")
        rows.append(dict(offset_days=days, origin=inner, end_exclusive=end))
    return rows


def schedule():
    return [window(ds, datetime(year, month, 1))
            for ds, (year, _) in DATASETS.items() for month in (1, 4, 7, 10)]
