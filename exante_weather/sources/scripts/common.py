# -*- coding: utf-8 -*-
"""Shared constants for the T1B ex-ante weather pipeline (weather + coordinates only).

All paths are derived from this file's location, so nothing depends on the
current working directory.  Scripts are meant to be run as
    python -I -X utf8 scripts/<name>.py
(-I: isolated mode, because raw/ holds untrusted downloads).
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # .../T1B_exante_weather
SCRIPTS = ROOT / "scripts"
RAW = ROOT / "raw"
OUT = ROOT / "out"
LOGS = ROOT / "logs"

# read-only inputs outside the work folder (metadata + weather only; no meter files)
BDG2_DIR = ROOT.parents[1] / "external_candidates" / "bdg2_full"
BDG2_METADATA = BDG2_DIR / "metadata.csv"
BDG2_WEATHER = BDG2_DIR / "weather.csv"

USER_AGENT = "exante-weather-research/1.0 (python-requests)"   # generic, no personal data

GEFS_PDS = "https://noaa-gefs-pds.s3.amazonaws.com"
GEFS_RETRO = "https://noaa-gefs-retrospective.s3.amazonaws.com"
OPENMETEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Standard (non-DST) UTC offsets in hours for the time zones that occur.
STD_UTC_OFFSET = {
    "US/Pacific": -8, "US/Mountain": -7, "US/Central": -6, "US/Eastern": -5,
    "Europe/London": 0, "Europe/Dublin": 0, "Europe/Oslo": 1,
}

# Forecast origins (local midnight on these dates).
BDG2_ORIGINS = ["2017-01-01", "2017-04-01", "2017-07-01", "2017-10-01"]
DRAMMEN_ORIGINS = ["2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01", "2022-01-01"]
OSLO_ORIGINS = ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"]


def init_for_origin(origin_local: str) -> datetime:
    """FIXED RULE (do not change): the GEFS run initialised at 00 UTC on the
    calendar day before the origin date."""
    d = date.fromisoformat(origin_local) - timedelta(days=1)
    return datetime(d.year, d.month, d.day, 0, tzinfo=timezone.utc)


def origins_for_site(site: str) -> list[str]:
    if site == "Drammen":
        return DRAMMEN_ORIGINS
    if site == "Oslo":
        return OSLO_ORIGINS
    return BDG2_ORIGINS


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---- humidity -> dew point (Magnus form; Alduchov & Eskridge 1996 coefficients, over water) ----
MAGNUS_A = 17.625
MAGNUS_B = 243.04      # deg C
MAGNUS_C = 6.1094      # hPa


def es_hpa(t_c):
    """Saturation vapour pressure over liquid water [hPa], t in deg C (numpy-friendly)."""
    import numpy as np
    return MAGNUS_C * np.exp(MAGNUS_A * t_c / (MAGNUS_B + t_c))


def dewpoint_from_e(e_hpa):
    """Invert Magnus: dew point [deg C] from vapour pressure [hPa]."""
    import numpy as np
    g = np.log(e_hpa / MAGNUS_C)
    return MAGNUS_B * g / (MAGNUS_A - g)


def dewpoint_from_rh(t_c, rh_pct):
    import numpy as np
    rh = np.clip(rh_pct, 0.1, 100.0)       # RH=0 would give log(0)
    return dewpoint_from_e(es_hpa(t_c) * rh / 100.0)


def dewpoint_from_q_p(q_kgkg, p_pa):
    """Dew point from 2 m specific humidity [kg/kg] and surface pressure [Pa].
    e = q p / (0.622 + 0.378 q)."""
    import numpy as np
    q = np.maximum(q_kgkg, 1e-7)
    e_hpa = q * (p_pa / 100.0) / (0.622 + 0.378 * q)
    return dewpoint_from_e(e_hpa)
