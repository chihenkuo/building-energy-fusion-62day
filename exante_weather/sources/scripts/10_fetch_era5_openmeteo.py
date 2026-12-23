# -*- coding: utf-8 -*-
"""Download ERA5 hourly history per site from the Open-Meteo Historical Weather API.

Polite by construction: strictly sequential, one request per site per decade block,
client-side pacing well below the documented free-tier limits (600/min, 5 000/h,
10 000/day).  Calls are weighted: the server reports X-RateLimit-Cost =
(days/14) * (nvars/10), i.e. 208.74 for one decade of 8 variables, so the full job
(17 sites x 1991-2022) costs ~11 400 weighted calls and CANNOT finish within one
day's free quota.  The script therefore keeps a daily budget (from its own log),
stops cleanly when it is reached, and is resumable: existing raw JSON files are
skipped, so re-running it on a later day completes the set.
Bounded retries with backoff; hard stop on a daily-limit response.

Usage:  python -I -X utf8 scripts/10_fetch_era5_openmeteo.py [--max-daily-weight 9100] [--dry-run]
"""
import argparse
import csv
import json
import sys
import time
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import requests
from common import LOGS, OPENMETEO_ARCHIVE, OUT, RAW, USER_AGENT

HOURLY = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m",
          "wind_direction_10m", "cloud_cover", "pressure_msl", "precipitation"]
BLOCKS = {"A": ("1991-01-01", "2000-12-31"), "B": ("2001-01-01", "2010-12-31"),
          "C": ("2011-01-01", "2020-12-31"), "D": ("2021-01-01", "2022-12-31")}
HOURLY_CAP = 4500.0       # self-imposed, < 5 000/h
MINUTE_CAP = 500.0        # self-imposed, < 600/min
MIN_GAP_S = 20.0

RAW_ERA5 = RAW / "era5"
RAW_CHECK = RAW / "era5_coordcheck"
LOG_CSV = LOGS / "era5_fetch_log.csv"


def est_weight(start, end, nvars=len(HOURLY)):
    """Weighted API calls as reported by the server in X-RateLimit-Cost."""
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    return max(1.0, (days / 14.0) * (nvars / 10.0))


def spent_from_log():
    """(deque of (unix_t, cost) within the last hour, total cost of the current UTC day)
    reconstructed from logs/era5_fetch_log.csv, so pacing survives restarts."""
    recent, today = deque(), 0.0
    if not LOG_CSV.exists():
        return recent, today
    now = datetime.now(timezone.utc)
    with open(LOG_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["http"] != "200":
                continue
            t = datetime.fromisoformat(r["utc"])
            c = float(r["cost_hdr"] or r["est_weight"])
            if t.date() == now.date():
                today += c
            if (now - t).total_seconds() <= 3600:
                recent.append((t.timestamp(), c))
    return recent, today


def build_plan(sites):
    """Priority order: what the checks need first, then older climatology decades."""
    # sites whose coordinate is identical to another site's reuse that site's raw files (no second request)
    alias = sites["era5_download_alias"].fillna("").astype(str)
    ok = sites[sites["lat"].notna() & (alias == "")]
    norway = ok[ok["dataset"] == "Norway"]
    bdg2 = ok[ok["dataset"] == "BDG2"]
    plan = []
    wolf = sites[sites["site"] == "Wolf"].iloc[0]
    # coordinate check only: Wolf at the as-is metadata coordinate, 2016
    plan.append(dict(site="Wolf_metadata_asis", lat=float(wolf["lat_metadata_median"]),
                     lon=float(wolf["lon_metadata_median"]), start="2016-01-01", end="2016-12-31",
                     path=RAW_CHECK / "Wolf_metadata_asis_2016-01-01_2016-12-31.json"))

    def add(df, block):
        s, e = BLOCKS[block]
        for r in df.itertuples():
            plan.append(dict(site=r.site, lat=float(r.lat), lon=float(r.lon), start=s, end=e,
                             path=RAW_ERA5 / f"{r.site}_{s}_{e}.json"))
    add(pd.concat([norway, bdg2]), "C")     # 2011-2020: needed by all checks
    add(norway, "D")                        # 2021-2022: Norway origins
    add(pd.concat([norway, bdg2]), "B")     # 2001-2010
    add(bdg2, "D")                          # 2021-2022 for BDG2 -> every site complete 2001-2022
    add(pd.concat([norway, bdg2]), "A")     # 1991-2000 (whatever the daily budget still allows)
    return plan


def log_row(row):
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-daily-weight", type=float, default=9100.0,
                    help="stop before the weighted calls logged for the current UTC day exceed this "
                         "(server limit: 10 000/day)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sites = pd.read_csv(OUT / "sites.csv")
    plan = build_plan(sites)
    todo = [p for p in plan if not p["path"].exists()]
    tot = sum(est_weight(p["start"], p["end"]) for p in todo)
    print(f"plan: {len(plan)} requests, {len(todo)} to do, est. weight {tot:.0f}", flush=True)
    if args.dry_run:
        for p in todo:
            print(f"  {p['site']:20s} {p['start']}..{p['end']}  w={est_weight(p['start'], p['end']):.0f}")
        return 0

    RAW_ERA5.mkdir(parents=True, exist_ok=True)
    RAW_CHECK.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json", "Connection": "close"}
    spent, run_weight = spent_from_log()     # (t, cost) of the last hour; today's total (UTC day)
    print(f"from log: {sum(c for _, c in spent):.0f} weighted calls in the last hour, "
          f"{run_weight:.0f} today (UTC)", flush=True)
    last_t = 0.0
    for i, p in enumerate(todo, 1):
        w = est_weight(p["start"], p["end"])
        if run_weight + w > args.max_daily_weight:
            print(f"STOP: daily budget reached ({run_weight:.0f} + {w:.0f} > {args.max_daily_weight:.0f}); "
                  f"{len(todo) - i + 1} requests left for a later day (re-run this script)", flush=True)
            return 3
        # client-side pacing
        while True:
            now = time.time()
            while spent and now - spent[0][0] > 3600:
                spent.popleft()
            h = sum(c for t, c in spent)
            mnt = sum(c for t, c in spent if now - t <= 60)
            wait = 0.0
            if h + w > HOURLY_CAP:
                wait = max(wait, spent[0][0] + 3600 - now + 1)
            if mnt + w > MINUTE_CAP:
                wait = max(wait, 61 - (now - max(t for t, c in spent)))
            wait = max(wait, MIN_GAP_S - (now - last_t))
            if wait <= 0:
                break
            time.sleep(min(wait, 60))
        params = dict(latitude=f"{p['lat']:.6f}", longitude=f"{p['lon']:.6f}",
                      start_date=p["start"], end_date=p["end"], hourly=",".join(HOURLY),
                      models="era5", timezone="GMT", cell_selection="land", wind_speed_unit="ms")
        ok = False
        for attempt in range(1, 5):
            t0 = time.time()
            status, reason, nbytes, hdr = None, "", 0, {}
            try:
                # a fresh connection per request: the pacing waits (up to an hour) outlive keep-alive sockets
                r = requests.get(OPENMETEO_ARCHIVE, params=params, headers=headers, timeout=(30, 240))
                status = r.status_code
                hdr = {k: r.headers.get(k, "") for k in ("X-RateLimit-Cost", "X-RateLimit-Limit",
                                                          "X-RateLimit-Remaining", "X-RateLimit-Window")}
                body = r.content
                nbytes = len(body)
                if status == 200:
                    js = json.loads(body)
                    n = len(js["hourly"]["time"])
                    exp = ((date.fromisoformat(p["end"]) - date.fromisoformat(p["start"])).days + 1) * 24
                    if n != exp or any(len(js["hourly"][v]) != n for v in HOURLY):
                        raise ValueError(f"unexpected length {n} != {exp}")
                    tmp = p["path"].with_suffix(".json.part")
                    tmp.write_bytes(body)
                    tmp.replace(p["path"])
                    ok = True
                    reason = (f"grid=({js.get('latitude')},{js.get('longitude')}) elev={js.get('elevation')}")
                else:
                    try:
                        reason = str(json.loads(body).get("reason", ""))[:300]
                    except Exception:
                        reason = body[:200].decode("utf-8", "replace")
            except Exception as ex:            # network / parse problems
                reason = f"{type(ex).__name__}: {ex}"[:300]
            el = time.time() - t0
            cost = float(hdr.get("X-RateLimit-Cost") or w) if status == 200 else (w if status is None else 0.0)
            spent.append((time.time(), cost if status == 200 else 0.0))
            last_t = time.time()
            if status == 200:
                run_weight += cost
            log_row(dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), site=p["site"],
                         start=p["start"], end=p["end"], attempt=attempt, http=status, bytes=nbytes,
                         seconds=round(el, 1), est_weight=round(w, 1), cost_hdr=hdr.get("X-RateLimit-Cost", ""),
                         limit_hdr=hdr.get("X-RateLimit-Limit", ""), remaining_hdr=hdr.get("X-RateLimit-Remaining", ""),
                         window_hdr=hdr.get("X-RateLimit-Window", ""), info=reason))
            print(f"[{i}/{len(todo)}] {p['site']} {p['start']}..{p['end']} try{attempt} http={status} "
                  f"{nbytes/1e6:.2f}MB {el:.0f}s cost={hdr.get('X-RateLimit-Cost','?')} "
                  f"remaining={hdr.get('X-RateLimit-Remaining','?')}/{hdr.get('X-RateLimit-Window','?')}s "
                  f"today={run_weight:.0f} {reason}", flush=True)
            if ok:
                break
            low = reason.lower()
            if status == 429 and "daily" in low:
                print("STOP: daily API limit reported by the server; not retrying today.", flush=True)
                return 4
            if status == 429 and "hourly" in low:
                if attempt >= 2:
                    print("STOP: hourly limit reported twice; giving up for now.", flush=True)
                    return 5
                time.sleep(3600 - (time.time() % 3600) + 60)   # until the next clock hour
                continue
            if status == 429:
                time.sleep(75)
                continue
            if status is not None and 400 <= status < 500:
                print("STOP: client error, not retrying.", flush=True)
                return 6
            time.sleep(30 * 2 ** (attempt - 1))
        if not ok:
            print("STOP: request failed after bounded retries; not hammering the API.", flush=True)
            return 7
    print(f"done: run weight {run_weight:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
