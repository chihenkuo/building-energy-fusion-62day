# -*- coding: utf-8 -*-
"""Plan and download the GEFS GRIB2 pieces needed for the ex-ante weather table.

FIXED RULE: for an origin at local midnight on date D, use the GEFS run initialised
at 00 UTC on D-1 (see common.init_for_origin).

  python -I -X utf8 scripts/20_gefs_fetch.py plan
  python -I -X utf8 scripts/20_gefs_fetch.py fetch --groups reforecast_c00_core static op2017_c00 opv12_c00 opv12_avg
  python -I -X utf8 scripts/20_gefs_fetch.py plan-dewcheck      (small extra for the dew-point method check)
  python -I -X utf8 scripts/20_gefs_fetch.py fetch --groups dewcheck

`plan` reads the wgrib2 .idx sidecars + S3 listings (anonymous HTTPS) and writes
logs/gefs_manifest.csv (what will be fetched, exact byte ranges) and
logs/gefs_size_table.csv (fetched groups AND the not-fetched optional groups).
`fetch` downloads with HTTP Range requests, at most 4 in parallel, resumable.
Nothing in raw/ is ever executed.
"""
import argparse
import csv
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
from common import (BDG2_ORIGINS, DRAMMEN_ORIGINS, GEFS_PDS, GEFS_RETRO, LOGS, OSLO_ORIGINS, RAW,
                    USER_AGENT, init_for_origin)

MAX_WORKERS = 4
RAW_GEFS = RAW / "gefs"
MANIFEST = LOGS / "gefs_manifest.csv"
MANIFEST_DEWCHECK = LOGS / "gefs_manifest_dewcheck.csv"
SIZE_TABLE = LOGS / "gefs_size_table.csv"

T2M = ("TMP", "2 m above ground")
DPT = ("DPT", "2 m above ground")
RH = ("RH", "2 m above ground")
PRES = ("PRES", "surface")
U10 = ("UGRD", "10 m above ground")
V10 = ("VGRD", "10 m above ground")
APCP = ("APCP", "surface")
TCDC = ("TCDC", "entire atmosphere")
PRMSL = ("PRMSL", "mean sea level")
HGT = ("HGT", "surface")
SOILW = ("SOILW", "0-0.1 m below ground")
LAND = ("LAND", "surface")
SPFH = ("SPFH", "2 m above ground")
OPTIONAL = [PRES, U10, V10, APCP, TCDC, PRMSL]

REFO_DATES = sorted({init_for_origin(o).strftime("%Y%m%d") for o in BDG2_ORIGINS})
OP17_DATES = [d for d in REFO_DATES if d >= "20170101"]          # bucket starts 2017-01-01
OPV12_DATES = sorted({init_for_origin(o).strftime("%Y%m%d") for o in DRAMMEN_ORIGINS + OSLO_ORIGINS})
REFO_CORE = ["tmp_2m", "spfh_2m", "pres_sfc"]
REFO_OPT = ["pres_msl", "tcdc_eatm", "apcp_sfc", "ugrd_hgt", "vgrd_hgt"]
DAYGROUPS = [("Days:1-10", "Days1-10"), ("Days:10-16", "Days10-16")]

_local = None


def session():
    global _local
    import threading
    if _local is None:
        _local = threading.local()
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _local.s = s
    return _local.s


def http_get(url, headers=None, tries=5):
    last = None
    for k in range(tries):
        try:
            r = session().get(url, headers=headers or {}, timeout=(30, 300))
            if r.status_code in (200, 206):
                return r
            if r.status_code in (403, 404):
                raise FileNotFoundError(f"{r.status_code} {url}")
            last = f"http {r.status_code}"
        except FileNotFoundError:
            raise
        except Exception as ex:
            last = f"{type(ex).__name__}: {ex}"
        time.sleep(3 * 2 ** k)
    raise RuntimeError(f"failed after {tries} tries: {url} ({last})")


def s3_list(bucket_url, prefix):
    """Return {key: size} for all keys under prefix (ListObjectsV2, paginated)."""
    out, token = {}, None
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    while True:
        url = f"{bucket_url}/?list-type=2&prefix={quote(prefix, safe='/')}"
        if token:
            url += "&continuation-token=" + quote(token, safe="")
        root = ET.fromstring(http_get(url).content)
        for c in root.findall(f"{ns}Contents"):
            out[c.find(f"{ns}Key").text] = int(c.find(f"{ns}Size").text)
        if root.find(f"{ns}IsTruncated").text != "true":
            return out
        token = root.find(f"{ns}NextContinuationToken").text


def key_url(bucket_url, key):
    return f"{bucket_url}/{quote(key, safe='/')}"


def parse_idx(text, filesize):
    rows = []
    for line in text.strip().splitlines():
        p = line.split(":")
        rows.append(dict(n=p[0], off=int(p[1]), var=p[3], lev=p[4], fc=p[5]))
    for a, b in zip(rows, rows[1:] + [None]):
        a["end"] = (b["off"] if b else filesize) - 1
        a["bytes"] = a["end"] - a["off"] + 1
    return rows


def merge_ranges(sel):
    """sel: list of idx rows sorted by offset -> merged [(start, end)] of adjacent messages."""
    rng = []
    for r in sel:
        if rng and r["off"] == rng[-1][1] + 1:
            rng[-1][1] = r["end"]
        else:
            rng.append([r["off"], r["end"]])
    return rng


def get_idx(bucket_url, key, dest_idx):
    if dest_idx.exists() and dest_idx.stat().st_size > 0:
        return dest_idx.read_text(encoding="ascii", errors="replace")
    r = http_get(key_url(bucket_url, key + ".idx"))
    dest_idx.parent.mkdir(parents=True, exist_ok=True)
    dest_idx.write_bytes(r.content)
    return r.content.decode("ascii", "replace")


def subset_item(group, source, bucket_url, key, sizes, wanted, dest, init, member, product, lead,
                opt_acc=None, first_only=False):
    """Build a manifest row for selected messages of one remote GRIB2 file."""
    idx_dest = dest.with_name(Path(key).name + ".idx")
    rows = parse_idx(get_idx(bucket_url, key, idx_dest), sizes[key])
    sel = [r for r in rows if (r["var"], r["lev"]) in wanted]
    if first_only:
        sel = sel[:1]
    found = {(r["var"], r["lev"]) for r in sel}
    if opt_acc is not None:                      # size of the optional messages we do NOT fetch
        opt_acc.append(sum(r["bytes"] for r in rows if (r["var"], r["lev"]) in OPTIONAL
                           and (r["var"], r["lev"]) not in wanted))
    rng = merge_ranges(sel)
    return dict(group=group, source=source, init=init, member=member, product=product, lead=lead,
                url=key_url(bucket_url, key), dest=str(dest.relative_to(RAW)).replace("\\", "/"),
                n_msgs=len(sel), vars=";".join(f"{r['var']}|{r['lev']}|{r['fc']}" for r in sel),
                ranges=";".join(f"{a}-{b}" for a, b in rng), bytes=sum(b - a + 1 for a, b in rng),
                missing=";".join(sorted(f"{v}|{l}" for v, l in set(wanted) - found)))


def build_plan():
    items, table, tasks = [], [], []
    pool = ThreadPoolExecutor(MAX_WORKERS)

    # ---------- reforecast v12 (whole per-variable files, control member) ----------
    refo_sizes = {}
    for d in REFO_DATES:
        for m in ["c00", "p01", "p02", "p03", "p04"]:
            refo_sizes.update(s3_list(GEFS_RETRO, f"GEFSv12/reforecast/{d[:4]}/{d}00/{m}/"))
    for d in REFO_DATES:
        for dg, dgl in DAYGROUPS:
            for v in REFO_CORE:
                key = f"GEFSv12/reforecast/{d[:4]}/{d}00/c00/{dg}/{v}_{d}00_c00.grib2"
                dest = RAW_GEFS / "reforecast_v12" / f"{d}00" / "c00" / dgl / Path(key).name
                txt = get_idx(GEFS_RETRO, key, dest.with_name(dest.name + ".idx"))
                n = len(txt.strip().splitlines())
                items.append(dict(group="reforecast_c00_core", source="reforecast_v12", init=d + "00",
                                  member="c00", product=dg, lead="", url=key_url(GEFS_RETRO, key),
                                  dest=str(dest.relative_to(RAW)).replace("\\", "/"), n_msgs=n, vars=v,
                                  ranges=f"0-{refo_sizes[key] - 1}", bytes=refo_sizes[key], missing=""))
    # not fetched: size only
    def refo_bytes(members, vars_):
        return sum(refo_sizes[f"GEFSv12/reforecast/{d[:4]}/{d}00/{m}/{dg}/{v}_{d}00_{m}.grib2"]
                   for d in REFO_DATES for m in members for dg, _ in DAYGROUPS for v in vars_)
    table.append(dict(group="reforecast_c00_optional (NOT fetched)", fetched="no",
                      what="pres_msl,tcdc_eatm,apcp_sfc,ugrd_hgt,vgrd_hgt whole files (u/v files also hold 100 m)",
                      bytes=refo_bytes(["c00"], REFO_OPT)))
    table.append(dict(group="reforecast_p01-p04_core (NOT fetched; needed for a 5-member mean)", fetched="no",
                      what="tmp_2m,spfh_2m,pres_sfc for p01..p04", bytes=refo_bytes(["p01", "p02", "p03", "p04"], REFO_CORE)))

    # ---------- static fields (orography, land proxies) ----------
    d0 = REFO_DATES[0]
    for dg, dgl in DAYGROUPS:
        for v, w in [("hgt_sfc", HGT), ("soilw_bgrnd", SOILW)]:
            key = f"GEFSv12/reforecast/{d0[:4]}/{d0}00/c00/{dg}/{v}_{d0}00_c00.grib2"
            dest = RAW_GEFS / "static" / f"reforecast_v12_{dgl}_{v}_first.grib2"
            tasks.append(pool.submit(subset_item, "static", "reforecast_v12", GEFS_RETRO, key, refo_sizes,
                                     [w], dest, d0 + "00", "c00", dg, "", None, True))
    s17 = s3_list(GEFS_PDS, f"gefs.{OP17_DATES[0]}/00/gec00.t00z.pgrb2af000")
    tasks.append(pool.submit(subset_item, "static", "operational", GEFS_PDS,
                             f"gefs.{OP17_DATES[0]}/00/gec00.t00z.pgrb2af000", s17, [HGT, SOILW],
                             RAW_GEFS / "static" / "op2017_1p00_hgt_soilw_f000.grib2",
                             OP17_DATES[0] + "00", "c00", "pgrb2a", 0))
    dv = OPV12_DATES[0]
    for prod, fn, w, name in [("pgrb2sp25", "gec00.t00z.pgrb2s.0p25.f000", [HGT, SOILW], "opv12_0p25_hgt_soilw_f000"),
                              ("pgrb2ap5", "gec00.t00z.pgrb2a.0p50.f000", [HGT, SOILW], "opv12_0p50_hgt_soilw_f000"),
                              ("pgrb2bp5", "gec00.t00z.pgrb2b.0p50.f000", [LAND], "opv12_0p50_land_f000")]:
        key = f"gefs.{dv}/00/atmos/{prod}/{fn}"
        sz = s3_list(GEFS_PDS, key)
        tasks.append(pool.submit(subset_item, "static", "operational", GEFS_PDS, key, sz, w,
                                 RAW_GEFS / "static" / f"{name}.grib2", dv + "00", "c00", prod, 0))

    # ---------- operational 2017 (GEFS v11, 1.0 deg pgrb2a, 6-hourly to 384 h) ----------
    for d in OP17_DATES:
        sz = s3_list(GEFS_PDS, f"gefs.{d}/00/gec00.t00z.pgrb2af")
        for lead in range(0, 385, 6):
            key = f"gefs.{d}/00/gec00.t00z.pgrb2af{lead:03d}"
            if key not in sz and f"gefs.{d}/00/gec00.t00z.pgrb2af{lead:02d}" in sz:
                key = f"gefs.{d}/00/gec00.t00z.pgrb2af{lead:02d}"
            dest = RAW_GEFS / "operational" / d / "00" / (Path(key).name + ".sel.grib2")
            tasks.append(pool.submit(subset_item, "op2017_c00", "operational", GEFS_PDS, key, sz,
                                     [T2M, RH] + OPTIONAL, dest, d + "00", "c00", "pgrb2a_1p00", lead))

    # ---------- operational v12 (0.25 deg to 240 h, 0.5 deg 246-384 h) ----------
    opt25, opt50 = [], []
    for d in OPV12_DATES:
        for mem, grp in [("gec00", "opv12_c00"), ("geavg", "opv12_avg")]:
            sz = s3_list(GEFS_PDS, f"gefs.{d}/00/atmos/pgrb2sp25/{mem}.t00z.pgrb2s.0p25.f")
            sz.update(s3_list(GEFS_PDS, f"gefs.{d}/00/atmos/pgrb2ap5/{mem}.t00z.pgrb2a.0p50.f"))
            for lead in range(0, 241, 3):
                key = f"gefs.{d}/00/atmos/pgrb2sp25/{mem}.t00z.pgrb2s.0p25.f{lead:03d}"
                dest = RAW_GEFS / "operational" / d / "00" / "atmos" / "pgrb2sp25" / (Path(key).name + ".sel.grib2")
                tasks.append(pool.submit(subset_item, grp, "operational", GEFS_PDS, key, sz, [T2M, DPT], dest,
                                         d + "00", "c00" if mem == "gec00" else "mean", "pgrb2sp25", lead,
                                         opt25 if mem == "gec00" else None))
            for lead in range(246, 385, 6):
                key = f"gefs.{d}/00/atmos/pgrb2ap5/{mem}.t00z.pgrb2a.0p50.f{lead:03d}"
                dest = RAW_GEFS / "operational" / d / "00" / "atmos" / "pgrb2ap5" / (Path(key).name + ".sel.grib2")
                tasks.append(pool.submit(subset_item, grp, "operational", GEFS_PDS, key, sz, [T2M, RH], dest,
                                         d + "00", "c00" if mem == "gec00" else "mean", "pgrb2ap5", lead,
                                         opt50 if mem == "gec00" else None))
    done = 0
    for t in tasks:
        items.append(t.result())
        done += 1
        if done % 400 == 0:
            print(f"  idx parsed: {done}/{len(tasks)}", flush=True)
    pool.shutdown()
    table.append(dict(group="opv12_c00_optional (NOT fetched)", fetched="no",
                      what="PRES sfc,U10,V10,APCP,TCDC,PRMSL: 0.25deg f000-f240 + 0.5deg f246-f384, c00 only",
                      bytes=sum(opt25) + sum(opt50)))
    op17 = sum(i["bytes"] for i in items if i["group"] == "op2017_c00")
    table.append(dict(group="op2017_p01-p20 (NOT fetched; needed for a 21-member mean; ESTIMATE = 20 x c00)",
                      fetched="no", what="same messages as op2017_c00 for 20 perturbed members", bytes=20 * op17))
    return items, table


def cmd_plan_dewcheck(_args):
    """Small extra download used only by scripts/35_check_dew_method.py: at two leads per operational
    v12 run, fetch T/DPT/RH (0.25 deg) and T/RH/PRES + SPFH/DPT (0.5 deg) so that the two Magnus-based
    dew-point derivations can be compared with the model's own 2 m dew point."""
    items = []
    for d in OPV12_DATES:
        for lead in (24, 240):
            for prod, fn, wanted in [
                    ("pgrb2sp25", f"gec00.t00z.pgrb2s.0p25.f{lead:03d}", [T2M, DPT, RH]),
                    ("pgrb2ap5", f"gec00.t00z.pgrb2a.0p50.f{lead:03d}", [T2M, RH, PRES]),
                    ("pgrb2bp5", f"gec00.t00z.pgrb2b.0p50.f{lead:03d}", [SPFH, DPT])]:
                key = f"gefs.{d}/00/atmos/{prod}/{fn}"
                sz = s3_list(GEFS_PDS, key)
                dest = RAW_GEFS / "dewcheck" / d / f"{prod}.{fn}.sel.grib2"
                items.append(subset_item("dewcheck", "operational", GEFS_PDS, key, sz, wanted, dest,
                                         d + "00", "c00", prod, lead))
    cols = ["group", "source", "init", "member", "product", "lead", "n_msgs", "bytes", "missing", "url",
            "dest", "ranges", "vars"]
    with open(MANIFEST_DEWCHECK, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in items:
            w.writerow({c: i[c] for c in cols})
    print(f"dewcheck plan: {len(items)} files, {sum(i['bytes'] for i in items)/1e6:.1f} MB, "
          f"missing: {[i['missing'] for i in items if i['missing']]}")


def cmd_plan(_args):
    LOGS.mkdir(exist_ok=True)
    items, extra = build_plan()
    cols = ["group", "source", "init", "member", "product", "lead", "n_msgs", "bytes", "missing", "url",
            "dest", "ranges", "vars"]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in items:
            w.writerow({c: i[c] for c in cols})
    groups = {}
    for i in items:
        g = groups.setdefault(i["group"], dict(group=i["group"], fetched="yes", files=0, n_msgs=0, bytes=0))
        g["files"] += 1
        g["n_msgs"] += int(i["n_msgs"])
        g["bytes"] += int(i["bytes"])
    rows = list(groups.values()) + [dict(group=e["group"], fetched="no", files="", n_msgs="", bytes=e["bytes"],
                                         what=e["what"]) for e in extra]
    with open(SIZE_TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group", "fetched", "files", "n_msgs", "bytes", "MB", "what"])
        w.writeheader()
        for r in rows:
            r["MB"] = round(int(r["bytes"]) / 1e6, 1)
            r.setdefault("what", "")
            w.writerow(r)
            print(f"{r['group']:75s} fetched={r['fetched']:3s} files={str(r['files']):>5s} msgs={str(r['n_msgs']):>5s} {r['MB']:>9.1f} MB")
    tot = sum(int(r["bytes"]) for r in rows if r["fetched"] == "yes")
    print(f"TOTAL planned download: {tot/1e9:.3f} GB in {len(items)} files")
    miss = [i for i in items if i["missing"]]
    print(f"items with a wanted message missing: {len(miss)}")
    for i in miss[:40]:
        print("   ", i["group"], i["init"], i["member"], i["product"], i["lead"], "missing:", i["missing"])


def fetch_one(row):
    dest = RAW / row["dest"]
    want = int(row["bytes"])
    if dest.exists() and dest.stat().st_size == want:
        return "skip", row["dest"], want
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    n = 0
    with open(part, "wb") as f:
        for rg in row["ranges"].split(";"):
            a, b = (int(x) for x in rg.split("-"))
            pos = a
            while pos <= b:                                  # chunked ranges, resumable within a file
                end = min(b, pos + 32 * 1024 * 1024 - 1)
                r = http_get(row["url"], headers={"Range": f"bytes={pos}-{end}"})
                if len(r.content) != end - pos + 1:
                    raise RuntimeError(f"short read {len(r.content)} != {end - pos + 1} for {row['url']}")
                if pos == a and r.content[:4] != b"GRIB":
                    raise RuntimeError(f"range does not start with GRIB: {row['url']} {rg}")
                f.write(r.content)
                n += len(r.content)
                pos = end + 1
                last4 = r.content[-4:]
            if last4 != b"7777":
                raise RuntimeError(f"range does not end with 7777: {row['url']} {rg}")
    if n != want:
        raise RuntimeError(f"size mismatch {n} != {want}: {row['dest']}")
    part.replace(dest)
    return "ok", row["dest"], n


def cmd_fetch(args):
    with open(MANIFEST_DEWCHECK if args.groups == ["dewcheck"] else MANIFEST, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["group"] in args.groups and int(r["n_msgs"]) > 0]
    tot = sum(int(r["bytes"]) for r in rows)
    print(f"fetch groups={args.groups}: {len(rows)} files, {tot/1e6:.1f} MB, workers={MAX_WORKERS}", flush=True)
    t0 = time.time()
    got = skipped = nbytes = 0
    errors = []
    with ThreadPoolExecutor(MAX_WORKERS) as pool:
        futs = {pool.submit(fetch_one, r): r for r in rows}
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                st, dest, n = fu.result()
                if st == "ok":
                    got += 1
                    nbytes += n
                else:
                    skipped += 1
            except Exception as ex:
                errors.append((futs[fu]["dest"], str(ex)))
            if k % 100 == 0 or k == len(rows):
                el = time.time() - t0
                print(f"  {k}/{len(rows)} files, {nbytes/1e6:.0f} MB new, {el:.0f}s, "
                      f"{nbytes/1e6/max(el,1):.2f} MB/s, errors={len(errors)}", flush=True)
    print(f"done: downloaded={got} skipped(existing)={skipped} bytes={nbytes} errors={len(errors)}")
    for d, e in errors[:30]:
        print("  ERROR", d, e)
    return 1 if errors else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("plan-dewcheck")
    pf = sub.add_parser("fetch")
    pf.add_argument("--groups", nargs="+", required=True)
    a = ap.parse_args()
    sys.exit({"plan": cmd_plan, "plan-dewcheck": cmd_plan_dewcheck, "fetch": cmd_fetch}[a.cmd](a))
