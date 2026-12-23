# -*- coding: utf-8 -*-
"""Build out/sites.csv: one coordinate per site.

BDG2: median of building lat/lng per site from metadata.csv (coordinates, time zone, Kaggle id and
building counts only; no meter data is read).  Sites without coordinates are NOT guessed.
Three deviations from "metadata median" exist; each is flagged in `coordinate_status` /
`coordinate_source` and justified from the BDG2 data descriptor (Miller et al. 2020, Sci Data 7:368,
doi:10.1038/s41597-020-00712-x; Table 1 and Table 3) plus the weather-only checks of scripts/50_checks.py:

  Wolf    - corrected : metadata longitude has the wrong sign (+6.2603 with timezone Europe/Dublin).
  Eagle   - proposed  : no coordinate in metadata.csv, but the paper documents Kaggle site 14
                        (106 buildings) as Princeton University; in metadata.csv that is `Eagle`.
  Peacock - uncertain : metadata.csv gives it the Princeton coordinate, but it is Kaggle site 6 with 47
                        buildings, which the paper lists as an anonymous site; its weather does not fit.
Extra sites: Drammen and Oslo (coordinates given in the task brief).

coordinate_status values: ok | corrected | proposed | uncertain | missing
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import BDG2_METADATA, OUT, STD_UTC_OFFSET

# paper Table 1: site name -> (Kaggle id, actual site name; location, climate zone, buildings)
PAPER_TABLE1 = {
    "Panther": (0, "Univ. of Central Florida (UCF); Orlando, FL", "2A", 136),
    "Robin": (1, "Univ. College London (UCL); London, UK", "4A", 52),
    "Fox": (2, "Arizona State Univ. (ASU); Tempe, AZ", "2B", 137),
    "Rat": (3, "Washington DC - City Buildings; Washington DC", "4A", 305),
    "Bear": (4, "Univ. of California - Berkeley; Berkeley, CA", "3C", 92),
    "Lamb": (5, "Cardiff - City Buildings; Cardiff, UK", "4A", 147),
    "Eagle": (6, "Anonymous; N/A", "4A", 47),
    "Moose": (7, "Ottawa - City Buildings; Ottawa, Ontario", "6A", 15),
    "Gator": (8, "Anonymous; N/A", "2A", 74),
    "Bull": (9, "Univ. of Texas - Austin; Austin, TX", "2A", 124),
    "Bobcat": (10, "Anonymous; N/A", "5B", 36),
    "Crow": (11, "Carleton Univ.; Ottawa, Ontario", "6A", 5),
    "Wolf": (12, "Univ. College Dublin (UCD); Dublin, Ireland", "5A", 36),
    "Hog": (13, "Anonymous; Anonymous", "6A", 163),
    "Peacock": (14, "Princeton University; Princeton, NJ", "5A", 106),
    "Cockatoo": (15, "Cornell University; Cornell, NY", "6A", 124),
    "Shrew": (None, "UK Parliment; London, UK", "4A", 9),
    "Swan": (None, "Anonymous; N/A", "3C", 21),
    "Mouse": (None, "Ormand Street Hospital; London, UK", "4A", 7),
}
CHECK = "out/check_bdg2_weather_vs_era5_cross_matrix.csv"

m = pd.read_csv(BDG2_METADATA, usecols=["site_id", "lat", "lng", "timezone", "site_id_kaggle"])
rows = []
for site, g in m.groupby("site_id", sort=True):
    tz = sorted(set(g["timezone"].dropna().astype(str)))
    assert len(tz) == 1, (site, tz)
    n_coord = int(g["lat"].notna().sum())
    lat = float(g["lat"].median()) if n_coord else np.nan
    lon = float(g["lng"].median()) if n_coord else np.nan
    kag = sorted(set(g["site_id_kaggle"].dropna().astype(int)))
    pk, pname, pcz, pnb = PAPER_TABLE1[site]
    row = dict(site=site, lat=lat, lon=lon, timezone=tz[0], std_utc_offset_h=STD_UTC_OFFSET[tz[0]],
               coordinate_source="bdg2_metadata_median" if n_coord else "MISSING",
               coordinate_status="ok" if n_coord else "missing",
               lat_metadata_median=lat, lon_metadata_median=lon,
               n_buildings=len(g), n_buildings_with_coord=n_coord,
               lat_spread=float(g["lat"].max() - g["lat"].min()) if n_coord else np.nan,
               lon_spread=float(g["lng"].max() - g["lng"].min()) if n_coord else np.nan,
               site_id_kaggle=kag[0] if kag else np.nan,
               paper_table1_same_name=f"Kaggle {pk}; {pname}; climate {pcz}; {pnb} buildings",
               era5_download_alias="", dataset="BDG2", notes="")
    if not n_coord:
        row["coordinate_source"] = ("MISSING: no lat/lng in metadata.csv and no city documented in the BDG2 paper/repo "
                                    "(paper Table 1: Anonymous) -> no coordinate proposed")
        row["notes"] = "no GEFS/ERA5 extraction"
    if site == "Wolf":
        # metadata.csv: lng = +6.2603 with timezone Europe/Dublin; paper: Dublin, Ireland.
        # 53.3498 N, 6.2603 W is Dublin city centre; 6.2603 E is the Dutch Wadden coast.
        assert abs(lon - 6.2603) < 1e-6 and abs(lat - 53.3498) < 1e-6, (lat, lon)
        row["lon"] = -lon
        row["coordinate_status"] = "corrected"
        row["coordinate_source"] = ("CORRECTED: bdg2_metadata_median with the longitude sign flipped (metadata lng=+6.2603; "
                                    "paper Table 1: Dublin, Ireland; timezone Europe/Dublin; confirmed by "
                                    "out/check_era5_vs_bdg2_weather_2016.csv)")
        row["notes"] = "metadata longitude sign error; as-is value kept in lon_metadata_median"
    if site == "Eagle":
        # documented chain: metadata.csv Eagle = Kaggle 14, 106 buildings; paper Table 1: Kaggle 14 = Princeton
        # University, 106 buildings (printed under the name Peacock); paper Table 3: Kaggle 14 weather = ISD 724095-14792.
        assert kag == [14] and len(g) == 106 and PAPER_TABLE1["Peacock"][0] == 14 and PAPER_TABLE1["Peacock"][3] == 106
        pe = m[m["site_id"] == "Peacock"]
        row["lat"], row["lon"] = float(pe["lat"].median()), float(pe["lng"].median())
        row["coordinate_status"] = "proposed"
        row["coordinate_source"] = ("PROPOSED: Princeton NJ coordinate that metadata.csv lists under site_id Peacock. Basis: "
                                    "paper Table 1 documents Kaggle site 14 (106 buildings) as Princeton University, and in "
                                    "metadata.csv Kaggle 14 / 106 buildings is Eagle (names swapped vs the paper); "
                                    "weather.csv of Eagle fits ERA5 at this coordinate (" + CHECK + ")")
        row["era5_download_alias"] = "Peacock"      # identical coordinate -> identical API request; reuse the raw files
        row["notes"] = "same coordinate as the rows labelled Peacock; drop this site if the proposal is not accepted"
    if site == "Peacock":
        assert kag == [6] and len(g) == 47 and PAPER_TABLE1["Eagle"][0] == 6 and PAPER_TABLE1["Eagle"][3] == 47
        row["coordinate_status"] = "uncertain"
        row["coordinate_source"] = ("bdg2_metadata_median - UNCERTAIN, probably wrong: metadata.csv Peacock is Kaggle site 6 "
                                    "with 47 buildings, which paper Table 1 lists as an Anonymous site (climate 4A, printed "
                                    "under the name Eagle); weather.csv of Peacock does not fit ERA5 at this coordinate (" + CHECK + ")")
        row["notes"] = ("rows are produced at the metadata coordinate as the brief prescribes, but should not be trusted "
                        "for this site's buildings; true location undocumented")
    if site == "Gator":
        row["notes"] += ("; HINT (not applied): weather.csv series identical to Panther's (same weather station) -> "
                         "the rows of Panther are a candidate proxy")
    if site == "Swan":
        row["notes"] += ("; HINT (not applied, weak): weather.csv resembles ERA5 at Bear's coordinate but is not the "
                         "same station series as Bear")
    if site == "Bobcat":
        row["notes"] += "; no documented site resembles its weather.csv series"
    if site == "Hog":
        row["notes"] = "paper Table 1 lists Hog as Anonymous, but metadata.csv gives coordinates (used; weather check ok)"
    rows.append(row)

for site, lat, lon in [("Drammen", 59.744, 10.204), ("Oslo", 59.913, 10.752)]:
    rows.append(dict(site=site, lat=lat, lon=lon, timezone="Europe/Oslo",
                     std_utc_offset_h=STD_UTC_OFFSET["Europe/Oslo"], coordinate_source="given_in_task_brief",
                     coordinate_status="ok", lat_metadata_median=np.nan, lon_metadata_median=np.nan,
                     n_buildings=np.nan, n_buildings_with_coord=np.nan, lat_spread=np.nan, lon_spread=np.nan,
                     site_id_kaggle=np.nan, paper_table1_same_name="", era5_download_alias="",
                     dataset="Norway", notes=""))

df = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / "sites.csv", index=False, encoding="utf-8", lineterminator="\n")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 50)
print(df[["site", "lat", "lon", "timezone", "std_utc_offset_h", "coordinate_status", "site_id_kaggle", "n_buildings",
          "era5_download_alias"]].to_string(index=False))
print("missing coordinates:", df.loc[df["lat"].isna(), "site"].tolist())
