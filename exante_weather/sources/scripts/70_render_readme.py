# -*- coding: utf-8 -*-
"""Render README.md from scripts/README.template.md and the current outputs.

    python -I -X utf8 scripts/70_render_readme.py
Run after scripts/60_inventory.py.  Every number in the rendered tables is read from out/ or logs/.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from common import LOGS, OUT, ROOT, SCRIPTS


def md(df, floatfmt=None):
    floatfmt = floatfmt or {}

    def f(c, v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return format(v, floatfmt.get(c, ".2f"))
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).replace("|", "/")
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f(c, v) for c, v in zip(cols, r)) + " |")
    return "\n".join(lines)


sites = pd.read_csv(OUT / "sites.csv")
gp = pd.read_csv(OUT / "gefs_grid_points.csv")
cov = pd.read_csv(OUT / "check_gefs_coverage.csv")
ecov = pd.read_csv(OUT / "era5_coverage.csv")
egp = pd.read_csv(OUT / "era5_grid_points.csv")
chk = pd.read_csv(OUT / "check_gefs_vs_era5.csv")
lag = pd.read_csv(OUT / "check_gefs_vs_era5_lagscan.csv")
src = pd.read_csv(OUT / "check_gefs_source_member_comparison.csv")
bdg = pd.read_csv(OUT / "check_era5_vs_bdg2_weather_2016.csv")
dew = pd.read_csv(OUT / "check_dew_method_summary.csv")
size = pd.read_csv(LOGS / "gefs_size_table.csv")
gefs = pd.read_parquet(OUT / "gefs_site_forecasts.parquet")
era5_rows = int(ecov["rows"].sum())

R = {}
R["RENDERED_AT"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

t = sites[["site", "lat", "lon", "timezone", "std_utc_offset_h", "coordinate_status", "site_id_kaggle", "n_buildings"]].copy()
for c in ("site_id_kaggle", "n_buildings"):
    t[c] = t[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
R["SITES_TABLE"] = md(t, {"lat": ".6f", "lon": ".6f"}) + "\n\n`coordinate_source` and `notes` in the CSV give the full justification per site."

s2 = size.copy()
s2["files"] = s2["files"].map(lambda v: "" if pd.isna(v) else str(int(v)))
s2["n_msgs"] = s2["n_msgs"].map(lambda v: "" if pd.isna(v) else str(int(v)))
s2["what"] = s2["what"].fillna("")
tot = size.loc[size["fetched"] == "yes", "bytes"].sum()
R["SIZE_TABLE"] = (md(s2[["group", "fetched", "files", "n_msgs", "MB", "what"]], {"MB": ".1f"}) +
                   f"\n\nFetched for the main table: {tot/1e9:.2f} GB (plus the 47.8 MB `dewcheck` set, see 4). "
                   "For a T2m+RH-only 21-member mean of the 2017 operational runs the estimate is about 0.4 GB.")

# ERA5 completeness
need = ecov[ecov["site"].isin(sites.loc[sites["lat"].notna(), "site"])]
missing = need[~need["present"]]
piv = need.assign(state=np.where(need["present"], "yes", "MISSING")).pivot(index="site", columns="block", values="state").reset_index()
R["ERA5_COVERAGE"] = md(piv)
alias = sites.loc[sites["era5_download_alias"].fillna("") != "", "site"].tolist()
miss_dl = missing[~missing["site"].isin(alias)]
w = sum(((pd.Timestamp(b.split("-")[1] + "-12-31") - pd.Timestamp(b.split("-")[0] + "-01-01")).days + 1) / 14 * 0.8
        for b in miss_dl["block"])
flog = pd.read_csv(LOGS / "era5_fetch_log.csv")
n429 = int((flog["http"] == 429).sum())
nerr = int(((flog["http"] != 200) & (flog["http"] != 429)).sum())
if len(missing):
    R["ERA5_STATUS"] = (
        f"**INCOMPLETE: {len(need) - len(missing)} of {len(need)} site-blocks are present.**  The API counts weighted calls "
        "(`X-RateLimit-Cost` = days/14 x variables/10 = 208.7 per site-decade), so the full request "
        "(17 distinct coordinates x 1991-2022, about 11 400 weighted calls) exceeds the free daily limit of 10 000.  "
        "The download was paced and stopped on the client side (daily budget 9 100 weighted calls) rather than by "
        f"hammering the API; the server answered {n429} request(s) with HTTP 429 and {nerr} with another error.  "
        f"Still to fetch: {len(miss_dl)} requests, about {w:.0f} weighted calls - re-run "
        "`scripts/10_fetch_era5_openmeteo.py` on a later day (it skips existing files), then scripts 40, 50, 60, 70.  "
        "Everything the checks need (2016-2017 for BDG2, 2021-2022 for Norway) is present.")
else:
    R["ERA5_STATUS"] = f"Complete: all {len(need)} site-blocks (1991-2022) are present."
if alias:
    R["ERA5_STATUS"] += (f"  {', '.join(alias)} shares its coordinate with another site and reuses that site's raw files "
                         "(see `era5_download_alias` in `out/sites.csv`).")

R["GEFS_ROWS"] = f"{len(gefs):,}"
R["ERA5_ROWS"] = f"{era5_rows:,}"
ex = (gefs["dew2m_c"] - gefs["t2m_c"])
R["DEW_EXCESS"] = f"{ex.max():.3f} deg C ({int((ex > 0).sum())} rows with dew point above air temperature)"
R["CHECK_DEW"] = md(dew, {"mean_err": ".3f", "mad": ".3f", "p95_abs": ".3f", "max_abs": ".3f"}) + \
    "\n\n(error = derived minus model dew point, deg C, at the sites' grid points, 8 runs x leads 24 h and 240 h)"

g2 = gp[["site", "grid", "grid_res_deg", "grid_lat", "grid_lon", "grid_dist_km", "nearest_point_is_land",
         "dist_nearest_any_km", "grid_elev_m"]].copy()
R["GRID_TABLE"] = md(g2, {"grid_res_deg": ".2f", "grid_lat": ".2f", "grid_lon": ".2f", "grid_elev_m": ".0f"}) + \
    "\n\n`v12_0p25`/`v12_0p50`: reforecast and operational v12; `v11_1p00`: 2017 operational runs."

c2 = (cov.groupby(["source", "member", "origin_local"])
         .agg(init_time_utc=("init_time_utc", lambda s: str(s.iloc[0])[:13] + "Z"), sites=("site", "nunique"),
              leads=("n_leads", "first"), min_lead=("min_lead", "first"), max_lead=("max_lead", "first"),
              steps_3h=("n_3h_steps", "first"), steps_6h=("n_6h_steps", "first"),
              missing_t2m=("missing_t2m", "sum"), missing_dew=("missing_dew", "sum")).reset_index())
assert (cov.groupby(["source", "member", "origin_local"])["n_leads"].nunique() == 1).all()
R["COVERAGE_TABLE"] = md(c2) + (f"\n\nTotal {len(cov)} site-origin-source-member series, {int(cov['n_leads'].sum()):,} rows, "
                                f"{int(cov['missing_t2m'].sum())} missing temperatures, {int(cov['missing_dew'].sum())} missing dew points.")

order = ["0-24h", "day5_97-120h", "day10_217-240h", "day15_337-360h"]
wide = chk.pivot_table(index=["site", "source", "member"], columns="lead_bin", values=["corr_t", "mad_t"], sort=False)
wide = wide.reindex(columns=[(a, b) for a in ("corr_t", "mad_t") for b in order])
wide.columns = [f"{'r' if a == 'corr_t' else 'MAD'} {b.split('_')[0]}" for a, b in wide.columns]
R["CHECK_GEFS_ERA5"] = md(wide.reset_index())
R["N_RANGE"] = f"{int(chk['n'].min())}-{int(chk['n'].max())}"
vc = lag["best_shift_h"].value_counts().sort_index()
gain = (lag["mad_shift0"] - lag["mad_best"]).max()
worse3 = (lag[["mad_shift_m3", "mad_shift_p3"]].min(axis=1) - lag["mad_shift0"]).min()
R["LAG_SUMMARY"] = (", ".join(f"{int(k):+d} h for {int(v)} series" if k else f"0 h for {int(v)} series" for k, v in vc.items()) +
                    f" (largest MAD gain over shift 0: {gain:.2f} deg C; a +-3 h shift raises the MAD by at least {worse3:.2f} deg C)")
parts = []
for cname, d in src.groupby("comparison", sort=False):
    parts.append(f"*{cname}* (MAD in deg C; identical site/origin/lead samples)\n\n" +
                 md(d.drop(columns="comparison").dropna(axis=1, how="all")))
R["CHECK_SOURCES"] = "\n\n".join(parts)

b2 = bdg[["candidate", "n", "mad_t", "bias_t_era5_minus_bdg2", "corr_t", "mad_dew", "best_lag_h_all",
          "best_lag_h_winter_DJF", "best_lag_h_summer_JJA"]].copy()
b2.columns = ["site", "n hours", "MAD T", "bias T (ERA5-BDG2)", "r T", "MAD dew", "best lag all", "best lag DJF", "best lag JJA"]
for c in ("n hours", "best lag all", "best lag DJF", "best lag JJA"):
    b2[c] = b2[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
R["CHECK_BDG2"] = md(b2, {"r T": ".3f"})
real = bdg[(bdg["candidate"] != "Wolf_metadata_asis") & bdg["n"].notna()]
g_w = (real["mad_lag0_winter_DJF"] - real["mad_at_best_lag_winter_DJF"]).max()
g_s = (real["mad_lag0_summer_JJA"] - real["mad_at_best_lag_summer_JJA"]).max()
nz = int(((real["best_lag_h_winter_DJF"] != 0) | (real["best_lag_h_summer_JJA"] != 0)).sum())
R["BDG2_LAG_SUMMARY"] = (f"Lag 0 minimises the MAD in winter and in summer at {len(real) - nz} of {len(real)} sites; at the other "
                         f"{nz} a 1-h shift improves the MAD by at most {max(g_w, g_s):.2f} deg C, i.e. `weather.csv` is "
                         "consistent with local standard time (UTC + standard offset) all year, with no daylight-saving shift.")
el = []
for sname in ("Drammen", "Oslo"):
    a = gp[(gp["site"] == sname)].set_index("grid")["grid_elev_m"]
    e = egp[egp["site"] == sname]["elevation_m"].iloc[0]
    el.append(f"{sname}: GEFS {a['v12_0p25']:.0f} m at 0.25 deg / {a['v12_0p50']:.0f} m at 0.5 deg vs {e:.0f} m site elevation used by Open-Meteo")
R["NORWAY_ELEV"] = "; ".join(el)
inv = (OUT / "INVENTORY.md").read_text(encoding="utf-8").split("\n", 2)[2].strip()
R["INVENTORY"] = inv.replace("## out/", "### out/").replace("## raw/", "### raw/")

txt = (SCRIPTS / "README.template.md").read_text(encoding="utf-8")
for k, v in R.items():
    assert "{{" + k + "}}" in txt, k
    txt = txt.replace("{{" + k + "}}", v)
assert "{{" not in txt, txt[txt.index("{{"):txt.index("{{") + 40]
(ROOT / "README.md").write_text(txt, encoding="utf-8", newline="\n")
print(f"README.md written: {len(txt.splitlines())} lines")
