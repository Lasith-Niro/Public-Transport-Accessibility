"""Sensitivity of the headline indicator (official rule, 400 m, all operators) to method choices.

Usage: python -m mobility.sensitivity
Writes results/sensitivity.csv: share of residents covered by group, for the baseline and latest all-operator
feeds, under each variant. The 4-of-5-days and network-distance variants are rules in mobility.coverage.
"""
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from mobility import CFG, path, gtfs
from mobility.coverage import GROUPS, masks

FEEDS = [CFG["baseline"]["all"], max(k for k, f in CFG["feeds"].items() if not f.get("large_only"))]
WALK = CFG["walk_m"][0]
# operators whose 2025-04 archive copies are damaged (data/gtfs/bad_archive): how much does leaving them out cost?
MISSING = "Kearns|Matthews|Slieve Bloom"


def shares(s, res, ur):
    tree = cKDTree(res[["x", "y"]].values)
    m = masks(s, tree, len(res), WALK, {})[0]
    return {g: float((res.w.values * m * np.isin(ur, list(r))).sum() / (res.w.values * np.isin(ur, list(r))).sum())
            for g, r in GROUPS.items()}


def main():
    areas = pd.read_parquet(path("derived_dir", "areas.parquet")).set_index("sa")
    res = pd.read_parquet(path("derived_dir", "residents.parquet"))
    sa = gpd.read_file(path("census_dir", "sa2022_gen20m.geojson"), columns=["SA_GEOGID_2022"]).to_crs(CFG["crs_metric"])
    pt = sa.representative_point()
    pts = pd.DataFrame({"sa": sa.SA_GEOGID_2022, "x": pt.x, "y": pt.y, "w": sa.SA_GEOGID_2022.map(areas["pop"])})
    places = {"buildings": res, "sa_points": pts}
    rows = []
    for label in FEEDS:
        f = CFG["feeds"][label]
        cap = date.fromisoformat(str(f["captured"]))
        t = gtfs.load(f["src"])
        variants = {"base": {}, "week_floor_0.8": {"floor": 0.8}, "week_floor_0.95": {"floor": 0.95},
                    "quietest_week": {"quietest": True}, "town_1500": {"town_min": 1500}, "town_5000": {"town_min": 5000}}
        for name, kw in variants.items():
            s, summ = gtfs.qualify(t, cap, False, **kw)
            for place, r in places.items():
                if place != "buildings" and name != "base":
                    continue
                v = name if place == "buildings" else "residents_at_sa_points"
                for g, sh in shares(s, r, r.sa.map(areas.ur).values).items():
                    rows.append({"variant": v, "feed": label, "group": g, "share": sh, "week_start": summ["week_start"]})
                print(label, v, summ["week_start"], {k["group"]: round(k["share"], 4) for k in rows[-3:]}, flush=True)
    # missing-operator check on the national file nearest 2025-04
    t = gtfs.load(CFG["feeds"]["2025-01"]["src"])
    for name in ("with", "without"):
        tt = dict(t)
        if name == "without":
            drop = t["agency.txt"].agency_id[t["agency.txt"].agency_name.str.contains(MISSING)]
            tt["routes.txt"] = t["routes.txt"][~t["routes.txt"].agency_id.isin(drop)]
        s, summ = gtfs.qualify(tt, date(2025, 1, 22), False)
        for g, sh in shares(s, res, res.sa.map(areas.ur).values).items():
            rows.append({"variant": f"2025-01 {name} {MISSING}", "feed": "2025-01", "group": g, "share": sh,
                         "week_start": summ["week_start"]})
        print(name, {k["group"]: round(k["share"], 4) for k in rows[-3:]}, flush=True)
    pd.DataFrame(rows).round(4).to_csv(path("results_dir", "sensitivity.csv"), index=False)


if __name__ == "__main__":
    main()
