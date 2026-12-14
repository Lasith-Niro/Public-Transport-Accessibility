"""Census 2022 Small Areas and resident points.

Usage: python -m mobility.areas
Writes data/derived_mobility/areas.parquet (one row per Small Area) and residents.parquet
(one row per resident point, with the population it carries), plus results/areas_web.geojson.
"""
import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
from pyproj import Transformer

from mobility import CFG, path

CENSUS_TOTAL = 5_149_139  # Census 2022 usually resident population of the State
# building values that are clearly not homes; everything else (incl. building=yes) may house people
NOT_HOME = {"commercial", "industrial", "retail", "warehouse", "office", "church", "chapel", "school",
            "hospital", "farm_auxiliary", "barn", "shed", "garage", "garages", "greenhouse", "stable",
            "cowshed", "sty", "roof", "service", "transformer_tower", "hangar", "parking", "kiosk",
            "public", "civic", "government", "university", "college", "sports_centre", "hotel",
            "ruins", "construction", "storage_tank", "silo", "toilets", "carport", "boathouse"}


def load_census():
    s = pd.read_csv(path("census_dir", "SAPS_2022_Small_Area_UR_171024.csv"),
                    usecols=["GUID", "UR_Category", "UR_Category_Desc", "T1_1AGETT", "T15_1_NC", "T15_1_TC"])
    s = s[s.UR_Category.notna()]  # drops the State total row
    assert len(s) == 18_919 and s.T1_1AGETT.sum() == CENSUS_TOTAL, (len(s), s.T1_1AGETT.sum())
    return s.rename(columns={"GUID": "guid", "UR_Category": "ur", "UR_Category_Desc": "ur_desc",
                             "T1_1AGETT": "pop", "T15_1_NC": "hh_nocar", "T15_1_TC": "hh"})


def buildings():
    """Centroids of OSM building ways that may be homes, in ITM."""
    to_itm = Transformer.from_crs("EPSG:4326", CFG["crs_metric"], always_xy=True)
    lon, lat = [], []
    fp = osmium.FileProcessor(str(path("buildings_pbf"))).with_locations().with_filter(osmium.filter.KeyFilter("building"))
    for o in fp:
        if not o.is_way() or o.tags.get("building") in NOT_HOME or o.tags.get("building") == "no":
            continue  # shortcut: multipolygon buildings (relations) skipped; rare for houses
        pts = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
        if pts:
            lon.append(np.mean([p[0] for p in pts])); lat.append(np.mean([p[1] for p in pts]))
    x, y = to_itm.transform(np.array(lon), np.array(lat))
    return gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=CFG["crs_metric"])


def build():
    sa = gpd.read_file(path("census_dir", "sa2022_gen20m.geojson"),
                       columns=["SA_GUID_2022", "SA_GEOGID_2022", "COUNTY_ENGLISH", "SA_NUTS3_NAME"])
    print("SA CRS", sa.crs, "n", len(sa), "bounds", sa.total_bounds.round())
    assert sa.crs.to_epsg() == 2157
    sa = sa.rename(columns={"SA_GUID_2022": "guid", "SA_GEOGID_2022": "sa", "COUNTY_ENGLISH": "county",
                            "SA_NUTS3_NAME": "nuts3"})
    sa = sa.merge(load_census(), on="guid", how="inner", validate="1:1")
    assert len(sa) == 18_919, len(sa)

    b = buildings()
    print("candidate home buildings", len(b))
    b = gpd.sjoin(b, sa[["sa", "geometry"]], predicate="within", how="inner").drop(columns="index_right")
    n = b.groupby("sa").size()
    sa["n_buildings"] = sa.sa.map(n).fillna(0).astype(int)
    # Small Areas without mapped buildings get one point at the polygon's representative point
    empty = sa[sa.n_buildings == 0]
    rp = empty.representative_point()
    pts = pd.concat([pd.DataFrame({"sa": b.sa, "x": b.geometry.x, "y": b.geometry.y}),
                     pd.DataFrame({"sa": empty.sa, "x": rp.x, "y": rp.y})], ignore_index=True)
    pts["w"] = pts.sa.map(sa.set_index("sa")["pop"] / pts.groupby("sa").size())
    assert abs(pts.w.sum() - CENSUS_TOTAL) < 1, pts.w.sum()
    print("Small Areas with no buildings:", len(empty), "population", int(empty["pop"].sum()))

    out = path("derived_dir"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sa.drop(columns="geometry")).to_parquet(out / "areas.parquet")
    pts.to_parquet(out / "residents.parquet")
    web = sa[["sa", "ur", "pop", "geometry"]].copy()
    web["geometry"] = web.simplify(60)
    res = path("results_dir"); res.mkdir(exist_ok=True)
    web.to_crs("EPSG:4326").to_file(res / "areas_web.geojson", driver="GeoJSON", COORDINATE_PRECISION=5)


if __name__ == "__main__":
    build()
