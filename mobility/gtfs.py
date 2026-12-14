"""Qualifying stops per archived GTFS feed and operator series.

Usage: python -m mobility.gtfs [label ...]   (no args = all feeds in config)
Writes data/derived_mobility/stops_<label>_<series>.parquet (series: all, large) and feeds.csv.

One row per stop, route and direction (routes must also call inside a CSO urban area): the fewest trips
calling on any weekday of the reference week (trips_min), the second fewest (trips_4of5), trips on the
following Saturday and Sunday, and whether there is a morning boarding / afternoon set-down (usable rule)
and an early boarding / evening set-down (workday rule) on every weekday. Whether a resident is covered is decided in mobility.coverage, because the two
directions of a route usually use different stops.
"""
import sys
import zipfile
from datetime import timedelta

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from mobility import CFG, path

K = CFG["min_return_trips"]
TO_ITM = Transformer.from_crs("EPSG:4326", CFG["crs_metric"], always_xy=True)
COLS = {"calendar.txt": None, "calendar_dates.txt": None, "agency.txt": ["agency_id", "agency_name"],
        "routes.txt": lambda c: c in {"route_id", "agency_id"},
        "trips.txt": lambda c: c in {"route_id", "service_id", "trip_id", "direction_id"},
        "stops.txt": ["stop_id", "stop_lat", "stop_lon"],
        "stop_times.txt": lambda c: c in {"trip_id", "arrival_time", "departure_time", "stop_id",
                                          "pickup_type", "drop_off_type"}}
IDS = ["service_id", "trip_id", "route_id", "stop_id", "agency_id"]


def secs(hhmm):
    h, m = hhmm.split(":")[:2]
    return int(h) * 3600 + int(m) * 60


def gtfs_secs(s):
    """'25:10:00' -> seconds; blanks -> NaN."""
    p = s.str.split(":", expand=True)
    return pd.to_numeric(p[0], errors="coerce") * 3600 + pd.to_numeric(p[1], errors="coerce") * 60


def load(src):
    """GTFS tables from one zip or a folder of zips; ids get a per-zip prefix so operators cannot collide."""
    p = path("gtfs_dir", src)
    zips = sorted(p.glob("*.zip")) if p.is_dir() else [p]
    parts = {f: [] for f in COLS}
    for i, zp in enumerate(zips):
        z = zipfile.ZipFile(zp)
        t = {f: pd.read_csv(z.open(f), dtype=str, usecols=c) for f, c in COLS.items() if f in z.namelist()}
        if "agency_id" not in t["routes.txt"] or t["routes.txt"].agency_id.isna().any():
            # single-operator feeds may leave routes.agency_id blank
            t["routes.txt"]["agency_id"] = t["routes.txt"].get("agency_id", pd.Series(dtype=str)).fillna(
                t["agency.txt"].agency_id.iloc[0] if "agency_id" in t["agency.txt"] else "0")
        if "agency_id" not in t["agency.txt"] or t["agency.txt"].agency_id.isna().any():
            t["agency.txt"]["agency_id"] = t["routes.txt"].agency_id.iloc[0]
        for f, d in t.items():
            for c in IDS:
                if c in d:
                    d[c] = f"{i}:" + d[c]
            parts[f].append(d)
    return {f: pd.concat(v, ignore_index=True) if v else None for f, v in parts.items()}


def active_services(cal, cd, d):
    """service_ids running on date d."""
    ds = d.strftime("%Y%m%d")
    on = set()
    if cal is not None:
        day = d.strftime("%A").lower()
        on = set(cal.service_id[(cal[day] == "1") & (cal.start_date <= ds) & (cal.end_date >= ds)])
    if cd is not None:
        x = cd[cd.date == ds]
        on |= set(x.service_id[x.exception_type == "1"])
        on -= set(x.service_id[x.exception_type == "2"])
    return on


def reference_week(cal, cd, trips, captured, floor=None, quietest=False):
    """First Mon-Fri week from capture+7 days whose weekdays all run >= floor x the median weekday.

    quietest=True instead takes the week with the fewest trips among weeks whose days all run >= 0.75 x the
    median (a school-holiday week, if the feed covers one; the 0.75 bar drops bank holidays, Christmas and feed ends).
    """
    per_service = trips.groupby("service_id").size()
    start = captured + timedelta(days=7)
    start += timedelta(days=(7 - start.weekday()) % 7)  # next Monday
    days = [start + timedelta(days=i) for i in range(56) if (start + timedelta(days=i)).weekday() < 5]
    n = pd.Series({d: per_service.reindex(list(active_services(cal, cd, d))).sum() for d in days})
    weeks = [n.iloc[i:i + 5] for i in range(0, len(days), 5)]
    if quietest:
        ok = [wk for wk in weeks if len(wk) == 5 and (wk >= 0.75 * n.median()).all()]
        wk = min(ok, key=lambda w: w.sum())
        return list(wk.index), wk
    floor = (floor or CFG["week_floor"]) * n.median()
    for wk in weeks:
        if len(wk) == 5 and (wk >= floor).all():
            return list(wk.index), wk
    raise ValueError(f"no regular week found; weekday trip counts: {n.to_dict()}")


def town_pop():
    """Census 2022 population of each CSO urban area: Small Area representative points joined to the polygons."""
    sa = gpd.read_file(path("census_dir", "sa2022_gen20m.geojson"), columns=["SA_GEOGID_2022"])
    sa["geometry"] = sa.representative_point()
    pop = pd.read_parquet(path("derived_dir", "areas.parquet")).set_index("sa")["pop"]
    towns = gpd.read_file(path("census_dir", "urban_areas2022_gen20m.geojson"), columns=["URBAN_AREA_CODE"])
    j = gpd.sjoin(sa.to_crs(towns.crs), towns, predicate="within")
    return towns.assign(pop=towns.URBAN_AREA_CODE.map(j.SA_GEOGID_2022.map(pop).groupby(j.URBAN_AREA_CODE).sum()).fillna(0))


def qualify(t, captured, large, floor=None, quietest=False, town_min=0):
    cal, cd = t["calendar.txt"], t["calendar_dates.txt"]
    agencies, routes = t["agency.txt"], t["routes.txt"]
    if large:
        keep = agencies[agencies.agency_name.str.contains(CFG["large_operators"]) &
                        ~agencies.agency_name.str.contains("Nitelink")]
        routes = routes[routes.agency_id.isin(keep.agency_id)]
        agencies = keep
    trips = t["trips.txt"][t["trips.txt"].route_id.isin(routes.route_id)].copy()
    if "direction_id" not in trips:
        trips["direction_id"] = "0"
    trips["direction_id"] = trips.direction_id.fillna("0")
    stops = t["stops.txt"].drop_duplicates("stop_id").copy()
    stops["x"], stops["y"] = TO_ITM.transform(stops.stop_lon.astype(float).values, stops.stop_lat.astype(float).values)
    week, counts = reference_week(cal, cd, trips, captured, floor, quietest)

    st = t["stop_times.txt"]
    st = st[st.trip_id.isin(trips.trip_id)].copy()
    for c in ("pickup_type", "drop_off_type"):
        st[c] = st[c].fillna("0") if c in st else "0"
    st["t"] = gtfs_secs(st.departure_time.fillna(st.arrival_time).fillna(""))
    st["board"], st["alight"] = st.pickup_type != "1", st.drop_off_type != "1"
    st = st[st.board | st.alight].merge(trips, on="trip_id")

    # town rule: route must call at a stop inside a CSO urban area
    towns = town_pop() if town_min else gpd.read_file(path("census_dir", "urban_areas2022_gen20m.geojson"),
                                                      columns=["URBAN_AREA_NAME"])
    towns = towns[towns["pop"] >= town_min] if town_min else towns
    pts = gpd.GeoDataFrame(stops, geometry=gpd.points_from_xy(stops.x, stops.y), crs=CFG["crs_metric"]).to_crs(towns.crs)
    in_town = set(gpd.sjoin(pts, towns, predicate="within").stop_id)
    town_routes = set(st.route_id[st.stop_id.isin(in_town)])
    st = st[st.route_id.isin(town_routes)]

    m0, m1 = map(secs, CFG["morning"])
    a0, a1 = map(secs, CFG["afternoon"])
    e0, e1 = map(secs, CFG["workday_out"])
    l0, l1 = map(secs, CFG["workday_back"])
    key = ["stop_id", "route_id", "direction_id"]
    count = lambda d: (lambda x: x.groupby(key).trip_id.nunique())(st[st.service_id.isin(active_services(cal, cd, d))])
    n, flags = [], {"morning": [], "afternoon": [], "early": [], "late": []}
    for d in week:
        x = st[st.service_id.isin(active_services(cal, cd, d))]
        n.append(x.groupby(key).trip_id.nunique())
        for f, (col, lo, hi) in {"morning": ("board", m0, m1), "afternoon": ("alight", a0, a1),
                                 "early": ("board", e0, e1), "late": ("alight", l0, l1)}.items():
            flags[f].append(x[x[col] & x.t.between(lo, hi)].groupby(key).size() > 0)
    # per stop, route and direction: fewest and second-fewest trips over the weekdays; timing flags on every weekday
    n = pd.concat(n, axis=1).fillna(0)
    srt = pd.DataFrame(np.sort(n.values, axis=1), index=n.index)
    out = srt[0].rename("trips_min").to_frame()
    out["trips_4of5"] = srt[1]
    for f, v in flags.items():
        out[f] = pd.concat(v, axis=1).reindex(out.index).fillna(False).all(axis=1)
    sat, sun = week[4] + timedelta(days=1), week[4] + timedelta(days=2)
    out["trips_sat"] = count(sat).reindex(out.index).fillna(0)
    out["trips_sun"] = count(sun).reindex(out.index).fillna(0)
    out = out.reset_index().merge(stops[["stop_id", "x", "y"]], on="stop_id")
    out["loop"] = out.route_id.map(st.groupby("route_id").direction_id.nunique() == 1)
    summary = {"week_start": week[0].isoformat(), "weekday_trips_min": int(counts.min()),
               "agencies": len(agencies), "local_link_agencies": int(agencies.agency_name.str.contains("Local Link").sum()),
               "routes_town_rule": len(town_routes), "stops_served": len(out[["x", "y"]].round().drop_duplicates()),  # by location: ids repeat across zips
               "stop_route_dirs_ge_k": int((out.trips_min >= K).sum()),
               "has_direction_id": bool((trips.direction_id != "0").any())}
    return out, summary


def main(labels):
    out = path("derived_dir"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in labels:
        f = CFG["feeds"][label]
        t = load(f["src"])
        for series in (["large"] if f.get("large_only") else ["all", "large"]):
            stops, s = qualify(t, f["captured"], series == "large")
            assert stops.x.between(400_000, 800_000).mean() > 0.95, "stop coordinates not in Ireland"  # trust boundary
            stops.to_parquet(out / f"stops_{label}_{series}.parquet")
            rows.append({"feed": label, "series": series, "src": f["src"], **s}); print(rows[-1], flush=True)
    pd.DataFrame(rows).sort_values(["series", "feed"]).to_csv(out / "feeds.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CFG["feeds"]))
