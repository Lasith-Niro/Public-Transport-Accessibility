"""Share of residents covered by a qualifying service, per Small Area, feed, walk distance and rule.

Usage: python -m mobility.coverage
Rules (a resident is covered by route R when, within the walk distance):
  official  stops of R in both directions, each with >= min_return_trips trips on every weekday
            (loop routes: one stop of R with that many trips)
  usable    a stop of R with a morning boarding in one direction and a stop of R with an afternoon
            set-down from the other direction, on every weekday (loop routes: any direction)
  official_usable  one route meets both rules
  official_4of5    official, but the trip count need only hold on 4 of the 5 weekdays
  official_sat / official_sun  official, counting trips on the Saturday / Sunday after the reference week
  workday   usable, with the early-out / evening-back windows (workday_out, workday_back in config)
  official_network / any_stop_network  official / any_stop with walking distance along OSM ways (mobility.network)
Writes results/coverage_sa.parquet, coverage.csv (by rural class) and change.csv (baseline vs later feeds),
for each operator series (all, large) produced by mobility.gtfs.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from mobility import CFG, path
from mobility.network import WalkNet

K = CFG["min_return_trips"]
GROUPS = {"All": range(1, 7), "Outside cities (2-6)": range(2, 7), "Rural (4-6)": range(4, 7)}


def near(tree, n, stops_xy, walk, cache):
    """Boolean mask of residents within walk metres of any of the given stops (neighbour lists cached)."""
    m = np.zeros(n, bool)
    for xy in map(tuple, stops_xy):
        if xy not in cache:
            cache[xy] = np.asarray(tree.query_ball_point(xy, walk), dtype=np.int32)
        m[cache[xy]] = True
    return m


def masks(s, tree, n, walk, cache, count="trips_min", am="morning", pm="afternoon"):
    """(count rule, timing rule, both on one route, any served stop) resident masks for one trip-count column
    and one pair of timing flags."""
    off, use, both = (np.zeros(n, bool) for _ in range(3))
    xy = lambda q: q[["x", "y"]].drop_duplicates().values
    for (route, loop), r in s.groupby(["route_id", "loop"]):
        ok = r[r[count] >= K]
        if loop:
            o = near(tree, n, xy(ok), walk, cache)
            u = near(tree, n, xy(r[r[am]]), walk, cache) & near(tree, n, xy(r[r[pm]]), walk, cache)
        else:
            d0, d1 = (ok[ok.direction_id == d] for d in ("0", "1"))
            o = near(tree, n, xy(d0), walk, cache) & near(tree, n, xy(d1), walk, cache)
            m = {d: near(tree, n, xy(r[r[am] & (r.direction_id == d)]), walk, cache) for d in ("0", "1")}
            a = {d: near(tree, n, xy(r[r[pm] & (r.direction_id == d)]), walk, cache) for d in ("0", "1")}
            u = (m["0"] & a["1"]) | (m["1"] & a["0"])
        off |= o; use |= u; both |= o & u  # both: the same route meets the count and the timing
    return off, use, both, near(tree, n, xy(s), walk, cache)


def covered(s, tree, n, walk, net=None):
    """Resident masks for every rule (see module docstring)."""
    cache = {}
    off, use, both, anys = masks(s, tree, n, walk, cache)
    out = {"official": off, "usable": use, "official_usable": both, "any_stop": anys,
           "official_4of5": masks(s, tree, n, walk, cache, count="trips_4of5")[0],
           "official_sat": masks(s, tree, n, walk, cache, count="trips_sat")[0],
           "official_sun": masks(s, tree, n, walk, cache, count="trips_sun")[0],
           "workday": masks(s, tree, n, walk, cache, am="early", pm="late")[1]}
    if net is not None:
        o, _, _, a = masks(s, net, n, walk, {})
        out["official_network"], out["any_stop_network"] = o, a
    return out


def main():
    res = pd.read_parquet(path("derived_dir", "residents.parquet"))
    areas = pd.read_parquet(path("derived_dir", "areas.parquet")).set_index("sa")
    tree, n = cKDTree(res[["x", "y"]].values), len(res)
    net = WalkNet(res[["x", "y"]].values) if path("derived_dir", "walk.npz").exists() else None
    sa_rows, masks = [], {}
    for label in CFG["feeds"]:
        for series in ("all", "large"):
            f = path("derived_dir", f"stops_{label}_{series}.parquet")
            if not f.exists():
                continue
            s = pd.read_parquet(f)
            for walk in CFG["walk_m"]:
                cov = covered(s, tree, n, walk, net)
                masks[(series, label, walk)] = cov
                for rule, m in cov.items():
                    share = (res.w * m).groupby(res.sa).sum() / areas["pop"]
                    sa_rows.append(pd.DataFrame({"sa": share.index, "series": series, "feed": label, "walk_m": walk,
                                                 "rule": rule, "share": share.fillna(0).values}))
                print(series, label, walk, {k: round(float((res.w * v).sum() / res.w.sum()), 4) for k, v in cov.items()},
                      flush=True)
    cov = pd.concat(sa_rows, ignore_index=True)
    out = path("results_dir"); out.mkdir(exist_ok=True)
    cov.to_parquet(out / "coverage_sa.parquet")
    aggregate(cov, areas).to_csv(out / "coverage.csv", index=False)
    change(res, masks, areas).to_csv(out / "change.csv", index=False)
    curve(res, areas, tree, n).to_csv(out / "catchment_curve.csv", index=False)


def curve(res, areas, tree, n):
    """Official-rule coverage against catchment distance, all-operator series, every feed."""
    ur = res.sa.map(areas.ur).values
    rows = []
    for label in CFG["feeds"]:
        f = path("derived_dir", f"stops_{label}_all.parquet")
        if not f.exists():
            continue
        s = pd.read_parquet(f)
        for walk in CFG["curve_m"]:
            m = masks(s, tree, n, walk, {})[0]
            for g, r in GROUPS.items():
                wt = res.w.values * np.isin(ur, list(r))
                rows.append({"feed": label, "walk_m": walk, "group": g, "share": (wt * m).sum() / wt.sum()})
            print("curve", label, walk, flush=True)
    return pd.DataFrame(rows).round(4)


def aggregate(cov, areas):
    """Population and no-car-household shares covered, by CSO class and by group."""
    d = cov.join(areas[["ur", "ur_desc", "pop", "hh", "hh_nocar"]], on="sa")
    parts = [d.assign(group=d.ur_desc)] + [d[d.ur.isin(r)].assign(group=g) for g, r in GROUPS.items()]
    d = pd.concat(parts)
    for c in ("pop", "hh", "hh_nocar"):
        d[c + "_cov"] = d.share * d[c]
    a = d.groupby(["series", "group", "feed", "walk_m", "rule"])[["pop", "pop_cov", "hh", "hh_cov", "hh_nocar", "hh_nocar_cov"]].sum()
    for c in ("pop", "hh", "hh_nocar"):
        a[c + "_share"] = a[c + "_cov"] / a[c]
    return a.reset_index().round(4)


def change(res, masks, areas):
    """Baseline vs each later feed, official rule, headline walk: gains split by whether any stop was already near."""
    walk = CFG["walk_m"][0]
    ur = res.sa.map(areas.ur).values
    rows = []
    for (series, label, w), m in masks.items():
        base = CFG["baseline"][series]
        if w != walk or label <= base:
            continue
        b = masks[(series, base, walk)]
        gain, loss = m["official"] & ~b["official"], b["official"] & ~m["official"]
        for g, r in GROUPS.items():
            wt = res.w.values * np.isin(ur, list(r))
            rows.append({"series": series, "group": g, "from": base, "to": label, "pop": wt.sum(),
                         "covered_from": (wt * b["official"]).sum(), "covered_to": (wt * m["official"]).sum(),
                         "gain_existing_stop": (wt * (gain & b["any_stop"])).sum(),
                         "gain_new_stop": (wt * (gain & ~b["any_stop"])).sum(),
                         "loss_stop_still_served": (wt * (loss & m["any_stop"])).sum(),
                         "loss_stop_gone": (wt * (loss & ~m["any_stop"])).sum()})
    return pd.DataFrame(rows).round(0)


def _selfcheck():
    """Two residents; route A has a 3-trip stop each way near resident 0 only."""
    tree = cKDTree(np.array([[0, 0], [5000, 0]], float))
    s = pd.DataFrame({"stop_id": ["a", "b"], "route_id": "A", "direction_id": ["0", "1"], "trips_min": [3, 3],
                      "trips_4of5": [3, 3], "trips_sat": [3, 0], "trips_sun": [0, 0],
                      "morning": [True, False], "afternoon": [False, True], "early": [True, False], "late": [False, False],
                      "x": [100.0, -100.0], "y": [0.0, 0.0], "loop": False})
    c = covered(s, tree, 2, 400)
    assert c["official"].tolist() == [True, False] and c["usable"].tolist() == [True, False], c
    assert c["official_sat"].tolist() == [False, False] and c["workday"].tolist() == [False, False], c
    s.loc[1, "trips_min"] = 2
    assert covered(s, tree, 2, 400)["official"].tolist() == [False, False]


_selfcheck()

if __name__ == "__main__":
    main()
