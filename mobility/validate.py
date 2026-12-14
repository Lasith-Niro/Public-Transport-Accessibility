"""Check the measured gains against the routes the NTA says it added or enhanced under Connecting Ireland.

Usage: python -m mobility.validate
Reads the route tables of the Phase 1-3 implementation reviews (text extracted with `pdftotext -layout` into
data/nta/), matches route numbers to route_short_name in the baseline and latest all-operator feeds, and
compares official-rule coverage (400 m) near those routes' stops at the two dates.
Writes results/validation_routes.csv and results/validation.csv.
"""
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from mobility import CFG, path
from mobility.coverage import GROUPS, masks

REVIEWS = {1: "Connecting-Ireland-Phase-1-Implementation-Review-2022.txt",
           2: "Connecting-Ireland-Implementation-Phase-2-Final-Web3.txt",
           3: "Connecting-Ireland-Phase-3-Implementation-Review.txt"}
CITY = "Dublin Bus|Luas|LUAS|Rail|Nitelink"  # route numbers repeat across operators; city and rail ones are not CI routes
BASE, LATEST = CFG["baseline"]["all"], max(k for k, f in CFG["feeds"].items() if not f.get("large_only"))


def nta_routes():
    """(route, launch date) pairs: a route number on the same table line as a dd/mm/yyyy launch date.
    shortcut: layout-based parsing; a number in a neighbouring column can be picked up, checked by the match rate."""
    rows = set()
    for phase, f in REVIEWS.items():
        for line in open(path("derived_dir").parent / "nta" / f, encoding="utf-8", errors="ignore"):
            d = re.search(r"\b(\d{2})/(\d{2})/(20\d{2})\b", line)
            if not d:
                continue
            rest = line[:d.start()] + " " + line[d.end():]
            for r in re.findall(r"(?<![\d/])\b(\d{2,4}[A-Z]?)\b(?![\d/])", rest):
                if not re.fullmatch(r"20\d\d", r):
                    rows.add((r, f"{d[3]}-{d[2]}-{d[1]}", phase))
    df = pd.DataFrame(sorted(rows), columns=["route", "launch", "review"])
    return df.sort_values("launch").drop_duplicates("route")  # first listed launch per route


def short_names(label):
    """route_id (with the same per-zip prefix as gtfs.load) -> route_short_name, city and rail operators dropped."""
    p = path("gtfs_dir", CFG["feeds"][label]["src"])
    out = []
    for i, zp in enumerate(sorted(p.glob("*.zip")) if p.is_dir() else [p]):
        z = zipfile.ZipFile(zp)
        r = pd.read_csv(z.open("routes.txt"), dtype=str)
        a = pd.read_csv(z.open("agency.txt"), dtype=str)
        name = r.agency_id.map(a.set_index("agency_id").agency_name) if "agency_id" in r and "agency_id" in a \
            else pd.Series(a.agency_name.iloc[0], index=r.index)
        r = r[~name.fillna("").str.contains(CITY)]
        out.append(pd.Series(r.route_short_name.str.strip().str.upper().values, index=f"{i}:" + r.route_id))
    return pd.concat(out)


def main():
    res = pd.read_parquet(path("derived_dir", "residents.parquet"))
    areas = pd.read_parquet(path("derived_dir", "areas.parquet")).set_index("sa")
    ur = res.sa.map(areas.ur).values
    tree, n, walk = cKDTree(res[["x", "y"]].values), len(res), CFG["walk_m"][0]
    stops = {lb: pd.read_parquet(path("derived_dir", f"stops_{lb}_all.parquet")) for lb in (BASE, LATEST)}
    cov = {lb: masks(s, tree, n, walk, {})[0] for lb, s in stops.items()}
    names = {lb: short_names(lb) for lb in (BASE, LATEST)}
    nta = nta_routes()
    nta = nta[(nta.launch > str(CFG["feeds"][BASE]["captured"])) & (nta.launch <= str(CFG["feeds"][LATEST]["captured"]))]
    rows, near_all = [], np.zeros(n, bool)
    for r in nta.itertuples():
        ids = names[LATEST].index[names[LATEST] == r.route]
        s = stops[LATEST][stops[LATEST].route_id.isin(ids)]
        nb = np.zeros(n, bool)
        for xy in s[["x", "y"]].drop_duplicates().values:
            nb[tree.query_ball_point(xy, walk)] = True
        near_all |= nb
        w = res.w.values * nb
        rows.append({"route": r.route, "launch": r.launch, "review": r.review,
                     f"in_{BASE}": bool((names[BASE] == r.route).any()), f"in_{LATEST}": len(ids) > 0,
                     "pop_near": w.sum(), f"covered_{BASE}": (w * cov[BASE]).sum(), f"covered_{LATEST}": (w * cov[LATEST]).sum()})
    per = pd.DataFrame(rows)
    per.round(0).to_csv(path("results_dir", "validation_routes.csv"), index=False)
    summ = []
    for g, rng in GROUPS.items():
        inn = np.isin(ur, list(rng))
        for where, m in (("near listed routes", near_all), ("elsewhere", ~near_all)):
            w = res.w.values * inn * m
            summ.append({"group": g, "where": where, "pop": w.sum(), BASE: (w * cov[BASE]).sum() / w.sum(),
                         LATEST: (w * cov[LATEST]).sum() / w.sum()})
    summ = pd.DataFrame(summ)
    gained = (res.w.values * (cov[LATEST] & ~cov[BASE]))
    summ.round(4).to_csv(path("results_dir", "validation.csv"), index=False)
    print(f"listed routes launched {BASE}..{LATEST}: {len(per)}; found in {LATEST}: {per[f'in_{LATEST}'].mean():.1%}; "
          f"already in {BASE}: {per[f'in_{BASE}'].mean():.1%}")
    print(f"share of residents who gained coverage that live near a listed route: "
          f"{(gained * near_all).sum() / gained.sum():.1%}")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
