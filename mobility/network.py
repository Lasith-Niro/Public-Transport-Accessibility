"""Walking network from OpenStreetMap, and network-distance catchments around stops.

Usage: python -m mobility.network     (builds data/derived_mobility/walk.npz from the buildings snapshot)
WalkNet has the same query_ball_point(xy, r) call as a cKDTree of residents, so mobility.coverage can swap
straight-line catchments for network ones without other changes.
"""
import numpy as np
import osmium
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from mobility import CFG, path

# everything a pedestrian may use; motorways and closed or private ways are left out
WALK = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary",
        "tertiary_link", "unclassified", "residential", "living_street", "service", "road", "track",
        "footway", "path", "pedestrian", "steps", "cycleway", "bridleway"}
TO_ITM = Transformer.from_crs("EPSG:4326", CFG["crs_metric"], always_xy=True)


def extract():
    u, v, lon_u, lat_u, lon_v, lat_v = [], [], [], [], [], []
    fp = osmium.FileProcessor(str(path("buildings_pbf"))).with_locations().with_filter(osmium.filter.KeyFilter("highway"))
    for o in fp:
        if not o.is_way():
            continue
        t = o.tags
        if t.get("highway") not in WALK or t.get("area") == "yes" or t.get("foot") == "no" or \
                (t.get("access") in ("private", "no") and t.get("foot") not in ("yes", "designated", "permissive")):
            continue
        locs = [(n.ref, n.lon, n.lat) for n in o.nodes if n.location.valid()]
        for a, b in zip(locs, locs[1:]):
            u.append(a[0]); v.append(b[0]); lon_u.append(a[1]); lat_u.append(a[2]); lon_v.append(b[1]); lat_v.append(b[2])
    ux, uy = TO_ITM.transform(np.array(lon_u), np.array(lat_u))
    vx, vy = TO_ITM.transform(np.array(lon_v), np.array(lat_v))
    np.savez_compressed(path("derived_dir", "walk.npz"), u=np.array(u, np.int64), v=np.array(v, np.int64),
                        ux=ux, uy=uy, vx=vx, vy=vy, length=np.hypot(ux - vx, uy - vy))
    print(f"walk segments={len(u):,} km={np.hypot(ux - vx, uy - vy).sum() / 1000:,.0f}")


def graph(r):
    """Undirected CSR graph and node coordinates from segment arrays (parallel segments: shortest kept)."""
    refs, inv = np.unique(np.concatenate([r["u"], r["v"]]), return_inverse=True)
    m = len(r["u"])
    a, b = inv[:m], inv[m:]
    xy = np.zeros((len(refs), 2))
    xy[a] = np.c_[r["ux"], r["uy"]]
    xy[b] = np.c_[r["vx"], r["vy"]]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * len(refs) + hi
    order = np.lexsort((r["length"], key))
    first = order[np.r_[True, key[order][1:] != key[order][:-1]]]  # csr_matrix would sum duplicates
    first = first[lo[first] != hi[first]]
    lo, hi, w = lo[first], hi[first], r["length"][first]
    g = csr_matrix((np.r_[w, w], (np.r_[lo, hi], np.r_[hi, lo])), shape=(len(refs), len(refs)))
    return g, xy


class WalkNet:
    """Residents within a walking distance of a point, along the network.

    Distance = straight leg from the point to its nearest node + network path + straight leg from the
    resident's nearest node to the resident. Only nodes within r (straight line) of the point are searched:
    any path of length <= r stays inside that disc, so the restriction is exact.
    shortcut: points snap to the nearest node, not the nearest edge; long straight rural segments add up to
    half a segment of error, upgrade by splitting edges at snap points if that matters.
    """

    def __init__(self, res_xy, g=None, node_xy=None):
        if g is None:
            g, node_xy = graph(np.load(path("derived_dir", "walk.npz")))
        self.g, self.node_xy = g, node_xy
        self.nodes = cKDTree(node_xy)
        self.res = cKDTree(res_xy)
        self.res_d, self.res_node = self.nodes.query(res_xy)
        self.memo = {}  # stops repeat across feeds

    def query_ball_point(self, xy, r):
        key = (tuple(xy), r)
        if key not in self.memo:
            self.memo[key] = self._reach(xy, r)
        return self.memo[key]

    def _reach(self, xy, r):
        d0, n0 = self.nodes.query(xy)
        cand = np.asarray(self.res.query_ball_point(xy, r), dtype=np.int64)
        if d0 > r or len(cand) == 0:
            return np.zeros(0, np.int32)
        idx = np.sort(np.asarray(self.nodes.query_ball_point(xy, r), dtype=np.int64))
        sub = self.g[idx][:, idx]
        dist = dijkstra(sub, indices=int(np.searchsorted(idx, n0)), limit=r - d0)
        pos = np.searchsorted(idx, self.res_node[cand]).clip(0, len(idx) - 1)
        inside = idx[pos] == self.res_node[cand]
        total = np.where(inside, d0 + dist[pos] + self.res_d[cand], np.inf)
        return cand[total <= r].astype(np.int32)


def _selfcheck():
    """L-shaped street 0-(0,0) to 1-(300,0) to 2-(300,300); resident at (300,300) is 424 m away in a line, 600 m on foot."""
    r = {"u": np.array([0, 1]), "v": np.array([1, 2]), "ux": np.array([0., 300.]), "uy": np.array([0., 0.]),
         "vx": np.array([300., 300.]), "vy": np.array([0., 300.]), "length": np.array([300., 300.])}
    g, xy = graph(r)
    w = WalkNet(np.array([[300., 300.], [100., 0.]]), g, xy)
    assert w.query_ball_point((0, 0), 400).tolist() == [1] and sorted(w.query_ball_point((0, 0), 650)) == [0, 1]


_selfcheck()

if __name__ == "__main__":
    extract()
