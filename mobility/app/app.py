"""Viewer for rural public transport coverage. Run: .venv/bin/python mobility/app/app.py  (http://127.0.0.1:5051)"""
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mobility import CFG, path  # noqa: E402

RES = path("results_dir")
app = Flask(__name__)


@lru_cache(1)
def cov():
    return pd.read_parquet(RES / "coverage_sa.parquet")


def arg(name, kind=str):
    v = request.args.get(name)
    if v is None:
        abort(400, f"missing {name}")
    try:
        return kind(v)
    except ValueError:
        abort(400, f"bad {name}")


def pick(d):
    """Rows for the requested series, walk distance and rule."""
    return d[(d.series == arg("series")) & (d.walk_m == arg("walk", int)) & (d.rule == arg("rule"))]


@app.get("/")
def index():
    return send_from_directory(Path(__file__).parent, "index.html")


@app.get("/api/meta")
def meta():
    d = cov()
    return jsonify(feeds={s: sorted(d[d.series == s].feed.unique()) for s in d.series.unique()},
                   walks=sorted(map(int, d.walk_m.unique())), rules=sorted(d.rule.unique()),
                   baseline=CFG["baseline"])


@app.get("/api/areas")
def areas():
    return send_file(RES / "areas_web.geojson", mimetype="application/geo+json")


@app.get("/api/values")
def values():
    """Share of residents covered per Small Area (0-100); mode=change gives points since the series baseline."""
    d, feed = pick(cov()), arg("feed")
    cur = d[d.feed == feed].set_index("sa").share
    if cur.empty:
        abort(404, "no data for this feed and series")
    if request.args.get("mode", "level") == "change":
        cur = cur - d[d.feed == CFG["baseline"][arg("series")]].set_index("sa").share
    return jsonify((cur.astype(float) * 100).round(1).to_dict())


@app.get("/api/groups")
def groups():
    a = pick(pd.read_csv(RES / "coverage.csv"))
    return jsonify(a[["group", "feed", "pop_share", "hh_nocar_share"]].to_dict(orient="records"))


@app.get("/api/sa/<sa>")
def small_area(sa):
    d = pick(cov())
    d = d[d.sa == sa]
    return jsonify(d.assign(pct=(d.share.astype(float) * 100).round(1))[["feed", "pct"]].to_dict(orient="records"))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5051)
