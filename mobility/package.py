"""Build the Zenodo upload set in data/zenodo/ (data/ is git-ignored).

Usage: python -m mobility.package
Zenodo has no folders, so each part is one zip: results, small_areas, timetables_processed,
residents (ODbL, kept apart because of share-alike) and gtfs_archive (original archived bytes).
README.md (from zenodo_README.md) and config.yaml go up as loose files; SHA256SUMS.txt covers every uploaded file.
Not packaged: NTA PDFs (NTA copyright), census CSV and OSM extract (available from source),
walking network (rebuilt from the OSM extract by mobility.network).
"""
import hashlib
import shutil
import zipfile

import geopandas as gpd
import pandas as pd

from mobility import ROOT, path

OUT = ROOT / "data" / "zenodo"
RESULTS = ["coverage", "catchment_curve", "change", "sensitivity", "validation", "validation_routes", "equity"]
AREA_COLS = ["sa", "guid", "county", "nuts3", "ur", "ur_desc", "pop", "hh", "hh_nocar", "n_buildings"]


def add_csv(z, name, df):
    z.writestr(name, df.to_csv(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    der, res, gtfs = path("derived_dir"), path("results_dir"), path("gtfs_dir")

    with zipfile.ZipFile(OUT / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for n in RESULTS:
            z.write(res / f"{n}.csv", f"results/{n}.csv")
        z.write(der / "feeds.csv", "results/feeds.csv")

    areas = pd.read_parquet(der / "areas.parquet")[AREA_COLS]
    cov = pd.read_parquet(res / "coverage_sa.parquet")
    assert set(cov.sa) <= set(areas.sa) and cov.share.between(0, 1 + 1e-9).all()
    geo = gpd.read_file(res / "areas_web.geojson")[["sa", "geometry"]]
    assert len(geo) == len(areas), (len(geo), len(areas))
    with zipfile.ZipFile(OUT / "small_areas.zip", "w", zipfile.ZIP_DEFLATED) as z:
        add_csv(z, "small_areas/small_areas.csv", areas)
        add_csv(z, "small_areas/coverage_small_area.csv", cov)
        z.write(res / "areas_web.geojson", "small_areas/small_areas.geojson")

    with zipfile.ZipFile(OUT / "timetables_processed.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(der.glob("stops_*.parquet")):
            add_csv(z, f"timetables_processed/{f.stem}.csv", pd.read_parquet(f))

    r = pd.read_parquet(der / "residents.parquet")
    assert abs(r.w.sum() - areas["pop"].sum()) < 1  # weights still sum to the census total
    with zipfile.ZipFile(OUT / "residents.zip", "w", zipfile.ZIP_DEFLATED) as z:
        add_csv(z, "residents/residents.csv", r.round({"x": 2, "y": 2, "w": 6}))

    # archived feeds are already compressed: store them as they are
    with zipfile.ZipFile(OUT / "gtfs_archive.zip", "w", zipfile.ZIP_STORED) as z:
        for f in sorted(gtfs.rglob("*.zip")):
            if "bad_archive" not in f.parts:
                z.write(f, f"gtfs_archive/{f.relative_to(gtfs)}")
        z.write(gtfs / "wayback.txt", "gtfs_archive/wayback_captures.txt")

    shutil.copy(ROOT / "config.yaml", OUT / "config.yaml")
    shutil.copy(ROOT / "zenodo_README.md", OUT / "README.md")  # source kept in the repo; data/ is git-ignored
    sums = []
    for f in sorted(OUT.iterdir()):
        if f.name != "SHA256SUMS.txt":
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sums.append(f"{h.hexdigest()}  {f.name}")
            print(f"{f.stat().st_size / 1e6:9.1f} MB  {f.name}")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
