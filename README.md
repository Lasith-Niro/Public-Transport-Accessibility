# Rural public transport coverage in Ireland from archived GTFS timetables

This package is the analysis code for:

Niroshan, L.; Edirisinghe, S. *Monitoring progress towards Ireland's rural public transport accessibility target using archived GTFS timetables, 2020–2026.* Spatio-Temporal Intelligence (submitted).

It measures the Connecting Ireland target: the share of people who live near a public transport service with at least three return trips each weekday to a town. The inputs are archived national timetables (GTFS), Census 2022 Small Areas and OpenStreetMap. The outputs are coverage by Small Area, feed date, coverage rule and catchment distance, plus the tables and figures in the paper.

## Requirements

Python 3.12. The code was run with these versions:

```
pip install pandas==3.1.2 geopandas==1.2.1 shapely==2.2.0 numpy==2.5.5 scipy==1.18.1 \
    osmium==4.3.2 pyproj==3.8.0 pyogrio==0.13.0 pyarrow==26.0.1 PyYAML==6.0.4 \
    matplotlib==3.11.2 Flask==3.1.3
```

`pdftotext` (Poppler) is needed once, to extract text from the NTA review PDFs.

All commands run from the project root (the folder that holds `config.yaml`), for example `python -m mobility.gtfs`.

## Configuration

Every path and parameter is in `config.yaml` in the project root:

- `feeds`: each feed label (`YYYY-MM`), its source file or folder under `gtfs_dir`, its capture date, and `large_only` for feeds that hold only the large operators;
- `baseline`: the baseline feed of each series (`all`, `large`);
- `min_return_trips` (3), `walk_m` (400, 800; the first is the headline), `curve_m` (catchment curve distances);
- time windows: `morning`, `afternoon` (usable rule), `workday_out`, `workday_back` (workday rule);
- `week_floor` (0.9): reference week rule;
- `crs_metric`: EPSG:2157 (Irish Transverse Mercator); all distances are computed in metres in this CRS.

## Input data

Put these under `data/` (git-ignored). File names must match `config.yaml` and the code.

| Input | Location | Source |
|---|---|---|
| Per-operator GTFS files for 2020-12, 2022-09, 2025-04 | `data/gtfs/<YYYY-MM>/` | Internet Archive, downloaded by `mobility.fetch` |
| National GTFS files (`google_transit_combined_*`, `GTFS_Realtime_*`, `GTFS_All_*`) | `data/gtfs/` | Internet Archive captures listed in `data/gtfs/wayback.txt` (retrieve each from `https://web.archive.org/web/<timestamp>id_/<url>`), and the current `GTFS_All.zip` from Transport for Ireland |
| Census 2022 Small Area statistics with urban–rural class | `data/census2022/SAPS_2022_Small_Area_UR_171024.csv` | Central Statistics Office |
| Small Area boundaries, generalised 20 m | `data/census2022/sa2022_gen20m.geojson` | Tailte Éireann / CSO Census 2022 boundaries |
| Urban area boundaries, generalised 20 m | `data/census2022/urban_areas2022_gen20m.geojson` | Tailte Éireann / CSO Census 2022 boundaries |
| OpenStreetMap extract, Ireland and Northern Ireland, 1 January 2026 | path in `buildings_pbf` | Geofabrik |
| Text of the NTA Phase 1–3 implementation reviews | `data/nta/*.txt` | NTA PDFs, converted with `pdftotext -layout` |

All of the archived GTFS files are also in `gtfs_archive.zip` in the Zenodo dataset. Unzip it into `data/gtfs/` to skip the download step.

## Pipeline

Run the modules in this order. Each one reads the outputs of the steps before it.

| Step | Command | Does | Writes |
|---|---|---|---|
| 1 | `python -m mobility.fetch` | Downloads the per-operator files for the months in `fetch_months` (last capture in each month) | `data/gtfs/<YYYY-MM>/` |
| 2 | `python -m mobility.areas` | Joins census statistics to Small Areas; allocates each Small Area's population equally to the OpenStreetMap buildings that could be dwellings | `data/derived_mobility/areas.parquet`, `residents.parquet`; `results/areas_web.geojson` |
| 3 | `python -m mobility.network` | Builds the pedestrian network from OpenStreetMap ways | `data/derived_mobility/walk.npz` |
| 4 | `python -m mobility.gtfs [label ...]` | Picks each feed's reference week and counts trips per stop, route and direction, for the all-operator and large-operator series | `data/derived_mobility/stops_<label>_<series>.parquet`, `feeds.csv` |
| 5 | `python -m mobility.coverage` | Applies every coverage rule at every catchment, straight-line and network | `results/coverage_sa.parquet`, `coverage.csv`, `catchment_curve.csv`, `change.csv` |
| 6 | `python -m mobility.validate` | Compares coverage near the routes listed in the NTA reviews with coverage elsewhere | `results/validation_routes.csv`, `validation.csv` |
| 7 | `python -m mobility.sensitivity` | Recomputes the headline under method variants (resident placement, reference week, town size, missing operators) | `results/sensitivity.csv` |
| 8 | `python -m mobility.equity` | Regresses Small Area change in coverage on urban–rural class, car-free households and baseline coverage | `results/equity.csv` |
| 9 | `python -m mobility.figures` | Draws the paper figures and tables, and the graphical abstract | `paper/figures/*.png`, `paper/tables.md` |
| – | `python -m mobility.package` | Builds the Zenodo upload set, with checksums | `data/zenodo/` |

`mobility.gtfs` takes feed labels, so a single feed can be processed on its own, for example `python -m mobility.gtfs 2025-04`. Start with one feed as a smoke test before running them all.

Step 5 is the slow one: coverage for all feeds, rules and both distance types takes about 30 minutes on a laptop, most of it in the network catchments. Loading the walking network takes under a minute.

The rules computed in step 5 are listed and defined in the docstring of `mobility/coverage.py` and in the paper (Section 2.5).

## Checks

`coverage.py`, `network.py` and `equity.py` each run a small `_selfcheck()` with assertions on import: a toy timetable for the coverage rules, an L-shaped street for network distances, and simulated data with a known slope for the weighted regression with clustered standard errors. A failing check stops the run. `areas.py` asserts that the allocated population sums to the Census 2022 total, and `package.py` checks the shares and population totals before writing.

## Viewer

```
python mobility/app/app.py
```

This opens a map at http://127.0.0.1:5051 with coverage and change by Small Area for every series, rule, catchment and feed. It reads only `results/`, so run steps 1–5 first.

## Licence

MIT (2026)