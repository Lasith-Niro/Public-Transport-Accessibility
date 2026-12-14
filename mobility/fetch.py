"""Download archived TFI timetable feeds from the Internet Archive.

Usage: python -m mobility.fetch
For each month in config `fetch_months`, takes the last capture in that month of every per-operator file
(google_transit_*.zip before 2024, Data/GTFS_*.zip after) and saves the original bytes to data/gtfs/<YYYY-MM>/.
National files (combined, GTFS_All, GTFS_Realtime) are excluded here and fetched one by one (see wayback.txt).
"""
import json
import time
import urllib.request

from mobility import CFG, path

NATIONAL = ("combined", "gtfs_all", "gtfs_realtime")
CDX = ("https://web.archive.org/cdx/search/cdx?url=transportforireland.ie/transitData/&matchType=prefix"
       "&output=json&fl=timestamp,original,length&filter=statuscode:200")


def get(url, dest=None, tries=4):
    """Fetch with back-off: the archive rate-limits bursts of requests."""
    for i in range(tries):
        try:
            return urllib.request.urlretrieve(url, dest) if dest else urllib.request.urlopen(url).read()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(15 * (i + 1))


def main():
    rows = json.loads(get(CDX))[1:]
    for month in CFG["fetch_months"]:
        ym = month.replace("-", "")
        last = {}
        for t, o, _ in rows:
            name = o.split("?")[0].rsplit("/", 1)[-1].lower()
            if t.startswith(ym) and name.startswith(("google_transit_", "gtfs_")) and name.endswith(".zip") \
                    and not any(n in name for n in NATIONAL):
                last[name] = max(last.get(name, (t, o)), (t, o))
        out = path("gtfs_dir", month)
        out.mkdir(parents=True, exist_ok=True)
        for name, (t, o) in sorted(last.items()):
            f = out / f"{name[:-4]}_{t[:8]}.zip"
            if not f.exists():
                get(f"https://web.archive.org/web/{t}id_/{o}", f)
            print(month, f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
