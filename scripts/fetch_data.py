"""Download real data (run on your own machine).

  python scripts/fetch_data.py --sw
  python scripts/fetch_data.py --swpc --start 2023-01-01 --end 2025-12-31
  SPACETRACK_USER=you@x.com SPACETRACK_PASS=... python scripts/fetch_data.py \
      --tle --norad 25544,48274,44713 --start 2023-01-01 --end 2025-12-31

Space-Track terms: max ~30 requests/min, 300/hour; this script sleeps between calls.
Choose LEO objects below ~600 km (drag-sensitive), mix of Starlink, ISS, debris, cubesats.
"""
import argparse
import os
import time
import urllib.parse
import sys
import urllib.request
from http.cookiejar import CookieJar

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SWPC_ARCHIVE = ("https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/"
                "daily_reports/3day_forecast/")
SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"
ST = "https://www.space-track.org"


def fetch_sw(out="data/SW-All.csv"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    urllib.request.urlretrieve(SW_URL, out)
    print("saved", out)


def fetch_swpc(start, end, out_dir="data/swpc_3day", root=SWPC_ARCHIVE):
    """Crawl the NCEI archive (follows sub-folders) and download every
    *three_day_forecast.txt whose date is in [start, end]."""
    import re
    os.makedirs(out_dir, exist_ok=True)
    s, e = start.replace("-", ""), end.replace("-", "")
    todo, seen, n = [root], set(), 0
    while todo:
        url = todo.pop()
        if url in seen:
            continue
        seen.add(url)
        try:
            html = urllib.request.urlopen(url, timeout=60).read().decode(errors="ignore")
        except Exception as ex:  # noqa: BLE001
            print("skip", url, ex)
            continue
        for href in re.findall(r'href="([^"?#]+)"', html):
            full = urllib.parse.urljoin(url, href)
            if not full.startswith(root) or full == url:
                continue
            if href.endswith("/"):
                todo.append(full)
            elif href.endswith("three_day_forecast.txt"):
                d = os.path.basename(href)[:8]
                dest = os.path.join(out_dir, os.path.basename(href))
                if s <= d <= e and not os.path.exists(dest):
                    urllib.request.urlretrieve(full, dest)
                    n += 1
                    if n % 100 == 0:
                        print(f"{n} files...")
    print(f"downloaded {n} forecast files -> {out_dir}")
    from scip_core.swpc import build_forecast_table
    build_forecast_table(out_dir, "data/swpc_kp_forecast.csv")


def fetch_tles(norads, start, end, out="data/tle_history.txt"):
    user, pw = os.environ["SPACETRACK_USER"], os.environ["SPACETRACK_PASS"]
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
    data = urllib.parse.urlencode({"identity": user, "password": pw}).encode()
    opener.open(f"{ST}/ajaxauth/login", data).read()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for i in range(0, len(norads), 20):
            ids = ",".join(norads[i:i + 20])
            q = (f"{ST}/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{ids}"
                 f"/EPOCH/{start}--{end}/orderby/NORAD_CAT_ID,EPOCH/format/tle")
            txt = opener.open(q).read().decode()
            f.write(txt.strip() + "\n")
            print(f"batch {i // 20 + 1}: {txt.count(chr(10)) // 2} TLEs")
            time.sleep(3)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sw", action="store_true")
    ap.add_argument("--tle", action="store_true")
    ap.add_argument("--swpc", action="store_true", help="archived NOAA 3-day Kp forecasts")
    ap.add_argument("--norad", default="")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2025-12-31")
    a = ap.parse_args()
    if a.sw:
        fetch_sw()
    if a.swpc:
        fetch_swpc(a.start, a.end)
    if a.tle:
        fetch_tles([x.strip() for x in a.norad.split(",") if x.strip()], a.start, a.end)
