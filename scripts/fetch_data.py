"""Download real data (run on your own machine).

  python scripts/fetch_data.py --sw
  SPACETRACK_USER=you@x.com SPACETRACK_PASS=... python scripts/fetch_data.py \
      --tle --norad 25544,48274,44713 --start 2023-01-01 --end 2025-12-31

Space-Track terms: max ~30 requests/min, 300/hour; this script sleeps between calls.
Choose LEO objects below ~600 km (drag-sensitive), mix of Starlink, ISS, debris, cubesats.
"""
import argparse
import os
import time
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar

SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"
ST = "https://www.space-track.org"


def fetch_sw(out="data/SW-All.csv"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    urllib.request.urlretrieve(SW_URL, out)
    print("saved", out)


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
    ap.add_argument("--norad", default="")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2025-12-31")
    a = ap.parse_args()
    if a.sw:
        fetch_sw()
    if a.tle:
        fetch_tles([x.strip() for x in a.norad.split(",") if x.strip()], a.start, a.end)
