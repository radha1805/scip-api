"""NOAA SWPC archived 3-day forecasts -> Kp forecast table.

Archive (NCEI): https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast/
Files: yyyymmdd0030three_day_forecast.txt / yyyymmdd1230three_day_forecast.txt
(issued every 12 h, March 2022 onward).

Each file contains a block like:

    :Issued: 2024 May 10 1230 UTC
    NOAA Kp index breakdown May 10-May 12 2024
                 May 10       May 11       May 12
    00-03UT       2.67         8.00 (G4)    5.00 (G1)
    ...
    21-00UT       ...

Output table (one row per 3-hour bin): issue_time, valid_start, valid_end, kp
-> used by spaceweather.swpc_forecast_feature (only forecasts issued BEFORE a TLE
epoch are used, so no look-ahead).
"""
from __future__ import annotations

import glob
import os
import re

import pandas as pd

ISSUED = re.compile(r":Issued:\s*(\d{4})\s+(\w{3})\s+(\d{1,2})\s+(\d{4})\s*UTC")
ROW = re.compile(r"^\s*(\d{2})-(\d{2})UT\s+(.*)$")
DAYHDR = re.compile(r"([A-Z][a-z]{2})\s+(\d{1,2})")
NUM = re.compile(r"(\d+\.\d+)")


def parse_three_day_forecast(text: str) -> pd.DataFrame:
    m = ISSUED.search(text)
    if not m:
        raise ValueError("no :Issued: line")
    y, mon, d, hm = m.groups()
    issue = pd.Timestamp(f"{y} {mon} {d} {hm[:2]}:{hm[2:]}")

    lines = text.splitlines()
    try:
        k = next(i for i, l in enumerate(lines) if "Kp index breakdown" in l)
    except StopIteration:
        raise ValueError("no Kp breakdown block")
    # first non-empty line after the title holds the three day labels
    j = k + 1
    while not lines[j].strip():
        j += 1
    days = DAYHDR.findall(lines[j])[:3]
    dates = []
    for mon_s, day_s in days:
        dt = pd.Timestamp(f"{issue.year} {mon_s} {day_s}")
        if dt < issue - pd.Timedelta(days=200):  # Dec -> Jan rollover
            dt = dt.replace(year=issue.year + 1)
        dates.append(dt)

    rows = []
    for line in lines[j + 1:j + 12]:
        r = ROW.match(line)
        if not r:
            if rows:
                break
            continue
        h0 = int(r.group(1))
        vals = [float(v) for v in NUM.findall(r.group(3))][:len(dates)]
        for dt, kp in zip(dates, vals):
            start = dt + pd.Timedelta(hours=h0)
            rows.append((issue, start, start + pd.Timedelta(hours=3), kp))
    if not rows:
        raise ValueError("no Kp rows parsed")
    return pd.DataFrame(rows, columns=["issue_time", "valid_start", "valid_end", "kp"])


def build_forecast_table(folder: str, out_csv: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(folder, "**", "*three_day_forecast.txt"),
                             recursive=True))
    parts, bad = [], 0
    for f in files:
        try:
            with open(f, errors="ignore") as fh:
                parts.append(parse_three_day_forecast(fh.read()))
        except ValueError:
            bad += 1
    if not parts:
        raise ValueError(f"No forecasts parsed from {folder}")
    df = pd.concat(parts, ignore_index=True).drop_duplicates()
    df = df.sort_values(["issue_time", "valid_start"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"parsed {len(files) - bad}/{len(files)} files -> {len(df)} rows -> {out_csv}")
    return df
