"""TLE history loading (Space-Track gp_history JSON/CSV or plain 2LE/3LE text)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sgp4.api import Satrec

MU = 398600.4418  # km^3/s^2
RE = 6378.137


@dataclass
class TLERecord:
    norad: int
    epoch: pd.Timestamp
    line1: str
    line2: str

    def satrec(self) -> Satrec:
        return Satrec.twoline2rv(self.line1, self.line2)


def _epoch_from_satrec(s: Satrec) -> pd.Timestamp:
    jd = s.jdsatepoch + s.jdsatepochF
    return pd.Timestamp((jd - 2440587.5) * 86400.0, unit="s")


def parse_tle_text(text: str) -> list[TLERecord]:
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    out, i = [], 0
    while i < len(lines) - 1:
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            l1, l2 = lines[i], lines[i + 1]
            s = Satrec.twoline2rv(l1, l2)
            out.append(TLERecord(int(s.satnum), _epoch_from_satrec(s), l1, l2))
            i += 2
        else:
            i += 1
    return out


def parse_spacetrack_json(text: str) -> list[TLERecord]:
    out = []
    for r in json.loads(text):
        l1, l2 = r["TLE_LINE1"], r["TLE_LINE2"]
        s = Satrec.twoline2rv(l1, l2)
        out.append(TLERecord(int(s.satnum), _epoch_from_satrec(s), l1, l2))
    return out


def load_tles(path: str) -> pd.DataFrame:
    with open(path) as f:
        text = f.read()
    recs = parse_spacetrack_json(text) if text.lstrip().startswith("[") else parse_tle_text(text)
    df = pd.DataFrame([r.__dict__ for r in recs])
    if df.empty:
        raise ValueError(f"No TLEs parsed from {path}")
    df = df.sort_values(["norad", "epoch"])
    # drop duplicate epochs (re-issued TLEs); keep the latest issued
    df = df.drop_duplicates(["norad", "epoch"], keep="last").reset_index(drop=True)
    return df


def element_features(s: Satrec) -> dict:
    """Mean-element features available at TLE epoch."""
    n = s.no_kozai / 60.0  # rad/s
    a = (MU / n**2) ** (1.0 / 3.0)
    return {
        "bstar": s.bstar,
        "ecc": s.ecco,
        "incl_deg": np.degrees(s.inclo),
        "mean_motion_revday": s.no_kozai * 1440.0 / (2 * np.pi),
        "ndot": s.ndot,
        "perigee_alt_km": a * (1 - s.ecco) - RE,
        "apogee_alt_km": a * (1 + s.ecco) - RE,
    }
