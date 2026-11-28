"""
Small geographic helpers used by the churn features (home-to-site distance, Palo Alto residents).

Copied unchanged from the archived siting module predict-optimize/src/site_demand.py so the churn code
does not depend on the dropped predict-then-optimize work.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZCTA_FILE = ROOT / "datasets" / "external" / "census" / "2020_Gaz_zcta_national.txt"

PALO_ALTO_ZIPS = {"94301", "94302", "94303", "94304", "94306"}   # 94305 = Stanford (not the city)


def load_zcta_centroids() -> pd.DataFrame:
    """US Census 2020 ZCTA gazetteer: internal point (lat, lon) per 5-digit ZIP code."""
    z = pd.read_csv(ZCTA_FILE, sep="\t", dtype={"GEOID": str})
    z.columns = z.columns.str.strip()
    return z.rename(columns={"GEOID": "zip", "INTPTLAT": "zip_lat", "INTPTLONG": "zip_lon"}) \
            .set_index("zip")[["zip_lat", "zip_lon"]]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
