"""
Analysis periods, defined once so every notebook uses the same window.

Post-fee, pre-COVID window (used for the siting model, see fee_ranking_test.ipynb):
  - fee introduced 2017-08-01 (verified in the data: paid share 0% on 31 Jul -> 95% on 1 Aug)
  - August 2017 is a buffer month (drivers adjusting to the fee) and is excluded
  - COVID: sessions collapse from mid-March 2020; the window ends with February 2020 (whole months)
  - sessions are assigned by their start time
"""

from __future__ import annotations

import pandas as pd

FEE_DATE = pd.Timestamp("2017-08-01")
POST_FEE_START = pd.Timestamp("2017-09-01")     # after the August 2017 buffer month
POST_FEE_END = pd.Timestamp("2020-03-01")       # exclusive: last day included is 2020-02-29
COVID_START = pd.Timestamp("2020-03-16")

# Siting model window: two full calendar years under the fee, before COVID (no seasonal imbalance)
SITING_START = pd.Timestamp("2018-01-01")
SITING_END = pd.Timestamp("2020-01-01")         # exclusive: last day included is 2019-12-31


def filter_post_fee(df: pd.DataFrame, port_type: str | None = "Level 2",
                    start: pd.Timestamp = POST_FEE_START, end: pd.Timestamp = POST_FEE_END) -> pd.DataFrame:
    """Sessions that start in [start, end); optionally only one port type (default Level 2)."""
    out = df[(df["Start Date"] >= start) & (df["Start Date"] < end)]
    if port_type is not None:
        out = out[out["Port Type"] == port_type]
    return out.reset_index(drop=True)
