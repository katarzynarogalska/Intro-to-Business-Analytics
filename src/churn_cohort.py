"""
Churn cohort and labels (exploratory component, Section IV).
Plan: docs/exploratory_component_blueprint_ev_driver_churn_prediction_retention_targeting.md

Definitions
  - sessions      Level 2, known User ID (not "missing" / "0"), all years (history is needed for tenure)
  - snapshot T0   a calendar day; everything up to the END of T0 is "observed"
                  (Start Date < T0 + 1 day), the outcome window starts at T0 + 1 day
  - client        more than 5 (>= MIN_LIFETIME = 6) Level 2 sessions in all history up to T0
                  (counted only up to T0, so the filter uses no future data)
  - cohort        clients who are still active: >= N_MIN sessions in the 180 days up to T0
  - churned (y=1) no session in the W days after T0; W = 180 (main), 365 (sensitivity check)

"Never seen again" is not used as the label: it depends on how much data is left after T0
(censoring) and labelling a training snapshot would need data from the test period (leakage).
`return_after_absence` gives the numbers that justify W = 180 in the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.periods import COVID_START

OBS_DAYS = 180
N_MIN = 2
MIN_LIFETIME = 6        # "clients": more than 5 sessions up to T0
DAY = pd.Timedelta(days=1)

# Main design (W = 180): 4 training snapshots, out-of-time test
DESIGNS = {
    180: {"train": ["2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31"], "test": "2019-06-30"},
    365: {"train": ["2018-03-15"], "test": "2019-03-15"},      # sensitivity check, ends before COVID
}

SESSION_COLS = ["User ID", "Start Date", "site", "Station Name", "Energy (kWh)", "Fee",
                "total_duration_sec", "charging_duration_sec", "idle_seconds", "Ended By",
                "Driver Postal Code", "GHG Savings (kg)"]


def churn_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Level 2 sessions with a known User ID, sorted by user and start time."""
    s = df.loc[(df["Port Type"] == "Level 2") & ~df["User ID"].isin(["missing", "0", "nan"]), SESSION_COLS]
    return s.sort_values(["User ID", "Start Date"]).reset_index(drop=True)


def obs_end(t0) -> pd.Timestamp:
    """Exclusive end of the observed period (end of day T0)."""
    return pd.Timestamp(t0) + DAY


def window(s: pd.DataFrame, start, end) -> pd.DataFrame:
    return s[(s["Start Date"] >= start) & (s["Start Date"] < end)]


def active_users(s: pd.DataFrame, t0, obs_days: int = OBS_DAYS, n_min: int = N_MIN,
                 min_lifetime: int = MIN_LIFETIME) -> pd.Index:
    """The snapshot cohort: clients (>= min_lifetime sessions up to T0) with >= n_min sessions in the last obs_days."""
    end = obs_end(t0)
    recent = window(s, end - pd.Timedelta(days=obs_days), end)["User ID"].value_counts()
    lifetime = s.loc[s["Start Date"] < end, "User ID"].value_counts()
    ok = recent[recent >= n_min].index
    ok = ok[lifetime.reindex(ok).to_numpy() >= min_lifetime]
    return ok.sort_values()


def churn_labels(s: pd.DataFrame, t0, users: pd.Index, w: int) -> pd.Series:
    """1 = no session in (T0, T0 + W], 0 = at least one."""
    start = obs_end(t0)
    returned = set(window(s, start, start + pd.Timedelta(days=w))["User ID"])
    return pd.Series([int(u not in returned) for u in users], index=users, name="churn")


def check_design(w: int, design: dict | None = None) -> None:
    """Assert there is no label leakage: every training outcome window closes before the test T0,
    and the test outcome window closes before COVID."""
    design = design or DESIGNS[w]
    test_start = obs_end(design["test"])
    for t0 in design["train"]:
        label_end = obs_end(t0) + pd.Timedelta(days=w)
        assert label_end <= test_start, f"training snapshot {t0} (W={w}) overlaps the test period"
    assert obs_end(design["test"]) + pd.Timedelta(days=w) <= COVID_START, f"W={w} test window reaches COVID"


def build_snapshots(s: pd.DataFrame, t0s, w: int) -> pd.DataFrame:
    """One row per (User ID, T0) in the active cohort, with the churn label."""
    rows = []
    for t0 in t0s:
        users = active_users(s, t0)
        y = churn_labels(s, t0, users, w)
        rows.append(pd.DataFrame({"User ID": users, "t0": pd.Timestamp(t0), "churn": y.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def cohort_summary(snapshots: pd.DataFrame) -> pd.DataFrame:
    return snapshots.groupby("t0").agg(active_users=("User ID", "size"), churn_rate=("churn", "mean"))


def return_after_absence(s: pd.DataFrame, t0, horizons=(60, 180, 365),
                         end: str | pd.Timestamp = "2021-01-01") -> pd.DataFrame:
    """For the active cohort at T0: share labelled churned at each horizon, and the share of those
    churners who still come back later (before `end`). Also the 'never seen again before `end`' rate."""
    users = active_users(s, t0)
    start = obs_end(t0)
    end = pd.Timestamp(end)
    ever = set(window(s, start, end)["User ID"])
    out = {}
    for w in horizons:
        cut = start + pd.Timedelta(days=w)
        seen = set(window(s, start, cut)["User ID"])
        churners = [u for u in users if u not in seen]
        later = set(window(s, cut, end)["User ID"])
        out[w] = {"churn_rate": len(churners) / len(users),
                  "share_of_churners_returning": np.mean([u in later for u in churners])}
    res = pd.DataFrame(out).T.rename_axis("W_days")
    res.attrs["never_again_rate"] = np.mean([u not in ever for u in users])
    return res


def never_again_by_cutoff(s: pd.DataFrame, t0s, cutoffs: dict[str, str]) -> pd.DataFrame:
    """Share of the active cohort never seen again before each data cut-off (shows the censoring problem)."""
    rows = {}
    for t0 in t0s:
        users = active_users(s, t0)
        start = obs_end(t0)
        row = {}
        for name, c in cutoffs.items():
            seen = set(window(s, start, pd.Timestamp(c))["User ID"])
            row[name] = np.mean([u not in seen for u in users])
        rows[pd.Timestamp(t0)] = row
    return pd.DataFrame(rows).T.rename_axis("t0")


DROP_THRESHOLD = 0.5


def drop_snapshots(s: pd.DataFrame, t0s, w: int, threshold: float = DROP_THRESHOLD,
                   obs_days: int = OBS_DAYS) -> pd.DataFrame:
    """Snapshot table with the SHARP-DROP target (same cohort as `build_snapshots`).

    kwh_before   kWh in the obs_days up to T0
    kwh_expected kwh_before scaled to the W-day outcome window (x W / obs_days)
    kwh_after    kWh in (T0, T0 + W]
    churn        TARGET COLUMN (name kept so churn_models works unchanged):
                 1 = sharp drop, kwh_after < threshold * kwh_expected (includes full churn)
    full_churn   1 = no session at all in (T0, T0 + W] (the v1/v2 label, for comparison)
    kwh_lost     max(kwh_expected - kwh_after, 0): the energy the city actually lost from this client
    """
    rows = []
    for t0 in t0s:
        users = active_users(s, t0, obs_days)
        end = obs_end(t0)
        before = window(s, end - pd.Timedelta(days=obs_days), end).groupby("User ID")["Energy (kWh)"].sum()
        after = window(s, end, end + pd.Timedelta(days=w)).groupby("User ID")["Energy (kWh)"].sum()
        before, after = before.reindex(users, fill_value=0.0), after.reindex(users, fill_value=0.0)
        expected = before * w / obs_days
        rows.append(pd.DataFrame({
            "User ID": users, "t0": pd.Timestamp(t0),
            "churn": (after < threshold * expected).astype(int).to_numpy(),
            "full_churn": (after == 0).astype(int).to_numpy(),
            "kwh_before": before.to_numpy(), "kwh_expected": expected.to_numpy(), "kwh_after": after.to_numpy(),
            "kwh_lost": (expected - after).clip(lower=0).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


HEAVY_SHARE = 0.25


def heavy_filter(snapshots: pd.DataFrame, share: float = HEAVY_SHARE) -> pd.DataFrame:
    """Heavy users: the top `share` of the cohort by kWh in the 180 days up to T0, ranked WITHIN each
    snapshot (causal: uses only kwh_before). Input = output of drop_snapshots."""
    rank = snapshots.groupby("t0")["kwh_before"].rank(pct=True, method="first")
    return snapshots[rank > 1 - share].reset_index(drop=True)


def inter_session_gaps(s: pd.DataFrame, start="2018-01-01", end="2019-01-01") -> pd.Series:
    """Days between consecutive sessions of the same user, both sessions inside [start, end)."""
    w = window(s, pd.Timestamp(start), pd.Timestamp(end))
    return (w.groupby("User ID")["Start Date"].diff().dt.total_seconds() / 86400).dropna()
