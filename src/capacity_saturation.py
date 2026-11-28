"""
Capacity saturation per site: how often are ALL plugs of a site taken, and is that because
cars are charging or because finished cars are still plugged in (idle / "hoarding")?

Input: the cleaned dataframe returned by `preprocess()` (needs the `site` column).

Method (minute resolution, local time):
  - a plug = (Station Name, Port Number); it counts as available from its first to its last
    session of the given port type (stations were added over the years, some plugs changed type)
  - occupied  = sessions plugged in at that minute    [start, start + Total Duration)
  - charging  = sessions still charging at that minute [start, start + Charging Time)
                (same assumption as hourly_grouping: charging starts at plug-in, no breaks)
  - idle      = occupied - charging
  - full      = occupied == available plugs

Caveats:
  - a plug that was broken for a while still counts as available -> share of time full is a lower bound
  - overlapping sessions on the same plug (data errors) are capped at the number of available plugs
  - drivers who found the site full are not in the data at all; the full time only shows WHEN that can happen
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ONE_MIN = pd.Timedelta(minutes=1)


def _count_active(start_idx: np.ndarray, end_idx: np.ndarray, n: int) -> np.ndarray:
    """Number of intervals [start, end) active at each minute 0..n-1."""
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, start_idx, 1)
    np.add.at(diff, end_idx, -1)
    return np.cumsum(diff[:n])


def prepare_sessions(df: pd.DataFrame, port_type: str = "Level 2") -> pd.DataFrame:
    """Sessions of one port type with plug-out and charging-end timestamps, rounded to whole minutes."""
    s = df.loc[df["Port Type"] == port_type,
               ["site", "Station Name", "Port Number", "Start Date",
                "total_duration_sec", "charging_duration_sec"]].copy()
    s["start"] = s["Start Date"].dt.floor("min")
    s["end"] = (s["Start Date"] + pd.to_timedelta(s["total_duration_sec"], unit="s")).dt.round("min")
    s["charge_end"] = (s["Start Date"] + pd.to_timedelta(s["charging_duration_sec"], unit="s")).dt.round("min")
    s["end"] = s[["end", "start"]].max(axis=1)
    s["charge_end"] = s[["charge_end", "end"]].min(axis=1)
    return s


def site_minute_state(sessions: pd.DataFrame, site: str) -> pd.DataFrame:
    """Minute-by-minute state of one site: available / occupied / charging / idle plugs and `full` flag.

    Only minutes with at least one available plug are returned.
    """
    g = sessions[sessions["site"] == site]
    t0 = g["start"].min().floor("D")
    t1 = g["end"].max().ceil("D")
    n = int((t1 - t0) / ONE_MIN)

    def idx(ts: pd.Series) -> np.ndarray:
        return ((ts - t0) // ONE_MIN).to_numpy(dtype=np.int64)

    plugs = g.groupby(["Station Name", "Port Number"]).agg(first=("start", "min"), last=("end", "max"))
    available = _count_active(idx(plugs["first"]), idx(plugs["last"]), n)
    occupied = _count_active(idx(g["start"]), idx(g["end"]), n)
    charging = _count_active(idx(g["start"]), idx(g["charge_end"]), n)

    occupied = np.minimum(occupied, available)          # overlapping sessions on one plug (data errors)
    charging = np.minimum(charging, occupied)

    state = pd.DataFrame({
        "time": pd.date_range(t0, periods=n, freq="min"),
        "available": available,
        "occupied": occupied,
        "charging": charging,
    })
    state = state[state["available"] > 0].reset_index(drop=True)
    state["idle"] = state["occupied"] - state["charging"]
    state["full"] = state["occupied"] >= state["available"]
    # full only because of idle cars: if the idle cars left, at least one plug would be free
    state["full_due_to_idle"] = state["full"] & (state["charging"] < state["available"])
    return state


def summarize(state: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate a minute state table by time keys ('year', 'day_of_week', 'hour', ...)."""
    st = state.assign(
        year=state["time"].dt.year,
        day_of_week=state["time"].dt.dayofweek,
        hour=state["time"].dt.hour,
        occupancy=state["occupied"] / state["available"],
        idle_share_when_full=np.where(state["full"], state["idle"] / state["available"], np.nan),
    )
    out = st.groupby(by).agg(
        plugs=("available", "max"),
        minutes=("available", "size"),
        mean_occupancy=("occupancy", "mean"),
        share_time_full=("full", "mean"),
        full_minutes=("full", "sum"),
        full_due_to_idle_minutes=("full_due_to_idle", "sum"),
        idle_share_when_full=("idle_share_when_full", "mean"),
    )
    out["full_hours_per_week"] = out["share_time_full"] * 168
    # of the time the site was full, how much would NOT have been full without idle cars
    out["share_of_full_due_to_idle"] = out["full_due_to_idle_minutes"] / out["full_minutes"].replace(0, np.nan)
    return out.drop(columns=["minutes", "full_due_to_idle_minutes"])


def saturation_tables(df: pd.DataFrame, port_type: str = "Level 2", min_sessions: int = 500,
                      profile_years: tuple[int, ...] = (2019,), verbose: bool = True
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (yearly, weekly_profile):

    yearly         - one row per site and year
    weekly_profile - one row per site, day of week and hour, over `profile_years`
                     (default 2019: the last full year before COVID)
    Sites with fewer than `min_sessions` sessions of this port type are skipped.
    """
    sessions = prepare_sessions(df, port_type)
    counts = sessions["site"].value_counts()
    sites = sorted(counts[counts >= min_sessions].index)
    skipped = sorted(counts[counts < min_sessions].index)
    if verbose and skipped:
        print(f"skipped (< {min_sessions} {port_type} sessions): {skipped}")

    yearly, profile = [], []
    for site in sites:
        state = site_minute_state(sessions, site)
        yearly.append(summarize(state, ["year"]).assign(site=site))
        recent = state[state["time"].dt.year.isin(profile_years)]
        if len(recent):
            profile.append(summarize(recent, ["day_of_week", "hour"]).assign(site=site))

    yearly = pd.concat(yearly).reset_index().set_index(["site", "year"])
    profile = pd.concat(profile).reset_index().set_index(["site", "day_of_week", "hour"])
    return yearly, profile
