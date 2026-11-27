"""
Churn features per (User ID, T0), strictly causal: only sessions with Start Date before the end of T0.
Plan: docs/exploratory_component_blueprint_ev_driver_churn_prediction_retention_targeting.md, section 3.

Groups (FEATURE_GROUPS, used for the ablation):
  recency   recency_days
  rfm       freq_30d/90d/180d, freq_velocity_30_90, gap_acceleration, mean_kwh_180d, kwh_velocity_30_90
  tenure    tenure_days, lifetime_sessions, survived_fee_transition (2011- history)
  friction  fav_site_full_exposure, displaced_rate, peak_congestion_share, hoarding_ratio_mean, server_end_share
  routine   site_hhi, n_sites_180d, weekend_share, start_hour_std, is_local_zip, home_distance_km
  (v2 experiment groups cadence / trajectory / shock: see FEATURE_GROUPS_V2 below; v1 is unchanged)

Congestion features use the minute-level `full` flag of each site (src/capacity_saturation.py),
built from ALL Level 2 sessions (also those without a User ID, because they occupy plugs too).
  - favorite site           the user's most-used site in all sessions up to T0
  - fav_site_full_exposure  mean share of time the favorite site was full in the (weekday, hour) of the
                            user's arrivals, over the 180-day window. Uses the site's general state at that
                            hour, not the arrival minute itself (at the arrival minute the user got a plug,
                            so the site was by definition not full for them).
  - displaced_rate          share of 180-day sessions at ANOTHER site that started while the favorite was full
  - peak_congestion_share   share of 180-day sessions starting weekdays 08:00-10:00 at a "busy" site
                            (full >= 10 % of weekday 08-10 time in the same window; data-derived)
Dropped (see the blueprint): fee per kWh (flat tariff), abnormal end rate (~40 error endings in 2018-19).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.capacity_saturation import prepare_sessions, site_minute_state
from src.churn_cohort import OBS_DAYS, obs_end, window
from src.periods import FEE_DATE
from src.geo import PALO_ALTO_ZIPS, haversine_km, load_zcta_centroids

FEATURE_GROUPS = {
    "recency": ["recency_days"],
    "rfm": ["freq_30d", "freq_90d", "freq_180d", "freq_velocity_30_90", "gap_acceleration",
            "mean_kwh_180d", "kwh_velocity_30_90"],
    "tenure": ["tenure_days", "lifetime_sessions", "survived_fee_transition"],
    "friction": ["fav_site_full_exposure", "displaced_rate", "peak_congestion_share",
                 "hoarding_ratio_mean", "server_end_share"],
    "routine": ["site_hhi", "n_sites_180d", "weekend_share", "start_hour_std", "is_local_zip",
                "home_distance_km"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
BUSY_FULL_SHARE = 0.10
PEAK_HOURS = (8, 9)          # sessions starting 08:00-09:59
EPS = 1e-5


# ---------------------------------------------------------------- context built once

def site_full_minutes(df: pd.DataFrame, start="2017-03-01", end="2020-01-01") -> dict[str, pd.Series]:
    """Per site: boolean Series (index = minute) telling whether every plug was occupied."""
    sessions = prepare_sessions(df, "Level 2")
    out = {}
    for site in sorted(sessions["site"].unique()):
        st = site_minute_state(sessions, site)
        st = st[(st["time"] >= start) & (st["time"] < end)]
        if len(st):
            out[site] = pd.Series(st["full"].to_numpy(), index=pd.DatetimeIndex(st["time"]), name=site)
    return out


def site_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Median latitude / longitude per site (only used for home distance, not as a key)."""
    return df.groupby("site")[["Latitude", "Longitude"]].median()


class ChurnContext:
    """Everything the feature builder needs besides the sessions (built once, reused for all T0)."""

    def __init__(self, df: pd.DataFrame):
        self.full = site_full_minutes(df)
        self.coords = site_coordinates(df)
        self.zips = load_zcta_centroids()


def _site_hour_full_share(full: dict[str, pd.Series], start, end) -> pd.DataFrame:
    """Share of time full per (site, weekday, hour) inside [start, end)."""
    rows = []
    for site, f in full.items():
        f = f[(f.index >= start) & (f.index < end)]
        if not len(f):
            continue
        g = f.groupby([f.index.day_of_week, f.index.hour]).mean()
        g.index.names = ["dow", "hour"]
        rows.append(g.rename("full_share").reset_index().assign(site=site))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- features for one snapshot

def snapshot_features(s: pd.DataFrame, t0, users, ctx: ChurnContext) -> pd.DataFrame:
    """Feature table (index = User ID) for the given users at snapshot T0.

    Extra (non-feature) columns: fav_site, kwh_90d, ghg_kg_per_kwh (for the retention economics).
    """
    end = obs_end(t0)
    start180 = end - pd.Timedelta(days=OBS_DAYS)
    users = pd.Index(users)
    hist = s[(s["Start Date"] < end) & s["User ID"].isin(users)]
    w = window(hist, start180, end).copy()
    w["dow"] = w["Start Date"].dt.day_of_week
    w["hour"] = w["Start Date"].dt.hour
    days_before = (end - w["Start Date"]).dt.total_seconds() / 86400
    out = pd.DataFrame(index=users)
    out.index.name = "User ID"
    g = w.groupby("User ID")

    # recency / frequency / energy trajectory
    out["recency_days"] = (end - g["Start Date"].max()).dt.total_seconds() / 86400
    for d in (30, 90, 180):
        out[f"freq_{d}d"] = w[days_before <= d].groupby("User ID").size()
    out[["freq_30d", "freq_90d", "freq_180d"]] = out[["freq_30d", "freq_90d", "freq_180d"]].fillna(0)
    out["freq_velocity_30_90"] = out["freq_30d"] / (out["freq_90d"] / 3 + EPS)
    gaps = g["Start Date"].diff().dt.total_seconds() / 86400
    w["gap"] = gaps
    gap_stats = w.dropna(subset=["gap"]).groupby("User ID")["gap"].agg(["last", "median", "size"])
    out["gap_acceleration"] = np.where(gap_stats["size"].reindex(users) > 1,
                                       gap_stats["last"].reindex(users) / gap_stats["median"].reindex(users).clip(lower=EPS),
                                       1.0)
    out["mean_kwh_180d"] = g["Energy (kWh)"].mean()
    kwh30 = w[days_before <= 30].groupby("User ID")["Energy (kWh)"].sum().reindex(users, fill_value=0)
    kwh90 = w[days_before <= 90].groupby("User ID")["Energy (kWh)"].sum().reindex(users, fill_value=0)
    out["kwh_velocity_30_90"] = kwh30 / (kwh90 / 3 + EPS)
    out["kwh_90d"] = kwh90

    # tenure (full history back to 2011)
    hg = hist.groupby("User ID")
    first = hg["Start Date"].min()
    out["tenure_days"] = (end - first).dt.total_seconds() / 86400
    out["lifetime_sessions"] = hg.size()
    out["survived_fee_transition"] = (first < FEE_DATE).astype(int)

    # favorite site (all history up to T0)
    site_counts = hist.groupby(["User ID", "site"]).size()
    fav = site_counts.reset_index(name="n").sort_values(["User ID", "n"], ascending=[True, False]) \
                     .drop_duplicates("User ID").set_index("User ID")["site"]
    out["fav_site"] = fav
    w["fav_site"] = w["User ID"].map(fav)

    # congestion exposure at the favorite site, in the user's arrival (weekday, hour) slots
    share = _site_hour_full_share(ctx.full, start180, end)
    w = w.merge(share.rename(columns={"site": "fav_site"}), on=["fav_site", "dow", "hour"], how="left")
    out["fav_site_full_exposure"] = w.groupby("User ID")["full_share"].mean().fillna(0)

    # displaced: session elsewhere while the favorite was full at that minute
    minute = w["Start Date"].dt.floor("min")
    full_at_fav = np.zeros(len(w), dtype=bool)
    for site, f in ctx.full.items():
        m = (w["fav_site"] == site).to_numpy() & (w["site"] != site).to_numpy()
        if m.any():
            full_at_fav[m] = f.reindex(minute[m]).fillna(False).to_numpy(dtype=bool)
    w["displaced"] = full_at_fav
    out["displaced_rate"] = w.groupby("User ID")["displaced"].mean()

    # peak sessions at busy sites (busy = full >= 10 % of weekday 08-10 time in this window)
    pk = share[(share["dow"] < 5) & share["hour"].isin(PEAK_HOURS)].groupby("site")["full_share"].mean()
    busy = set(pk[pk >= BUSY_FULL_SHARE].index)
    out.attrs["busy_sites"] = sorted(busy)
    w["peak_busy"] = (w["dow"] < 5) & w["hour"].isin(PEAK_HOURS) & w["site"].isin(busy)
    g = w.groupby("User ID")
    out["peak_congestion_share"] = g["peak_busy"].mean()

    # session behaviour
    w["idle_frac"] = w["idle_seconds"] / w["total_duration_sec"].clip(lower=1)
    w["server_end"] = w["Ended By"] == "CPS Server"
    w["weekend"] = w["dow"] >= 5
    w["hour_f"] = w["Start Date"].dt.hour + w["Start Date"].dt.minute / 60
    g = w.groupby("User ID")
    out["hoarding_ratio_mean"] = g["idle_frac"].mean()
    out["server_end_share"] = g["server_end"].mean()

    # spatial loyalty and routine (180-day window)
    p = w.groupby(["User ID", "site"]).size()
    p = p / p.groupby(level=0).transform("sum")
    out["site_hhi"] = (p ** 2).groupby(level=0).sum()
    out["n_sites_180d"] = p.groupby(level=0).size()
    out["weekend_share"] = g["weekend"].mean()
    out["start_hour_std"] = g["hour_f"].std(ddof=0)

    # home: most frequent known postal code up to T0
    z = hist[hist["Driver Postal Code"] != "missing"].groupby(["User ID", "Driver Postal Code"]).size() \
        .reset_index(name="n").sort_values(["User ID", "n"], ascending=[True, False]) \
        .drop_duplicates("User ID").set_index("User ID")["Driver Postal Code"]
    home = z.reindex(users)
    out["is_local_zip"] = home.isin(PALO_ALTO_ZIPS).astype(int)
    lat = home.map(ctx.zips["zip_lat"])
    lon = home.map(ctx.zips["zip_lon"])
    site_lat = out["fav_site"].map(ctx.coords["Latitude"])
    site_lon = out["fav_site"].map(ctx.coords["Longitude"])
    out["home_distance_km"] = haversine_km(lat.astype(float), lon.astype(float),
                                           site_lat.astype(float), site_lon.astype(float))

    # energy-to-CO2 ratio of the user's sessions (for retained-CO2 reporting)
    out["ghg_kg_per_kwh"] = g["GHG Savings (kg)"].sum() / g["Energy (kWh)"].sum().clip(lower=EPS)
    return out


# ---------------------------------------------------------------- v2 features (experiment, v1 above unchanged)
#
# cadence     p_alive_bgnbd, expected_sessions_180d_bgnbd (filled by churn_models.add_bgnbd: the BG/NBD
#             is fitted on the training rows only), recency_to_median_gap_ratio
# trajectory  session_slope_6m, active_months_6m, gap_cv
# shock       recent_fallback_switch_rate, kwh_drop_last3, arrival_hour_shift

FEATURE_GROUPS_V2 = {
    "cadence": ["p_alive_bgnbd", "expected_sessions_180d_bgnbd", "recency_to_median_gap_ratio"],
    "trajectory": ["session_slope_6m", "active_months_6m", "gap_cv"],
    "shock": ["recent_fallback_switch_rate", "kwh_drop_last3", "arrival_hour_shift"],
}
BGNBD_INPUTS = ["bg_x", "bg_t_x", "bg_T"]       # repeat sessions, time of last, age (weeks since first session)
NEIGHBOR_M = 400
LOYAL_HHI = 0.5
RECENT_DAYS = 60


def neighbor_sites(coords: pd.DataFrame, max_m: float = NEIGHBOR_M) -> dict[str, set[str]]:
    """Other sites within `max_m` metres of each site."""
    out = {}
    for a in coords.index:
        d = haversine_km(coords.loc[a, "Latitude"], coords.loc[a, "Longitude"],
                         coords["Latitude"].to_numpy(), coords["Longitude"].to_numpy()) * 1000
        out[a] = {b for b, m in zip(coords.index, d) if b != a and m <= max_m}
    return out


def snapshot_features_v2(s: pd.DataFrame, t0, users, ctx: ChurnContext) -> pd.DataFrame:
    """v2 feature table (index = User ID). Strictly causal: sessions before the end of T0 only.

    Definitions
      bg_x, bg_t_x, bg_T            BG/NBD inputs over the full history up to T0, in weeks
      recency_to_median_gap_ratio   recency_days / (median gap in the full history + 1)
      session_slope_6m              OLS slope of session counts over six 30-day bins (oldest -> newest)
      active_months_6m              bins with >= 1 session (0-6)
      gap_cv                        std / mean of gaps inside the 180-day window (NaN if < 2 gaps)
      recent_fallback_switch_rate   loyal clients only (180-d site HHI >= 0.5; else NaN): share of sessions at
                                    a site within 400 m of the favourite (favourite = most-used site before
                                    T0 - 60 d) in the last 60 d, minus the same share in [T0-180, T0-60)
      kwh_drop_last3                mean kWh of the last 3 sessions / median kWh in the full history
      arrival_hour_shift            |mean arrival hour last 60 d - mean arrival hour [T0-180, T0-60)|
    """
    end = obs_end(t0)
    users = pd.Index(users)
    hist = s[(s["Start Date"] < end) & s["User ID"].isin(users)].copy()
    hist["days_before"] = (end - hist["Start Date"]).dt.total_seconds() / 86400
    hist["hour_f"] = hist["Start Date"].dt.hour + hist["Start Date"].dt.minute / 60
    out = pd.DataFrame(index=users)
    out.index.name = "User ID"
    hg = hist.groupby("User ID")

    # BG/NBD inputs (weeks)
    first, last = hg["Start Date"].min(), hg["Start Date"].max()
    out["bg_x"] = hg.size() - 1
    out["bg_t_x"] = (last - first).dt.total_seconds() / (7 * 86400)
    out["bg_T"] = (end - first).dt.total_seconds() / (7 * 86400)

    # personal cadence
    hist["gap"] = hg["Start Date"].diff().dt.total_seconds() / 86400
    recency = (end - last).dt.total_seconds() / 86400
    out["recency_to_median_gap_ratio"] = recency / (hist.groupby("User ID")["gap"].median() + 1.0)

    # 6-month trajectory
    w = hist[hist["days_before"] <= OBS_DAYS].copy()
    w["bin"] = (6 - np.ceil(w["days_before"] / 30).clip(1, 6)).astype(int)     # 0 = oldest, 5 = newest
    counts = w.groupby(["User ID", "bin"]).size().unstack(fill_value=0).reindex(columns=range(6), fill_value=0)
    counts = counts.reindex(users, fill_value=0)
    xc = np.arange(6) - 2.5
    out["session_slope_6m"] = counts.to_numpy() @ xc / (xc ** 2).sum()
    out["active_months_6m"] = (counts > 0).sum(axis=1)
    wg = w.groupby("User ID")["Start Date"].diff().dt.total_seconds() / 86400
    w["gap180"] = wg
    gstats = w.dropna(subset=["gap180"]).groupby("User ID")["gap180"].agg(["mean", "std", "size"])
    gstats["std"] = w.dropna(subset=["gap180"]).groupby("User ID")["gap180"].std(ddof=0)
    out["gap_cv"] = (gstats["std"] / gstats["mean"].clip(lower=1e-3)).where(gstats["size"] >= 2)

    # personal fallback switching (loyal clients)
    base_hist = hist[hist["days_before"] > RECENT_DAYS]
    fav = base_hist.groupby(["User ID", "site"]).size().reset_index(name="n") \
        .sort_values(["User ID", "n"], ascending=[True, False]).drop_duplicates("User ID").set_index("User ID")["site"]
    neigh = neighbor_sites(ctx.coords)
    w["fav_pre"] = w["User ID"].map(fav)
    w["fallback"] = [site in neigh.get(f, ()) for site, f in zip(w["site"], w["fav_pre"])]
    recent, base = w[w["days_before"] <= RECENT_DAYS], w[w["days_before"] > RECENT_DAYS]
    p = w.groupby(["User ID", "site"]).size()
    hhi = ((p / p.groupby(level=0).transform("sum")) ** 2).groupby(level=0).sum().reindex(users)
    switch = recent.groupby("User ID")["fallback"].mean() - base.groupby("User ID")["fallback"].mean()
    out["recent_fallback_switch_rate"] = switch.reindex(users).where(hhi >= LOYAL_HHI)

    # shocks
    last3 = hist.groupby("User ID").tail(3).groupby("User ID")["Energy (kWh)"].mean()
    out["kwh_drop_last3"] = last3 / hg["Energy (kWh)"].median().clip(lower=0.1)
    out["arrival_hour_shift"] = (recent.groupby("User ID")["hour_f"].mean()
                                 - base.groupby("User ID")["hour_f"].mean()).abs()
    return out


def build_feature_table_v2(s: pd.DataFrame, snapshots: pd.DataFrame, ctx: ChurnContext) -> pd.DataFrame:
    """v1 table + v2 columns (BG/NBD outputs are added later by churn_models.add_bgnbd)."""
    table = build_feature_table(s, snapshots, ctx)
    parts = [snapshot_features_v2(s, t0, grp["User ID"], ctx).reset_index().assign(t0=t0)
             for t0, grp in snapshots.groupby("t0")]
    out = table.merge(pd.concat(parts, ignore_index=True), on=["User ID", "t0"], how="left")
    out.attrs = table.attrs
    return out


def build_feature_table(s: pd.DataFrame, snapshots: pd.DataFrame, ctx: ChurnContext) -> pd.DataFrame:
    """Join features to the snapshot table (User ID, t0, churn)."""
    parts = []
    busy = {}
    for t0, grp in snapshots.groupby("t0"):
        f = snapshot_features(s, t0, grp["User ID"], ctx)
        busy[t0] = f.attrs["busy_sites"]
        parts.append(grp.merge(f.reset_index(), on="User ID", how="left"))
    table = pd.concat(parts, ignore_index=True)
    table.attrs["busy_sites"] = busy
    return table
