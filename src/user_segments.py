"""
Reproduce the user segments of the mandatory clustering task (user_clustering.ipynb, report Sec. III-A)
so other notebooks can use them without re-running that notebook.

Same steps and settings as the notebook:
  dataset 3 "charging effectiveness" (users with >= 10 sessions and a valid ID):
      median charging / occupied / idle minutes per session, median charging and idle ratio
  -> log1p on all features -> StandardScaler -> KMeans(k=5, n_init=50, random_state=42)

Cluster numbers and names follow the report (Table II). `user_clusters()` checks the cluster sizes
against the report, so a silent change would be caught.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.hourly_grouping import build_session_hours

CLUSTER_NAMES = {
    0: "Long, effective",
    1: "Short sessions",
    2: "Long idle",
    3: "Regular",
    4: "Long charging, long idle",
}
REPORT_SHARES = {0: 29.5, 1: 12.1, 2: 4.2, 3: 40.1, 4: 14.1}   # % of users, report Table II

FEATURES = ["median_charging_min", "median_occupied_min", "median_idle_min",
            "median_charging_ratio", "median_idle_ratio"]


def effectiveness_features(session_hours: pd.DataFrame, min_sessions: int = 10) -> pd.DataFrame:
    """Dataset 3 of the clustering notebook (`build_user_features3`), one row per user."""
    unknown = session_hours["User ID"].isna() | session_hours["User ID"].isin(["missing", "0"])
    sh = session_hours.loc[~unknown]
    n = sh.groupby("session_id")["User ID"].first().value_counts()
    sh = sh[sh["User ID"].isin(n[n >= min_sessions].index)]

    sess = sh.groupby("session_id").agg(user=("User ID", "first"), charging_h=("charging_h", "sum"),
                                        occupied_h=("occupied_h", "sum"), idle_h=("idle_h", "sum"))
    occ = sess["occupied_h"].replace(0, np.nan)
    sess = sess.assign(charging_min=sess["charging_h"] * 60, occupied_min=sess["occupied_h"] * 60,
                       idle_min=sess["idle_h"] * 60, charging_ratio=sess["charging_h"] / occ,
                       idle_ratio=sess["idle_h"] / occ)
    g = sess.groupby("user")
    out = pd.DataFrame({
        "median_charging_min": g["charging_min"].median(),
        "median_occupied_min": g["occupied_min"].median(),
        "median_idle_min": g["idle_min"].median(),
        "median_charging_ratio": g["charging_ratio"].median(),
        "median_idle_ratio": g["idle_ratio"].median(),
    })
    out.index.name = "User ID"
    return out


def user_clusters(df: pd.DataFrame, session_hours: pd.DataFrame | None = None,
                  check: bool = True) -> pd.Series:
    """Cluster label (0-4) per User ID, identical to user_clustering.ipynb (k=5 on dataset 3)."""
    if session_hours is None:
        session_hours = build_session_hours(df, verbose=False)
    feats = effectiveness_features(session_hours)
    X = np.log1p(feats[FEATURES])
    X = StandardScaler().fit_transform(X)
    labels = pd.Series(KMeans(n_clusters=5, n_init=50, random_state=42).fit(X).labels_,
                       index=feats.index.astype(str), name="cluster")
    if check:
        shares = (100 * labels.value_counts(normalize=True)).round(1).to_dict()
        if shares != REPORT_SHARES:
            raise AssertionError(f"cluster sizes differ from the report: {shares} vs {REPORT_SHARES}")
    return labels
