"""
Overlap between Section V's heavy clients (validation snapshot T0 = 2019-06-30) and the Task 1 k-means
clusters (k = 5, Dataset 3). Read-only: uses the existing src/ functions, writes nothing.

Run from the repo root:  .venv/Scripts/python.exe -m src.overlap_check

Caveat: cluster labels are fitted on each user's FULL history (including sessions after T0), so this is a
descriptive overlap, not something usable for prediction at T0.
"""

import contextlib
import io
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.churn_cohort import DESIGNS, churn_sessions, drop_snapshots, heavy_filter, obs_end, window
from src.churn_features import FEATURE_GROUPS_V2, FEATURES, ChurnContext, build_feature_table_v2
from src.churn_models import add_bgnbd, model_specs, tune_and_fit
from src.data_preprocessing import preprocess
from src.user_segments import user_clusters

warnings.filterwarnings("ignore")
EXPECTED_CLUSTERS = {0: 1056, 1: 434, 2: 149, 3: 1436, 4: 504}
W = 180


def stop(msg: str) -> None:
    sys.exit(f"STOP: {msg}")


with contextlib.redirect_stdout(io.StringIO()):
    df = preprocess(pd.read_csv("datasets/EVChargingStationUsage.csv", low_memory=False))
s = churn_sessions(df)

# ---- cluster labels (same function the report's clustering is reproduced with) -----------------------
clusters = user_clusters(df)                      # index = User ID (str), checks shares vs the report
sizes = clusters.value_counts().sort_index().to_dict()
print("cluster sizes:", sizes, "total", len(clusters))
if sizes != EXPECTED_CLUSTERS:
    stop(f"cluster sizes {sizes} differ from expected {EXPECTED_CLUSTERS}")

# ---- Section V cohort: same pipeline as notebooks/churn_carry_forward.ipynb --------------------------------------
d = DESIGNS[W]
tt = pd.Timestamp(d["test"])
ctx = ChurnContext(df)
V2 = list(FEATURES) + FEATURE_GROUPS_V2["cadence"] + FEATURE_GROUPS_V2["trajectory"]
X = build_feature_table_v2(s, drop_snapshots(s, d["train"] + [d["test"]], W), ctx)
train, test = X[X["t0"] != tt].reset_index(drop=True), X[X["t0"] == tt].reset_index(drop=True)
add_bgnbd(train, [test], horizon_days=W)
X_all = pd.concat([train, test], ignore_index=True)
keep = heavy_filter(X_all[["User ID", "t0", "kwh_before"]], 0.25)[["User ID", "t0"]]
is_heavy = test.set_index(["User ID", "t0"]).index.isin(keep.set_index(["User ID", "t0"]).index)
print(f"clients at T0: {len(test):,}; heavy: {is_heavy.sum()}; heavy threshold "
      f"{test.loc[is_heavy, 'kwh_before'].min():.0f} kWh")
if len(test) != 1425 or is_heavy.sum() != 357:
    stop(f"expected 1,425 clients / 357 heavy, got {len(test)} / {is_heavy.sum()}")

# ---- heavy target list (71): all-client drop RF, ranked by p * kWh in the last 180 d ------------------
est, grid, feats = model_specs(V2)["rf"]
rf, _, _ = tune_and_fit(train, est, grid, feats)          # target column `churn` = sharp drop
p_drop = rf.predict_proba(test[feats])[:, 1]
auc = roc_auc_score(test["churn"], p_drop)
v = test[["User ID", "kwh_before"]].copy()
v["heavy"] = is_heavy
v["exp_loss"] = p_drop * v["kwh_before"]
k_heavy = int(round(0.2 * is_heavy.sum()))
v["list_heavy"] = v.index.isin(v[v["heavy"]].nlargest(k_heavy, "exp_loss").index)
end = obs_end(d["test"])
fb = window(s, end - pd.Timedelta(days=180), end).groupby("User ID")["Fee"].sum()
fa = window(s, end, end + pd.Timedelta(days=W)).groupby("User ID")["Fee"].sum()
lost = (fb.reindex(v["User ID"]).fillna(0).to_numpy() - fa.reindex(v["User ID"]).fillna(0).to_numpy()).clip(min=0)
list_lost = lost[v["list_heavy"].to_numpy()].sum()
print(f"drop RF validation AUC {auc:.3f} (report 0.675); heavy list {v['list_heavy'].sum()} clients, "
      f"lost fees ${list_lost:,.0f} (report $7.2k)")
if v["list_heavy"].sum() != 71 or abs(auc - 0.675) > 0.0015:
    stop("heavy list does not reproduce the report")

# ---- join on User ID -----------------------------------------------------------------------------------
print(f"\nID types: clients {type(v['User ID'].iloc[0]).__name__}, clusters {type(clusters.index[0]).__name__}")
cid = clusters.index.to_series()
for name, ids in (("clients", v["User ID"].astype(str)), ("clusters", cid)):
    print(f"  {name}: whitespace {int((ids != ids.str.strip()).sum())}, leading zero "
          f"{int(ids.str.match(r'^0\d').sum())}, non-digit {int((~ids.str.fullmatch(r'\d+')).sum())}, "
          f"example {ids.iloc[0]!r}")
v["cluster"] = v["User ID"].astype(str).map(clusters)


def breakdown(frame: pd.DataFrame, label: str) -> None:
    n = len(frame)
    c = frame["cluster"].map(lambda x: "not clustered" if pd.isna(x) else f"cluster {int(x)}").value_counts()
    order = [f"cluster {i}" for i in range(5)] + ["not clustered"]
    tab = pd.DataFrame({"count": c.reindex(order, fill_value=0)})
    tab["share of all"] = (100 * tab["count"] / n).round(1)
    print(f"\n{label} (n = {n})")
    print(tab.to_string())
    in04 = frame["cluster"].isin([0, 4]).sum()
    clustered = frame["cluster"].notna().sum()
    print(f"  Clusters 0 or 4: {in04} = {100 * in04 / n:.1f}% of all, {100 * in04 / clustered:.1f}% of the "
          f"{clustered} clustered")


breakdown(v[v["heavy"]], "a) Heavy clients")
breakdown(v[~v["heavy"]], "b) Non-heavy clients")
print(f"\nc) All clustered users: Clusters 0 or 4 = {100 * clusters.isin([0, 4]).mean():.1f}% of {len(clusters):,}")
c04 = v[v["cluster"].isin([0, 4])]
print(f"\nd) Cluster 0/4 users who are clients at T0: {len(c04)}; heavy: {c04['heavy'].sum()} "
      f"= {100 * c04['heavy'].mean():.1f}% (all clients: {100 * v['heavy'].mean():.1f}%)")
for k in (0, 4):
    ck = v[v["cluster"] == k]
    print(f"   cluster {k}: {len(ck)} clients, {100 * ck['heavy'].mean():.1f}% heavy")
breakdown(v[v["list_heavy"]], "e) Heavy target list")
