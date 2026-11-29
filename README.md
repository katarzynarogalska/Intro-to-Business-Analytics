# EV Charging in Palo Alto: Usage, Users, Demand and Churn

Group project for DTU course **42577 Introduction to Business Analytics** (autumn 2026).

| Author | Student ID | Lead on |
|---|---|---|
| Michał Pytel | s263106 | Data cleaning, exploratory component (churn) |
| Katarzyna Rogalska | s263142 | Clustering, data analysis and visualisation |
| Frederik Christoffersen | s234644 | Time series forecasting |

We take the role of an EV charging provider and analyse the City of Palo Alto ChargePoint
session data (July 2011 to December 2020, 259,415 sessions). We answer four questions:

1. How are the stations used, and when do idle cars block ports? (data analysis)
2. Which types of users are there? (Task 1, clustering)
3. How much energy will each station need tomorrow, hour by hour? (Task 2, forecasting)
4. Which regular drivers are we about to lose, and which are worth a retention effort? (exploratory component)

---

## Submission contents

The submission is one zip file, `Pytel_Rogalska_Christoffersen.zip`, with the paper and the notebooks.

| Part of the submission | File | Notes |
|---|---|---|
| **Paper** (IEEE two-column, max. 6 pages) | `docs/Business_Analytics_Report.pdf` (source `docs/report.tex`) | Contributions in the abstract; names and student IDs in the author block; AI statement in the last appendix |
| **Section II: Data analysis and visualisation** | [data_analysis.ipynb](data_analysis.ipynb) | Cleaning checks, EDA, station map, the report's Section II figures |
| **Section III: Clustering (Task 1)** | [user_clustering.ipynb](user_clustering.ipynb) | Three user feature sets, algorithm benchmark, k-means k = 5, cluster profiles, recommendations, PCA views |
| **Section IV: Time series forecasting (Task 2)** | [consumption_forecasting.ipynb](consumption_forecasting.ipynb) | Hourly station table, 70/30 chronological split, baseline vs Prophet vs XGBoost vs ensemble, significance tests, quantile model for grid planning |
| **Section V: Exploratory component (churn)** | [exploratory_component_churn.ipynb](exploratory_component_churn.ipynb) | Reproduces all of Section V, its appendix and the cluster overlap in the Conclusions, in report order; ends with a check of every reported number |
| Supporting code | [src/](src/) | Shared Python modules imported by the notebooks (cleaning, hourly table, churn pipeline) |
| Development history (optional reading) | [notebooks_churn/](notebooks_churn/) | The experiments that led to the final churn setup |

### Where each part of the paper comes from

| Paper section / appendix | Notebook |
|---|---|
| I. Introduction | Summary of all notebooks |
| II. Data visualization and analysis (Figs. map, weekly energy, occupancy, idle patterns) | `data_analysis.ipynb` |
| III. Clustering (Tables I–II, cluster figures) | `user_clustering.ipynb` |
| IV. Time series forecasting (error table, evaluation and business-case figures) | `consumption_forecasting.ipynb` |
| V. Exploratory component (Tables, Figs. snapshot design, lost-energy split, capture) | `exploratory_component_churn.ipynb` |
| VI. Conclusions | All notebooks; cluster vs heavy-client overlap in `exploratory_component_churn.ipynb` §10 |
| Appendices: Clustering features; PCA clusters visualization | `user_clustering.ipynb` |
| Appendices: Forecasting train/test split; Time series model features; Time series analysis; XGBoost and Ensemble model features; XGBoost statistically significantly better? | `consumption_forecasting.ipynb` |
| Appendix: Exploratory component, features and robustness checks | `exploratory_component_churn.ipynb` §9 |

---

## Summary of results

**Data (Section II).** Cleaning removes about 1% of sessions (256,639 left). The 46 stations are grouped
into 9 sites. Ports are busiest at noon on weekdays. The median session charges for 1.8 h but stays
plugged in for 2.1 h; 20% of sessions stay idle for more than 30 min, mostly those starting in the
evening or at night. Two shocks are visible: fees from 1 August 2017 and COVID-19 from 16 March 2020.
44% of identified users charge only once, while the top 10% make 76% of the sessions.

**Clustering (Section III).** Users with more than 10 sessions form a continuum rather than separated
groups: DBSCAN and hierarchical clustering put over 97% of users in one cluster. K-means with k = 5 on
session-effectiveness features (charging, occupied and idle time, charging ratio) gives five
interpretable types: long effective, short sessions, long idle, regular, and long charging with long idle.
Clusters 0 and 4 charge on weekday mornings and are loyal to one station; Clusters 1 and 3 charge "on
the way", often at weekends. Recommendations: daytime-only idle fees, a loyalty offer for Clusters 0
and 4, and a real-time availability app.

**Forecasting (Section IV).** Next-day hourly energy per station, trained on the first 70% of dates and
tested on the last 30%, against an "average weekday hour" baseline. Prophet (one model per station),
XGBoost (one model for all stations) and an XGBoost + Prophet ensemble all beat the baseline. XGBoost is
kept: lowest MAE (1.117 vs 1.569 kWh for the baseline on the full test set) and most robust to the COVID
drop. A 90% quantile XGBoost covers about 9 of 10 hours while reserving 69% less energy than each
station's highest training hour.

**Exploratory: churn and retention targeting (Section V).** Clients are drivers with more than five
Level 2 sessions and at least two in the last 180 days. Models are trained on four 2018 snapshots,
validated on 30 June 2019, rechecked on 31 March 2019 and stress-tested on 15 March 2020 (COVID).
- Most lost energy comes from heavy clients who cut back (sharp drop, 85% of lost kWh), not from
  drivers who stop completely (full churn, 31%).
- Logistic regression, random forest and gradient boosting beat a recency rule significantly but
  modestly (full churn ROC-AUC 0.782 vs 0.740; sharp drop 0.675 vs 0.642).
- Ranking by expected loss (probability × recent kWh) captures 72% of lost energy with 20% of clients;
  "heaviest first" already gets 70%. Among heavy clients the model adds more (49% vs 42%).
- 71 heavy clients (5%) hold 37% of lost fees. A $5 credit to them breaks even at 5% recovery.
- Under COVID the model still ranks clients better than recency but its probabilities are far too low,
  so it must be recalibrated after a shock.

---

## Repository layout

```
.
├── data_analysis.ipynb               Section II
├── user_clustering.ipynb             Section III (Task 1)
├── consumption_forecasting.ipynb     Section IV (Task 2)
├── exploratory_component_churn.ipynb Section V + its appendix
├── src/                              Shared modules
│   ├── data_preprocessing.py         preprocess(): the single cleaning pipeline
│   ├── hourly_grouping.py            splits sessions into clock hours (energy, occupancy, idle)
│   ├── capacity_saturation.py        share of time each site is full (churn congestion features)
│   ├── user_segments.py              reproduces the Task 1 k = 5 clusters
│   ├── periods.py                    shared time windows (post-fee, 2018–2019)
│   ├── geo.py                        ZIP centroids and home-to-site distance
│   ├── churn_cohort.py               clients, snapshots and labels
│   ├── churn_features.py             causal client features (incl. BG/NBD cadence, trajectory)
│   ├── churn_models.py               benchmark, bootstrap CIs, ablations, targeting
│   ├── overlap_check.py              cluster vs heavy-client overlap (Conclusions)
│   └── make_section_preview.py       builds a standalone PDF of one report section
├── notebooks_churn/                  churn experiment history (v1, v2 features, sharp drop,
│                                     heavy users, carry-forward, second snapshot, COVID test)
├── datasets/EVChargingStationUsage.csv  raw data
├── cache/                            cached Prophet fits (speeds up the forecasting notebook)
├── docs/                             report source, figures for the report, project documentation
├── figures/, outputs/                generated figures and tables (not in git)
└── predict-optimize/                 archived siting idea, dropped; not part of the submission
```

---

## How to run

Requirements: Python 3.12. From the repository root:

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # requirements.txt is UTF-16 encoded
```

Then open the notebooks with the **repository root as the working directory** (they import `src.*` and
use root-relative paths). In VS Code this is set by `jupyter.notebookFileRoot`. Each notebook loads and
cleans the raw data itself:

```python
import pandas as pd
from src.data_preprocessing import preprocess
df = preprocess(pd.read_csv("datasets/EVChargingStationUsage.csv", low_memory=False))
```

Suggested order: `data_analysis` → `user_clustering` → `consumption_forecasting` →
`exploratory_component_churn`. The churn notebook takes about 30–40 minutes. The forecasting notebook
reuses the Prophet fits in `cache/` if they exist.

## Data and conventions

- Source: City of Palo Alto EV charging station usage, July 2011 – December 2020.
- Times are local Pacific time. A station is identified by `Station Name`; a site groups a station's
  numbered units (e.g. HAMILTON 1 and 2).
- 2019 is the reference "normal" year; 2020 is treated as abnormal (COVID-19).
- Capacity and churn analyses use Level 2 (J1772) ports only (98% of sessions).
