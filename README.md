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

**Ai disclosure:** Readme generated by claude
