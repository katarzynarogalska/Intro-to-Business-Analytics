"""
Churn model benchmark, evaluation and retention targeting.
Plan: docs/exploratory_component_blueprint_ev_driver_churn_prediction_retention_targeting.md, sections 4-5.

Models (all output probabilities, tuned with GroupKFold by User ID on the training snapshots):
  recency      logistic regression on log(1 + recency_days) only: the "days since last visit" baseline,
               calibrated so it has a Brier score too. The hard rule `recency_days > 60` is reported as well.
  logreg       L2 logistic regression, all features (median impute + missing flags, log1p, standardise)
  rf           random forest
  hgb          HistGradientBoostingClassifier
Deviation from the blueprint: no class_weight="balanced". The churn rate is ~36 % (not rare), and
re-weighting would break the calibration the energy-at-risk ranking relies on.

Only the out-of-time test snapshot is used as evidence; CV scores on the overlapping training
snapshots are for tuning only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.churn_features import FEATURE_GROUPS, FEATURES

SEED = 42
TOP_SHARE = 0.20
FEE_PER_KWH = 0.23
RULE_DAYS = 60

MODEL_LABELS = {"recency": "Recency baseline", "logreg": "Logistic regression",
                "rf": "Random forest", "hgb": "Gradient boosting (HGB)"}


# ---------------------------------------------------------------- models

def _log1p_nonneg(x):
    return np.log1p(np.clip(x, 0, None))


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def model_specs(features: list[str] | None = None) -> dict[str, tuple[Pipeline, dict, list[str]]]:
    """name -> (estimator, parameter grid, feature list). Default features = v1 (FEATURES).
    For non-v1 feature lists the logistic regression uses a signed log (v2 has negative features)."""
    log_tf = FunctionTransformer(_log1p_nonneg)
    if features is not None and features != FEATURES:
        specs = model_specs()
        lr = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                       ("log", FunctionTransformer(_signed_log1p)),
                       ("sc", StandardScaler()),
                       ("clf", LogisticRegression(max_iter=3000))])
        return {"recency": specs["recency"],
                "logreg": (lr, specs["logreg"][1], features),
                "rf": (specs["rf"][0], specs["rf"][1], features),
                "hgb": (specs["hgb"][0], specs["hgb"][1], features)}
    return {
        "recency": (Pipeline([("log", log_tf), ("clf", LogisticRegression(max_iter=1000))]),
                    {}, ["recency_days"]),
        "logreg": (Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                             ("log", FunctionTransformer(_log1p_nonneg)),
                             ("sc", StandardScaler()),
                             ("clf", LogisticRegression(max_iter=2000))]),
                   {"clf__C": [0.01, 0.1, 1.0, 10.0]}, FEATURES),
        "rf": (Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("clf", RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED))]),
               {"clf__max_depth": [6, 12, None], "clf__min_samples_leaf": [5, 20, 50]}, FEATURES),
        "hgb": (HistGradientBoostingClassifier(random_state=SEED),
                {"learning_rate": [0.03, 0.1], "max_iter": [150, 400], "max_leaf_nodes": [7, 15],
                 "min_samples_leaf": [20, 60]}, FEATURES),
    }


def _weight_kwargs(estimator, sample_weight) -> dict:
    if sample_weight is None:
        return {}
    key = "clf__sample_weight" if isinstance(estimator, Pipeline) else "sample_weight"
    return {key: np.asarray(sample_weight)}


def tune_and_fit(train: pd.DataFrame, estimator, grid: dict, features: list[str], n_splits: int = 5,
                 sample_weight=None):
    """GroupKFold (by User ID) grid search on ROC-AUC, then refit on all training rows.
    Optional sample weights are used for fitting (the CV score itself is unweighted)."""
    X, y, groups = train[features], train["churn"], train["User ID"]
    kw = _weight_kwargs(estimator, sample_weight)
    if not grid:
        return clone(estimator).fit(X, y, **kw), {}, np.nan
    gs = GridSearchCV(estimator, grid, scoring="roc_auc", cv=GroupKFold(n_splits=n_splits), n_jobs=-1)
    gs.fit(X, y, groups=groups, **kw)
    return gs.best_estimator_, gs.best_params_, gs.best_score_


def fit_all(train: pd.DataFrame, features: list[str] | None = None, sample_weight=None) -> dict:
    """Fit every model; returns name -> {model, features, params, cv_auc}. Defaults = v1 setup."""
    fitted = {}
    for name, (est, grid, feats) in model_specs(features).items():
        m, params, cv = tune_and_fit(train, est, grid, feats, sample_weight=sample_weight)
        fitted[name] = {"model": m, "features": feats, "params": params, "cv_auc": cv}
    return fitted


def predict_all(fitted: dict, test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({n: f["model"].predict_proba(test[f["features"]])[:, 1] for n, f in fitted.items()},
                        index=test.index)


# ---------------------------------------------------------------- metrics

def top_k_metrics(y, score, share: float = TOP_SHARE) -> dict:
    y = np.asarray(y)
    k = int(round(share * len(y)))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    prec = y[top].mean()
    return {"precision_top": prec, "recall_top": y[top].sum() / y.sum(), "lift_top": prec / y.mean()}


def metrics(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), **top_k_metrics(y, p)}


def rule_metrics(test: pd.DataFrame, days: int = RULE_DAYS) -> dict:
    """The hard rule 'no visit for more than `days` days' as a yes/no classifier."""
    pred = (test["recency_days"] > days).astype(int)
    y = test["churn"]
    tp = int(((pred == 1) & (y == 1)).sum())
    return {"flagged_share": pred.mean(), "precision": tp / max(pred.sum(), 1), "recall": tp / y.sum()}


def benchmark_table(test: pd.DataFrame, preds: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    rows = {n: {**metrics(test["churn"], preds[n]), "cv_auc_train": fitted[n]["cv_auc"]} for n in preds}
    return pd.DataFrame(rows).T.rename(index=MODEL_LABELS)


def bootstrap_ci(test: pd.DataFrame, preds: pd.DataFrame, n_boot: int = 1000, baseline: str = "recency",
                 seed: int = SEED) -> pd.DataFrame:
    """95 % CIs (resampling drivers) for ROC-AUC, PR-AUC, lift@20 % and the ROC-AUC gain vs the baseline."""
    rng = np.random.default_rng(seed)
    y = test["churn"].to_numpy()
    P = {n: preds[n].to_numpy() for n in preds}
    rec = {n: [] for n in P}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        base_auc = roc_auc_score(y[i], P[baseline][i])
        for n, p in P.items():
            auc = roc_auc_score(y[i], p[i])
            rec[n].append((auc, average_precision_score(y[i], p[i]), top_k_metrics(y[i], p[i])["lift_top"],
                           auc - base_auc))
    out = {}
    for n, r in rec.items():
        r = np.array(r)
        lo, hi = np.percentile(r, [2.5, 97.5], axis=0)
        out[MODEL_LABELS[n]] = {"roc_auc_lo": lo[0], "roc_auc_hi": hi[0], "pr_auc_lo": lo[1], "pr_auc_hi": hi[1],
                                "lift_lo": lo[2], "lift_hi": hi[2], "auc_gain_vs_recency_lo": lo[3],
                                "auc_gain_vs_recency_hi": hi[3],
                                "share_boot_better_than_recency": (r[:, 3] > 0).mean()}
    return pd.DataFrame(out).T


def gains_curve(y, score) -> pd.DataFrame:
    """Cumulative share of churners captured vs share of drivers targeted (sorted by score)."""
    y = np.asarray(y)[np.argsort(-np.asarray(score), kind="stable")]
    n = len(y)
    return pd.DataFrame({"targeted": np.arange(1, n + 1) / n, "captured": np.cumsum(y) / y.sum()})


# ---------------------------------------------------------------- ablation and importance

def ablation(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> pd.DataFrame:
    """HGB (with the tuned parameters) on cumulative feature groups; out-of-time test metrics."""
    rows, feats = {}, []
    for gname, gfeats in FEATURE_GROUPS.items():
        feats = feats + gfeats
        m = HistGradientBoostingClassifier(random_state=SEED, **params).fit(train[feats], train["churn"])
        p = m.predict_proba(test[feats])[:, 1]
        rows["+ " + gname if gname != "recency" else "recency"] = {"n_features": len(feats), **metrics(test["churn"], p)}
    return pd.DataFrame(rows).T


def permutation_table(fitted_model, test: pd.DataFrame, features: list[str], n_repeats: int = 30) -> pd.DataFrame:
    r = permutation_importance(fitted_model, test[features], test["churn"], scoring="roc_auc",
                               n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
    return pd.DataFrame({"auc_drop_mean": r.importances_mean, "auc_drop_std": r.importances_std},
                        index=features).sort_values("auc_drop_mean", ascending=False)


# ---------------------------------------------------------------- retention targeting

def energy_at_risk(test: pd.DataFrame, p: np.ndarray, w_days: int = 180) -> pd.DataFrame:
    """EVAR_i = p_i * E_i, with E_i = forward energy over W days from the trailing 90-day kWh rate."""
    out = test[["User ID", "churn", "kwh_90d", "weekend_share", "fav_site_full_exposure",
                "freq_velocity_30_90", "ghg_kg_per_kwh"]].copy()
    out["p_churn"] = p
    out["kwh_forward"] = out["kwh_90d"] * (w_days / 90)
    out["evar_kwh"] = out["p_churn"] * out["kwh_forward"]
    return out


def assign_segments(risk: pd.DataFrame, exposure_quantile: float = 0.75) -> pd.Series:
    """A = congestion-exposed weekday commuters, B = fading weekend/casual drivers, else Other.
    The exposure threshold is the cohort's upper quartile (data-derived, reported)."""
    thr = risk["fav_site_full_exposure"].quantile(exposure_quantile)
    a = (risk["weekend_share"] < 0.2) & (risk["fav_site_full_exposure"] >= thr) & (thr > 0)
    b = (risk["freq_velocity_30_90"] < 0.7) & (risk["weekend_share"] >= 0.2) & ~a
    seg = pd.Series(np.select([a, b], ["A: congestion-exposed commuters", "B: fading casual drivers"], "Other"),
                    index=risk.index)
    seg.attrs["exposure_threshold"] = thr
    return seg


def top_targets(risk: pd.DataFrame, by: str = "evar_kwh", share: float = TOP_SHARE) -> pd.DataFrame:
    k = int(round(share * len(risk)))
    return risk.sort_values(by, ascending=False).head(k)


def targeting_comparison(risk: pd.DataFrame, share: float = TOP_SHARE) -> pd.DataFrame:
    """Top-20 % by churn probability vs by energy at risk: churners and kWh captured."""
    rows = {}
    actual_lost = (risk["churn"] * risk["kwh_forward"]).sum()
    for label, col in [("by churn probability", "p_churn"), ("by energy at risk", "evar_kwh")]:
        t = top_targets(risk, col, share)
        rows[label] = {"drivers": len(t), "churners_captured": t["churn"].sum() / risk["churn"].sum(),
                       "precision": t["churn"].mean(),
                       "expected_kwh_at_risk": t["evar_kwh"].sum(),
                       "share_of_actual_lost_kwh": (t["churn"] * t["kwh_forward"]).sum() / actual_lost}
    return pd.DataFrame(rows).T


def campaign_economics(targets: pd.DataFrame, cost_per_redeemed: float, conversions=(0.1, 0.2, 0.3),
                       fee: float = FEE_PER_KWH) -> pd.DataFrame:
    """What-if economics of a credit offered to the targeted drivers (NO data on real conversion).

    conversion c = share of would-be churners kept by the campaign. The credit is also redeemed by
    targeted drivers who would have returned anyway (deadweight), so
        redeemed = sum(1 - p) + c * sum(p)
        kept kWh = c * sum(EVAR)
        net      = fee * kept kWh - cost * redeemed
    break-even c* = cost * sum(1-p) / (fee * sum(EVAR) - cost * sum(p))   (inf if never)
    """
    sp, s1p, evar = targets["p_churn"].sum(), (1 - targets["p_churn"]).sum(), targets["evar_kwh"].sum()
    ghg = (targets["evar_kwh"] * targets["ghg_kg_per_kwh"].fillna(0)).sum()
    rows = {}
    for c in conversions:
        kept = c * evar
        redeemed = s1p + c * sp
        cost = cost_per_redeemed * redeemed
        rows[f"{int(c * 100)} %"] = {"kept_kwh": kept, "revenue_usd": fee * kept, "cost_usd": cost,
                                     "net_usd": fee * kept - cost, "kept_ghg_kg": c * ghg,
                                     "kwh_per_usd": kept / cost if cost else np.inf}
    denom = fee * evar - cost_per_redeemed * sp
    out = pd.DataFrame(rows).T
    out.attrs["break_even_conversion"] = (cost_per_redeemed * s1p / denom) if denom > 0 else np.inf
    out.attrs["drivers"] = len(targets)
    return out


# ================================================================ v2 experiment (v1 above unchanged)

class BGNBD:
    """Beta-Geometric / NBD model (Fader, Hardie & Lee 2005), MLE with scipy and a small L2 penalty
    on the log-parameters. Inputs per row: x = repeat sessions, t_x = time of last session, T = age,
    all measured from the first session (weeks here)."""

    def __init__(self, penalizer: float = 1e-3):
        self.penalizer = penalizer
        self.params_ = None

    @staticmethod
    def _loglik(log_params, x, tx, T):
        from scipy.special import gammaln
        r, alpha, a, b = np.exp(log_params)
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
        a3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            a4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + tx),
                          -np.inf)
        return a1 + a2 + np.logaddexp(a3, a4)

    def fit(self, x, tx, T):
        from scipy.optimize import minimize
        x, tx, T = map(lambda v: np.asarray(v, dtype=float), (x, tx, T))

        def obj(lp):
            return -self._loglik(lp, x, tx, T).mean() + self.penalizer * np.sum(lp ** 2)

        best = None
        for start in ([0.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 1.0], [-1.0, 2.0, 0.0, 2.0]):
            res = minimize(obj, np.array(start), method="Nelder-Mead",
                           options={"maxiter": 8000, "xatol": 1e-6, "fatol": 1e-9})
            if best is None or res.fun < best.fun:
                best = res
        self.params_ = dict(zip(["r", "alpha", "a", "b"], np.exp(best.x)))
        self.converged_ = bool(best.success)
        return self

    def p_alive(self, x, tx, T):
        r, alpha, a, b = (self.params_[k] for k in ("r", "alpha", "a", "b"))
        x, tx, T = map(lambda v: np.asarray(v, dtype=float), (x, tx, T))
        with np.errstate(over="ignore", divide="ignore"):
            log_term = np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) + (r + x) * (np.log(alpha + T) - np.log(alpha + tx))
        return np.where(x > 0, 1.0 / (1.0 + np.exp(np.minimum(log_term, 700))), 1.0)

    def expected_sessions(self, t, x, tx, T):
        """E[sessions in (T, T + t]] given the history (conditional expectation, eq. 10 in FHL 2005).
        Computed in log space with mpmath's 2F1 for numerical stability with large x."""
        import mpmath
        r, alpha, a, b = (self.params_[k] for k in ("r", "alpha", "a", "b"))
        out = np.empty(len(x))
        for i, (xi, txi, Ti) in enumerate(zip(np.asarray(x, float), np.asarray(tx, float), np.asarray(T, float))):
            z = t / (alpha + Ti + t)
            hyp = mpmath.hyp2f1(r + xi, b + xi, a + b + xi - 1, z)
            frac = mpmath.power((alpha + Ti) / (alpha + Ti + t), r + xi)
            num = (a + b + xi - 1) / (a - 1) * (1 - frac * hyp)
            den = 1 + (xi > 0) * a / (b + xi - 1) * mpmath.power((alpha + Ti) / (alpha + txi), r + xi)
            out[i] = float(num / den)
        return out


def add_bgnbd(train: pd.DataFrame, others: list[pd.DataFrame], horizon_days: int = 180,
              penalizer: float = 1e-3) -> BGNBD:
    """Fit BG/NBD on the TRAINING rows only, then fill p_alive_bgnbd and expected_sessions_180d_bgnbd
    in train and in every frame of `others` (test sets) with the training parameters. In place."""
    from src.churn_features import BGNBD_INPUTS
    m = BGNBD(penalizer).fit(*(train[c] for c in BGNBD_INPUTS))
    for d in [train, *others]:
        x, tx, T = (d[c].to_numpy() for c in BGNBD_INPUTS)
        d["p_alive_bgnbd"] = m.p_alive(x, tx, T)
        d["expected_sessions_180d_bgnbd"] = m.expected_sessions(horizon_days / 7, x, tx, T)
    return m


def inverse_appearance_weights(train: pd.DataFrame) -> np.ndarray:
    """1 / number of training snapshots the client appears in (each client gets total weight 1)."""
    return (1.0 / train.groupby("User ID")["User ID"].transform("size")).to_numpy()


def calibration_in_the_large(y, p) -> float:
    """Mean predicted churn probability minus the observed churn rate (0 = calibrated on average)."""
    return float(np.mean(p) - np.mean(y))


def lost_kwh_capture(test: pd.DataFrame, p, w_days: int = 180, share: float = TOP_SHARE) -> float:
    """Share of actually lost kWh captured by a top-`share` campaign ranked by energy at risk."""
    risk = energy_at_risk(test, np.asarray(p), w_days)
    t = top_targets(risk, "evar_kwh", share)
    lost = (risk["churn"] * risk["kwh_forward"]).sum()
    return float((t["churn"] * t["kwh_forward"]).sum() / lost)


def kwh_lost_capture(test: pd.DataFrame, score, share: float = TOP_SHARE, idx=None) -> float:
    """Share of the cohort's ACTUAL lost kWh (`kwh_lost`, from drop_snapshots: drops of any size,
    including full churn) captured by a top-`share` list ranked by `score`. `idx` = bootstrap sample."""
    lost = test["kwh_lost"].to_numpy()
    score = np.asarray(score)
    idx = np.arange(len(lost)) if idx is None else idx
    k = int(round(share * len(idx)))
    top = idx[np.argsort(-score[idx], kind="stable")[:k]]
    return float(lost[top].sum() / lost[idx].sum())


def capture_comparison(test: pd.DataFrame, scores: dict, n_boot: int = 1000, reference: str | None = None,
                       seed: int = SEED) -> pd.DataFrame:
    """Lost-kWh capture of several rankings with bootstrap CIs, and the paired difference vs `reference`."""
    rng = np.random.default_rng(seed)
    n = len(test)
    boots = [rng.integers(0, n, n) for _ in range(n_boot)]
    ref = reference or next(iter(scores))
    caps = {k: np.array([kwh_lost_capture(test, v, idx=i) for i in boots]) for k, v in scores.items()}
    rows = {}
    for k, v in scores.items():
        d = caps[k] - caps[ref]
        rows[k] = {"capture": kwh_lost_capture(test, v), "lo": np.percentile(caps[k], 2.5),
                   "hi": np.percentile(caps[k], 97.5), f"diff_vs_ref_lo": np.percentile(d, 2.5),
                   f"diff_vs_ref_hi": np.percentile(d, 97.5)}
    out = pd.DataFrame(rows).T
    out.attrs["reference"] = ref
    return out


def run_stage(name: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str], w_days: int,
              sample_weight=None, n_boot: int = 1000) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Fit all models for one experiment stage; return (one row per model, fitted models, predictions)."""
    fitted = fit_all(train, features, sample_weight)
    P = predict_all(fitted, test)
    ci = bootstrap_ci(test, P, n_boot=n_boot)
    rows = []
    for n in P:
        m = metrics(test["churn"], P[n])
        c = ci.loc[MODEL_LABELS[n]]
        rows.append({"stage": name, "model": MODEL_LABELS[n], "n_features": len(fitted[n]["features"]),
                     "train_rows": len(train), "cv_auc_train": fitted[n]["cv_auc"],
                     "roc_auc": m["roc_auc"], "roc_auc_lo": c["roc_auc_lo"], "roc_auc_hi": c["roc_auc_hi"],
                     "auc_gain_lo": c["auc_gain_vs_recency_lo"], "auc_gain_hi": c["auc_gain_vs_recency_hi"],
                     "pr_auc": m["pr_auc"], "brier": m["brier"],
                     "calib_mean_p_minus_rate": calibration_in_the_large(test["churn"], P[n]),
                     "precision_top": m["precision_top"], "lift_top": m["lift_top"],
                     "lost_kwh_top20": lost_kwh_capture(test, P[n], w_days)})
    return pd.DataFrame(rows), fitted, P
