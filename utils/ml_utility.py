"""
Predictive utility: Train on Real, Test on Real (TRTR) versus Train on Synthetic, Test on Real (TSTR).
Both are always evaluated on the SAME real test rows, repeated several times.

Model transparency: for every model the importance of each feature is extracted from the model trained on
real data and from the model trained on synthetic data, and the two rankings are compared (Spearman and
top-k overlap). The share of test rows on which the two models agree is also reported.
All of this is informational: it never enters a score.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from . import config


# ------------------------------------------------------------------ importance extraction
def feature_importance(model):
    """Non-negative importance per feature, summing to 1. Linear models: |coefficient| (features are standardised)."""
    if model is None:
        return None
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        values = np.asarray(est.feature_importances_, float)
    elif hasattr(est, "coef_"):
        values = np.abs(np.asarray(est.coef_, float))
        values = values.mean(axis=0) if values.ndim > 1 else values
    else:
        return None
    total = values.sum()
    return values / total if total > 0 else values


def _agreement(imp_real, imp_syn):
    if imp_real is None or imp_syn is None or len(imp_real) < 3:
        return np.nan
    if np.ptp(imp_real) == 0 or np.ptp(imp_syn) == 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(spearmanr(imp_real, imp_syn).statistic)


def _top_overlap(imp_real, imp_syn, k=config.IMPORTANCE_TOP_K):
    """Share of the model's top-k features (by importance) that both models agree on."""
    if imp_real is None or imp_syn is None or len(imp_real) < 2:
        return np.nan
    k = min(k, len(imp_real))
    return len(set(np.argsort(-imp_real)[:k]) & set(np.argsort(-imp_syn)[:k])) / k


def _agreement_row(name, imp_r, imp_s):
    return {"Model": name, "Importance agreement (Spearman)": _agreement(imp_r, imp_s),
            f"Top-{config.IMPORTANCE_TOP_K} feature overlap": _top_overlap(imp_r, imp_s)}


def _pred_corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _importance_table(names, imp_real, imp_syn, top=10):
    table = pd.DataFrame({"Feature": names, "Importance (trained on real)": imp_real,
                          "Importance (trained on synthetic)": imp_syn})
    return table.sort_values("Importance (trained on real)", ascending=False).head(top).reset_index(drop=True)


# ------------------------------------------------------------------ classification
class _ClassFit:
    """
    Labels are re-indexed to 0..k-1 using ONLY the classes present in this training set
    (XGBoost requires contiguous labels), then mapped back. With a single class the prediction
    is that class, stated explicitly rather than crashing.
    """

    def __init__(self, factory, X, y):
        self.classes = np.unique(y)
        self.model = None
        if len(self.classes) >= 2:
            index = {c: i for i, c in enumerate(self.classes)}
            self.model = factory(len(self.classes))
            self.model.fit(X, np.array([index[v] for v in y]))

    def predict(self, X):
        if self.model is None:
            return np.full(len(X), self.classes[0])
        return self.classes[np.asarray(self.model.predict(X)).astype(int)]


def _class_row(name, r, majority, y_te, p_real, p_syn):
    return {"Model": name, "Repeat": r + 1, "Majority baseline": majority,
            "TRTR Accuracy": accuracy_score(y_te, p_real), "TSTR Accuracy": accuracy_score(y_te, p_syn),
            "TRTR F1": f1_score(y_te, p_real, average="weighted", zero_division=0),
            "TSTR F1": f1_score(y_te, p_syn, average="weighted", zero_division=0),
            "Prediction agreement": float(np.mean(np.asarray(p_real) == np.asarray(p_syn)))}


def _holdout_indices(n, r, rng):
    """Repeat 1 uses the whole holdout. Later repeats are bootstrap resamples, which show test-set noise."""
    return np.arange(n) if r == 0 else rng.integers(0, n, n)


def run_classification(X_real, y_real, X_syn, y_syn, factories,
                       repeats=config.PREDICTIVE_REPEATS, seed=config.RANDOM_SEED,
                       test_size=config.PREDICTIVE_TEST_SIZE, X_test=None, y_test=None):
    """
    Holdout mode (X_test given): both models are tested on records the generator NEVER saw. This is the valid protocol.
    Fallback mode: random splits of the real data (test rows may include records the generator trained on).
    """
    y_real, y_syn = np.asarray(y_real), np.asarray(y_syn)
    names = list(X_real.columns)
    per_repeat, agreement, shown = [], [], {}
    if X_test is not None:
        y_test, rng = np.asarray(y_test), np.random.default_rng(seed)
        for name, factory in factories.items():
            fit_real, fit_syn = _ClassFit(factory, X_real, y_real), _ClassFit(factory, X_syn, y_syn)
            imp_r, imp_s = feature_importance(fit_real.model), feature_importance(fit_syn.model)
            agreement.append(_agreement_row(name, imp_r, imp_s))
            if imp_r is not None and imp_s is not None:
                shown[name] = _importance_table(names, imp_r, imp_s)
            for r in range(repeats):
                idx = _holdout_indices(len(y_test), r, rng)
                Xt, yt = X_test.iloc[idx], y_test[idx]
                majority = np.bincount(pd.factorize(yt)[0]).max() / len(yt)
                per_repeat.append(_class_row(name, r, majority, yt, fit_real.predict(Xt), fit_syn.predict(Xt)))
        return _summarise_classification(pd.DataFrame(per_repeat), pd.DataFrame(agreement), shown)
    for r in range(repeats):
        counts = np.unique(y_real, return_counts=True)[1]
        strat = y_real if counts.min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(X_real, y_real, test_size=test_size, random_state=seed + r, stratify=strat)
        majority = np.bincount(pd.factorize(y_te)[0]).max() / len(y_te)
        for name, factory in factories.items():
            fit_real, fit_syn = _ClassFit(factory, X_tr, y_tr), _ClassFit(factory, X_syn, y_syn)
            p_real, p_syn = fit_real.predict(X_te), fit_syn.predict(X_te)
            imp_r, imp_s = feature_importance(fit_real.model), feature_importance(fit_syn.model)
            agreement.append(_agreement_row(name, imp_r, imp_s))
            if r == 0 and imp_r is not None and imp_s is not None:
                shown[name] = _importance_table(names, imp_r, imp_s)
            per_repeat.append(_class_row(name, r, majority, y_te, p_real, p_syn))
    return _summarise_classification(pd.DataFrame(per_repeat), pd.DataFrame(agreement), shown)


def _summarise_classification(detail, agreement, shown):
    summary = detail.groupby("Model", sort=False).mean(numeric_only=True).drop(columns="Repeat").reset_index()
    summary["TSTR Accuracy Std"] = detail.groupby("Model", sort=False)["TSTR Accuracy"].std().fillna(0.0).to_numpy()
    summary["Accuracy Gap"] = (summary["TRTR Accuracy"] - summary["TSTR Accuracy"]).abs()
    summary["F1 Gap"] = (summary["TRTR F1"] - summary["TSTR F1"]).abs()
    score = float(np.clip(1 - ((summary["Accuracy Gap"] + summary["F1 Gap"]) / 2).mean(), 0, 1))
    agree = agreement.groupby("Model", sort=False).mean(numeric_only=True).reset_index()
    return summary, detail, score, {"agreement": agree, "tables": shown}


# ------------------------------------------------------------------ regression
def _reg_row(name, r, y_te, p_real, p_syn):
    return {"Model": name, "Repeat": r + 1,
            "TRTR MAE": mean_absolute_error(y_te, p_real), "TSTR MAE": mean_absolute_error(y_te, p_syn),
            "TRTR RMSE": float(np.sqrt(mean_squared_error(y_te, p_real))), "TSTR RMSE": float(np.sqrt(mean_squared_error(y_te, p_syn))),
            "TRTR R2": r2_score(y_te, p_real), "TSTR R2": r2_score(y_te, p_syn),
            "Prediction correlation": _pred_corr(p_real, p_syn)}


def run_regression(X_real, y_real, X_syn, y_syn, factories,
                   repeats=config.PREDICTIVE_REPEATS, seed=config.RANDOM_SEED,
                   test_size=config.PREDICTIVE_TEST_SIZE, X_test=None, y_test=None):
    y_real, y_syn = np.asarray(y_real, float), np.asarray(y_syn, float)
    scale = max(float(np.std(y_real)), 1e-10)
    names = list(X_real.columns)
    per_repeat, agreement, shown = [], [], {}
    if X_test is not None:
        y_test, rng = np.asarray(y_test, float), np.random.default_rng(seed)
        for name, factory in factories.items():
            m_real, m_syn = factory().fit(X_real, y_real), factory().fit(X_syn, y_syn)
            imp_r, imp_s = feature_importance(m_real), feature_importance(m_syn)
            agreement.append(_agreement_row(name, imp_r, imp_s))
            if imp_r is not None and imp_s is not None:
                shown[name] = _importance_table(names, imp_r, imp_s)
            for r in range(repeats):
                idx = _holdout_indices(len(y_test), r, rng)
                Xt, yt = X_test.iloc[idx], y_test[idx]
                per_repeat.append(_reg_row(name, r, yt, m_real.predict(Xt), m_syn.predict(Xt)))
        return _summarise_regression(pd.DataFrame(per_repeat), pd.DataFrame(agreement), shown, scale)
    for r in range(repeats):
        X_tr, X_te, y_tr, y_te = train_test_split(X_real, y_real, test_size=test_size, random_state=seed + r)
        for name, factory in factories.items():
            m_real, m_syn = factory().fit(X_tr, y_tr), factory().fit(X_syn, y_syn)
            imp_r, imp_s = feature_importance(m_real), feature_importance(m_syn)
            agreement.append(_agreement_row(name, imp_r, imp_s))
            if r == 0 and imp_r is not None and imp_s is not None:
                shown[name] = _importance_table(names, imp_r, imp_s)
            per_repeat.append(_reg_row(name, r, y_te, m_real.predict(X_te), m_syn.predict(X_te)))
    return _summarise_regression(pd.DataFrame(per_repeat), pd.DataFrame(agreement), shown, scale)


def _summarise_regression(detail, agreement, shown, scale):
    summary = detail.groupby("Model", sort=False).mean(numeric_only=True).drop(columns="Repeat").reset_index()
    summary["MAE Gap / target std"] = ((summary["TRTR MAE"] - summary["TSTR MAE"]).abs() / scale).clip(upper=1.0)
    summary["R2 Gap"] = (summary["TRTR R2"] - summary["TSTR R2"]).abs().clip(upper=1.0)
    score = float(np.clip(1 - ((summary["MAE Gap / target std"] + summary["R2 Gap"]) / 2).mean(), 0, 1))
    agree = agreement.groupby("Model", sort=False).mean(numeric_only=True).reset_index()
    return summary, detail, score, {"agreement": agree, "tables": shown}
