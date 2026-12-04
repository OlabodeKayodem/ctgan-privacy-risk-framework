"""
Transparent privacy metrics.

Everything here is a plain, inspectable calculation:
  * Gower distance (no artificial category ordering, one shared coordinate system)
  * DCR / NNDR for members AND non-members
  * a threshold membership inference attack (one score, one threshold, no trained model)
See utils/config.py (METHODOLOGY_MD) for the written rules.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from . import config

MISSING = "<MISSING>"


# ------------------------------------------------------------------ helpers
def _canon(value):
    """Same text for the same value however it is stored (1, 1.0 and '1' all become '1')."""
    if pd.isna(value):
        return MISSING
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def canonical_str(series):
    return series.map(_canon).astype(str)


# ------------------------------------------------------------------ Gower distance
class GowerSpace:
    """
    One fixed coordinate system used for every record (members, non-members, synthetic).
    Numeric columns are scaled by the range of the REAL data. Categorical columns are
    compared for equality only.
    """

    def __init__(self, real, synthetic, categorical_columns):
        cats = set(categorical_columns or [])
        self.columns = list(real.columns)
        self.cat_cols = [c for c in self.columns if c in cats]
        self.num_cols = [c for c in self.columns if c not in cats]
        self.lo, self.span, self.fill = {}, {}, {}
        for c in self.num_cols:
            v = pd.to_numeric(real[c], errors="coerce")
            lo, hi = v.min(), v.max()
            lo = 0.0 if pd.isna(lo) else float(lo)
            hi = lo if pd.isna(hi) else float(hi)
            self.lo[c] = lo
            self.span[c] = (hi - lo) if hi > lo else 1.0
            med = v.median()
            self.fill[c] = 0.0 if pd.isna(med) else float(med)
        self.cat_codes = {}
        for c in self.cat_cols:
            values = pd.concat([canonical_str(real[c]), canonical_str(synthetic[c])]).unique()
            self.cat_codes[c] = {v: i for i, v in enumerate(sorted(values))}

    @property
    def n_columns(self):
        return len(self.num_cols) + len(self.cat_cols)

    def transform(self, df):
        n = len(df)
        if self.num_cols:
            num = np.column_stack([
                (pd.to_numeric(df[c], errors="coerce").fillna(self.fill[c]).to_numpy(float) - self.lo[c]) / self.span[c]
                for c in self.num_cols
            ]).astype(np.float32)
        else:
            num = np.empty((n, 0), dtype=np.float32)
        if self.cat_cols:
            cat = np.column_stack([
                canonical_str(df[c]).map(self.cat_codes[c]).fillna(-1).to_numpy()
                for c in self.cat_cols
            ]).astype(np.int32)
        else:
            cat = np.empty((n, 0), dtype=np.int32)
        return num, cat


def nearest_two_distances(query, reference, space, chunk=256):
    """Return an array of shape (len(query), 2): distance to the nearest and 2nd nearest reference record."""
    if len(reference) < 2:
        raise ValueError("At least two synthetic records are required for DCR / NNDR.")
    qn, qc = space.transform(query)
    rn, rc = space.transform(reference)
    out = np.empty((len(query), 2), dtype=np.float64)
    # keep each (chunk x reference) float32 block near 64 MB so a very large synthetic set cannot exhaust memory
    chunk = max(1, min(chunk, 16_000_000 // len(reference)))
    for start in range(0, len(query), chunk):
        end = min(start + chunk, len(query))
        d = np.zeros((end - start, len(reference)), dtype=np.float32)
        for j in range(qn.shape[1]):
            d += np.minimum(np.abs(qn[start:end, j, None] - rn[None, :, j]), 1.0)
        for j in range(qc.shape[1]):
            d += (qc[start:end, j, None] != rc[None, :, j])
        d /= space.n_columns
        part = np.partition(d, 1, axis=1)[:, :2]
        part.sort(axis=1)
        out[start:end] = part
    return out


def record_distances(query, synthetic, space):
    two = nearest_two_distances(query, synthetic, space)
    d1, d2 = two[:, 0], two[:, 1]
    ratio = np.where(d2 > 0, d1 / np.where(d2 > 0, d2, 1.0), 1.0)
    return pd.DataFrame({"D1": d1, "D2": d2, "Ratio": ratio})


# ------------------------------------------------------------------ membership inference attack
def _cap(df, limit, seed):
    if len(df) > limit:
        return df.sample(n=limit, random_state=seed).reset_index(drop=True)
    return df.reset_index(drop=True)


def evaluate_mia(members, non_members, synthetic, categorical_columns=None,
                 seed=config.RANDOM_SEED, max_records=config.MIA_MAX_RECORDS_PER_GROUP,
                 n_boot=config.MIA_BOOTSTRAPS):
    if len(members) < config.MIN_RECORDS_PER_GROUP or len(non_members) < config.MIN_RECORDS_PER_GROUP:
        raise ValueError(
            f"Both groups need at least {config.MIN_RECORDS_PER_GROUP} records "
            f"(members={len(members)}, non-members={len(non_members)})."
        )
    members = _cap(members, max_records, seed)
    non_members = _cap(non_members, max_records, seed)

    real_all = pd.concat([members, non_members], ignore_index=True)
    space = GowerSpace(real_all, synthetic, categorical_columns)
    dist_m = record_distances(members, synthetic, space)
    dist_n = record_distances(non_members, synthetic, space)

    y = np.concatenate([np.ones(len(members), int), np.zeros(len(non_members), int)])
    score = -np.concatenate([dist_m["D1"].to_numpy(), dist_n["D1"].to_numpy()])  # closer = higher score

    idx = np.arange(len(y))
    cal_idx, test_idx = train_test_split(
        idx, test_size=1 - config.MIA_CALIBRATION_FRACTION, stratify=y, random_state=seed
    )
    # threshold chosen on the calibration half only
    fpr_c, tpr_c, thr_c = roc_curve(y[cal_idx], score[cal_idx])
    best = int(np.argmax(tpr_c - fpr_c))
    threshold = float(thr_c[best])

    y_t, s_t = y[test_idx], score[test_idx]
    pred = s_t >= threshold
    tp = int(np.sum(pred & (y_t == 1)))
    fp = int(np.sum(pred & (y_t == 0)))
    fn = int(np.sum(~pred & (y_t == 1)))
    tn = int(np.sum(~pred & (y_t == 0)))
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    advantage = tpr - fpr
    auc = float(roc_auc_score(y_t, s_t))

    # bootstrap confidence intervals on the evaluation half (threshold stays fixed)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y_t == 1)[0], np.where(y_t == 0)[0]
    aucs, advs = [], []
    for _ in range(n_boot):
        bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        sb = np.concatenate([s_t[bp], s_t[bn]])
        yb = np.concatenate([np.ones(len(bp), int), np.zeros(len(bn), int)])
        aucs.append(roc_auc_score(yb, sb))
        advs.append((s_t[bp] >= threshold).mean() - (s_t[bn] >= threshold).mean())
    lo_q, hi_q = (1 - config.CONFIDENCE_LEVEL) / 2 * 100, (1 + config.CONFIDENCE_LEVEL) / 2 * 100
    auc_ci = (float(np.percentile(aucs, lo_q)), float(np.percentile(aucs, hi_q)))
    adv_ci = (float(np.percentile(advs, lo_q)), float(np.percentile(advs, hi_q)))

    return {
        "n_members_used": len(members), "n_non_members_used": len(non_members),
        "n_calibration": len(cal_idx), "n_evaluation": len(test_idx),
        # None means the calibration half found no threshold better than guessing, so the attack predicts nobody
        "threshold_distance": (-threshold if np.isfinite(threshold) else None),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "TPR": tpr, "FPR": fpr,
        "Balanced_Accuracy": (tpr + (1 - fpr)) / 2,
        "Accuracy": (tp + tn) / len(y_t),
        "Majority_Baseline": max(np.mean(y_t), 1 - np.mean(y_t)),
        "Precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "ROC_AUC": auc, "ROC_AUC_CI": auc_ci,
        "Attack_Advantage": float(advantage), "Attack_Advantage_CI": adv_ci,
        "distinguishable_from_chance": bool(auc_ci[0] > 0.5),
        "y_test": y_t, "scores_test": s_t,
        "dist_members": dist_m, "dist_non_members": dist_n,
        "n_gower_columns": space.n_columns,
    }


# ------------------------------------------------------------------ DCR / NNDR summaries
def _summary(values_m, values_n, exact_zero=False):
    def row(name, v):
        r = {"Group": name, "Mean": v.mean(), "Median": np.median(v),
             "Minimum": v.min(), "5th percentile": np.percentile(v, 5)}
        if exact_zero:
            r["Exact match rate (distance = 0)"] = float(np.mean(v == 0))
        return r
    return pd.DataFrame([row("Members", values_m), row("Non-members", values_n)])


def dcr_summary(mia):
    m, n = mia["dist_members"]["D1"].to_numpy(), mia["dist_non_members"]["D1"].to_numpy()
    table = _summary(m, n, exact_zero=True)
    med_n = float(np.median(n))
    p = float(mannwhitneyu(m, n, alternative="less").pvalue)
    comparison = {
        "median_ratio_members_over_nonmembers": float(np.median(m) / med_n) if med_n > 0 else float("nan"),
        "share_members_closer_than_holdout_median": float(np.mean(m < med_n)),
        "mann_whitney_p_members_closer": p,
    }
    return table, comparison


def nndr_summary(mia):
    return _summary(mia["dist_members"]["Ratio"].to_numpy(), mia["dist_non_members"]["Ratio"].to_numpy())


# ------------------------------------------------------------------ verdict
def classify_risk(advantage):
    if advantage >= config.RISK_HIGH_ADVANTAGE:
        return "HIGH"
    if advantage >= config.RISK_MODERATE_ADVANTAGE:
        return "MODERATE"
    return "LOW"


def privacy_score_from_advantage(advantage):
    return float(1.0 - min(max(advantage, 0.0), 1.0))
