"""
Statistical similarity metrics. Every score is bounded to [0, 1] and unit-free, so
averaging across columns with different scales is mathematically meaningful.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance

from .privacy_metrics import canonical_str

KS_COLS = ["Column", "KS Statistic", "P-value"]
WD_COLS = ["Column", "Wasserstein (raw units)", "Real column range", "Normalised Wasserstein"]
CAT_COLS = ["Column", "Categories", "Total Variation Distance", "Chi-Square", "P-value",
            "Share of cells with expected count < 5"]


def _numeric(df, col):
    return pd.to_numeric(df[col], errors="coerce").dropna()


def ks_table(real, syn, numeric_columns):
    rows = []
    for col in numeric_columns:
        r, s = _numeric(real, col), _numeric(syn, col)
        if len(r) and len(s):
            stat, p = ks_2samp(r, s)
            rows.append({"Column": col, "KS Statistic": float(stat), "P-value": float(p)})
    return pd.DataFrame(rows, columns=KS_COLS)


def wasserstein_table(real, syn, numeric_columns):
    """Wasserstein distance divided by the real column range, so every column is in [0, 1]."""
    rows = []
    for col in numeric_columns:
        r, s = _numeric(real, col), _numeric(syn, col)
        if not (len(r) and len(s)):
            continue
        wd = float(wasserstein_distance(r, s))
        rng = float(r.max() - r.min())
        norm = min(wd / rng, 1.0) if rng > 0 else (0.0 if wd == 0 else 1.0)
        rows.append({"Column": col, "Wasserstein (raw units)": wd,
                     "Real column range": rng, "Normalised Wasserstein": norm})
    return pd.DataFrame(rows, columns=WD_COLS)


def categorical_table(real, syn, categorical_columns):
    """Total variation distance (the score) plus chi-square (informational only)."""
    rows = []
    for col in categorical_columns:
        rc = canonical_str(real[col]).value_counts()
        sc = canonical_str(syn[col]).value_counts()
        cats = sorted(set(rc.index) | set(sc.index))
        r = np.array([rc.get(c, 0) for c in cats], dtype=float)
        s = np.array([sc.get(c, 0) for c in cats], dtype=float)
        if r.sum() == 0 or s.sum() == 0:
            continue
        tvd = float(0.5 * np.abs(r / r.sum() - s / s.sum()).sum())
        chi2 = p = low = np.nan
        if len(cats) >= 2:
            try:
                chi2, p, _, expected = chi2_contingency(np.vstack([r, s]))
                low = float(np.mean(expected < 5))
            except ValueError:
                pass
        rows.append({"Column": col, "Categories": len(cats), "Total Variation Distance": tvd,
                     "Chi-Square": chi2, "P-value": p, "Share of cells with expected count < 5": low})
    return pd.DataFrame(rows, columns=CAT_COLS)


def statistical_fidelity(ks, wd, cat):
    """Equal-weight average of the components that exist. Missing components are reported, not invented."""
    comps = {}
    if len(ks):
        comps["KS (1 minus mean KS statistic)"] = float(np.clip(1 - ks["KS Statistic"].mean(), 0, 1))
    if len(wd):
        comps["Wasserstein (1 minus mean normalised distance)"] = float(np.clip(1 - wd["Normalised Wasserstein"].mean(), 0, 1))
    if len(cat):
        comps["Categorical (1 minus mean total variation distance)"] = float(np.clip(1 - cat["Total Variation Distance"].mean(), 0, 1))
    value = float(np.mean(list(comps.values()))) if comps else None
    return value, comps
