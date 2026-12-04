"""
Data quality metrics implemented in plain code (this replaces relying on the SDMetrics library).

Every column score and every pair score is returned, so nothing is hidden inside an aggregate.
The definitions follow the published SDMetrics documentation:
  * KSComplement          = 1 - KS statistic                           (numerical column)
  * TVComplement          = 1 - 0.5 * sum |p_real - p_synth|           (categorical column)
  * CorrelationSimilarity = 1 - |corr_real - corr_synth| / 2           (numerical pair)
  * ContingencySimilarity = 1 - 0.5 * sum |joint_real - joint_synth|   (pair with a categorical column;
                            numerical columns are cut into equal-width bins of the REAL range first)
Because they are re-implemented, small differences from the library are possible (for example in how
missing values or bin edges are handled). `library_crosscheck` shows both numbers side by side.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import config
from .privacy_metrics import MISSING, canonical_str


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def _tv_complement(real_labels, syn_labels):
    """1 minus total variation distance between two sets of labels."""
    r = pd.Series(real_labels).value_counts(normalize=True)
    s = pd.Series(syn_labels).value_counts(normalize=True)
    cats = r.index.union(s.index)
    diff = np.abs(r.reindex(cats, fill_value=0).to_numpy() - s.reindex(cats, fill_value=0).to_numpy())
    return float(1.0 - 0.5 * diff.sum())


# ------------------------------------------------------------------ column shapes
def column_shapes(real, syn, categorical_columns):
    cats = set(categorical_columns or [])
    rows = []
    for col in real.columns:
        if col in cats:
            rows.append((col, "TVComplement", _tv_complement(canonical_str(real[col]), canonical_str(syn[col]))))
        else:
            r, s = _num(real, col).dropna(), _num(syn, col).dropna()
            if len(r) and len(s):
                rows.append((col, "KSComplement", float(1.0 - ks_2samp(r, s).statistic)))
    return pd.DataFrame(rows, columns=["Column", "Metric", "Score"])


# ------------------------------------------------------------------ column pair trends
def _labels(real, syn, col, is_cat, bins):
    """Text labels for a column. Numerical columns are cut into equal-width bins of the real range."""
    if is_cat:
        return canonical_str(real[col]).to_numpy(), canonical_str(syn[col]).to_numpy()
    r, s = _num(real, col).to_numpy(float), _num(syn, col).to_numpy(float)
    lo, hi = np.nanmin(r), np.nanmax(r)
    inner = np.linspace(lo, hi, bins + 1)[1:-1] if hi > lo else np.array([])

    def cut(x):
        out = np.full(len(x), MISSING, dtype=object)
        ok = ~np.isnan(x)
        out[ok] = np.clip(np.digitize(x[ok], inner), 0, bins - 1).astype(str)
        return out
    return cut(r), cut(s)


def _correlation(df, a, b):
    pair = pd.DataFrame({"a": _num(df, a), "b": _num(df, b)}).dropna()
    if len(pair) < 2 or pair["a"].nunique() < 2 or pair["b"].nunique() < 2:
        return np.nan
    return float(pair["a"].corr(pair["b"]))


def column_pair_trends(real, syn, categorical_columns, bins=config.PAIR_TREND_BINS):
    cats = set(categorical_columns or [])
    usable = [c for c in real.columns if c in cats or _num(real, c).notna().any()]
    cache = {}

    def labels(col):
        if col not in cache:
            cache[col] = _labels(real, syn, col, col in cats, bins)
        return cache[col]

    rows = []
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            if a not in cats and b not in cats:
                rc, sc = _correlation(real, a, b), _correlation(syn, a, b)
                if np.isnan(rc) or np.isnan(sc):
                    # kept in the table (never silently dropped) but excluded from the average
                    rows.append((a, b, "CorrelationSimilarity", rc, sc, np.nan,
                                 "skipped: a column is constant or has fewer than 2 complete pairs"))
                    continue
                rows.append((a, b, "CorrelationSimilarity", rc, sc, 1.0 - abs(rc - sc) / 2.0, ""))
            else:
                (ra, sa), (rb, sb) = labels(a), labels(b)
                real_joint = np.char.add(np.char.add(ra.astype(str), "||"), rb.astype(str))
                syn_joint = np.char.add(np.char.add(sa.astype(str), "||"), sb.astype(str))
                rows.append((a, b, "ContingencySimilarity", np.nan, np.nan, _tv_complement(real_joint, syn_joint), ""))
    return pd.DataFrame(rows, columns=["Column 1", "Column 2", "Metric", "Real correlation",
                                       "Synthetic correlation", "Score", "Note"])


def quality_report(real, syn, categorical_columns):
    shapes = column_shapes(real, syn, categorical_columns)
    pairs = column_pair_trends(real, syn, categorical_columns)
    shapes_score = float(shapes["Score"].mean()) if len(shapes) else None
    valid_pairs = pairs["Score"].dropna()
    pairs_score = float(valid_pairs.mean()) if len(valid_pairs) else None
    parts = [v for v in (shapes_score, pairs_score) if v is not None]
    return {"shapes": shapes, "pairs": pairs, "shapes_score": shapes_score, "pairs_score": pairs_score,
            "quality": float(np.mean(parts)) if parts else None}


# ------------------------------------------------------------------ validity
def _row_signatures(df, columns):
    canon = pd.DataFrame({c: canonical_str(df[c]) for c in columns})
    return pd.util.hash_pandas_object(canon, index=False).to_numpy()


def validity_report(real, syn, categorical_columns):
    cats = set(categorical_columns or [])
    rows = []
    for col in real.columns:
        if col in cats:
            known = set(canonical_str(real[col]))
            rows.append((col, "CategoryAdherence", float(canonical_str(syn[col]).isin(known).mean())))
        else:
            r, s = _num(real, col).dropna(), _num(syn, col).dropna()
            if len(r) and len(s):
                rows.append((col, "BoundaryAdherence", float(((s >= r.min()) & (s <= r.max())).mean())))
    table = pd.DataFrame(rows, columns=["Column", "Metric", "Score"])
    copy_share = float(np.isin(_row_signatures(syn, list(real.columns)), _row_signatures(real, list(real.columns))).mean())
    return {"table": table, "score": float(table["Score"].mean()) if len(table) else None,
            "synthetic_rows_identical_to_a_real_row": copy_share}


# ------------------------------------------------------------------ optional cross-check
def library_crosscheck(real, syn, metadata):
    """Run the SDMetrics library if installed. Returns None when it is not installed."""
    try:
        from sdmetrics.reports.single_table import QualityReport
    except ImportError:
        return None
    try:
        report = QualityReport()
        report.generate(real_data=real, synthetic_data=syn, metadata=metadata, verbose=False)
        props = report.get_properties().set_index("Property")
        return {"quality": float(report.get_score()),
                "shapes": float(props.loc["Column Shapes", "Score"]),
                "pairs": float(props.loc["Column Pair Trends", "Score"])}
    except Exception as exc:
        return {"error": str(exc)}
