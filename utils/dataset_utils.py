import random
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

COMMON_MISSING_TOKENS = [
    "Missing", "missing", "MISSING", "NA", "N/A", "na", "n/a",
    "NaN", "nan", "NULL", "null", "None", "none", "-", ""
]


# ------------------------------------------------------------------ reproducibility
def set_global_seed(seed):
    """Seed every random source CTGAN touches (python, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ missing values
def normalize_missing_tokens_with_counts(df, extra_tokens=(), use_common=True):
    """Convert text markers to real missing values AND report how many cells changed per column."""
    out = df.copy()
    counts = pd.Series(0, index=out.columns, dtype=int)
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            mask = s.isin((list(COMMON_MISSING_TOKENS) if use_common else []) + list(extra_tokens))
            counts[col] = int(mask.sum())
            if mask.any():
                out[col] = s.mask(mask, np.nan)
    return out, counts


def normalize_missing_tokens(df):
    return normalize_missing_tokens_with_counts(df)[0]


# ------------------------------------------------------------------ categorical detection
def explain_categorical_suggestions(df, max_unique=20, max_unique_large=50, max_ratio=0.05):
    """Every automatic suggestion comes with the exact rule that produced it."""
    n = max(len(df), 1)
    rows = []
    for col in df.columns:
        s = df[col]
        nunique = int(s.nunique(dropna=True))
        ratio = nunique / n
        if pd.api.types.is_bool_dtype(s):
            cat, why = True, "boolean column"
        elif pd.api.types.is_numeric_dtype(s):
            if nunique <= max_unique:
                cat, why = True, f"numeric with at most {max_unique} distinct values (treated as codes)"
            elif nunique <= max_unique_large and ratio <= max_ratio:
                cat, why = True, f"numeric with at most {max_unique_large} distinct values and distinct/rows at most {max_ratio:.0%}"
            else:
                cat, why = False, "numeric with many distinct values (treated as continuous)"
        elif pd.api.types.is_datetime64_any_dtype(s):
            cat, why = False, "date/time column (treated as numerical / other)"
        else:
            cat, why = True, "text column"
        rows.append({"Column": col, "Data type": str(s.dtype), "Distinct values": nunique,
                     "Distinct / rows": round(ratio, 4), "Suggested categorical": cat, "Rule applied": why})
    return pd.DataFrame(rows)


def suggest_categorical_columns(df, max_unique=20, max_ratio=0.05):
    table = explain_categorical_suggestions(df, max_unique=max_unique, max_ratio=max_ratio)
    return table.loc[table["Suggested categorical"], "Column"].tolist()


def make_metadata(df, categorical_columns=None):
    """Detect SDV metadata, then override explicitly selected categorical columns."""
    from sdv.metadata import SingleTableMetadata
    categorical_columns = list(categorical_columns or [])
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=df)
    for col in categorical_columns:
        if col in df.columns:
            metadata.update_column(column_name=col, sdtype="categorical")
    return metadata


def get_numeric_columns(df, categorical_columns=None):
    categorical_columns = set(categorical_columns or [])
    return [c for c in df.select_dtypes(include=np.number).columns if c not in categorical_columns]


def get_categorical_columns(df, categorical_columns=None):
    if categorical_columns is not None:
        return [c for c in categorical_columns if c in df.columns]
    return df.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()


# ------------------------------------------------------------------ membership split
def make_mia_split(df, holdout_fraction, seed=42):
    """
    Split real records into members (CTGAN training) and non-members (holdout).
    Identical rows are kept together, so an exact copy of a member can never appear
    in the holdout (it would be a member in disguise and would corrupt the attack).
    """
    df = df.reset_index(drop=True)
    signature = pd.util.hash_pandas_object(df.astype(str), index=False).to_numpy()
    unique = np.unique(signature)
    if len(unique) < 4:
        raise ValueError("Too few distinct records to create a member / non-member split.")
    _, holdout_sigs = train_test_split(unique, test_size=holdout_fraction, random_state=seed)
    is_hold = np.isin(signature, holdout_sigs)
    members = df[~is_hold].reset_index(drop=True)
    non_members = df[is_hold].reset_index(drop=True)
    info = {
        "total_rows": len(df), "distinct_rows": int(len(unique)),
        "duplicate_rows": int(len(df) - len(unique)),
        "members": len(members), "non_members": len(non_members),
        "requested_holdout": holdout_fraction,
        "achieved_holdout": len(non_members) / len(df),
        "seed": seed,
    }
    return members, non_members, info


# ------------------------------------------------------------------ ML helpers
def candidate_classification_targets(df):
    """Columns suitable for multiclass / binary classification."""
    candidates = []
    n = max(len(df), 1)
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if 2 <= nunique <= min(50, max(2, int(0.2 * n))):
            candidates.append(col)
    return candidates


def safe_column_name(value):
    text = re.sub(r"[^A-Za-z0-9_]+", "_", str(value))
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "feature"


def _unique_names(names):
    """Make column names safe AND unique. Colliding names get a numeric suffix; nothing is dropped."""
    seen, out = set(), []
    for raw in names:
        base = safe_column_name(raw)
        name, i = base, 1
        while name in seen:
            i += 1
            name = f"{base}_{i}"
        seen.add(name)
        out.append(name)
    return out


def prepare_ml_features(train_df, test_df, categorical_columns=None):
    """One-hot encode categoricals consistently across both frames (categories come from both)."""
    categorical = set(get_categorical_columns(train_df, categorical_columns))
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    parts = []
    for col in combined.columns:
        if col in categorical:
            parts.append(pd.get_dummies(combined[col].astype("string").fillna("<MISSING>"), prefix=col, dtype=float))
        else:
            numeric = pd.to_numeric(combined[col], errors="coerce")
            median = numeric.median()
            parts.append(pd.DataFrame({col: numeric.fillna(0.0 if pd.isna(median) else median)}))
    encoded = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=combined.index)
    encoded.columns = _unique_names(encoded.columns)
    return encoded.iloc[: len(train_df)].copy(), encoded.iloc[len(train_df):].copy()
