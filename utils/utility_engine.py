"""
One function evaluates ANY synthetic dataset (CTGAN, an uploaded file, or a reference generator)
with identical code, so results are directly comparable.
"""
import numpy as np
import pandas as pd

from . import config
from .dataset_utils import get_categorical_columns, get_numeric_columns, prepare_ml_features
from .ml_utility import run_classification, run_regression
from .privacy_metrics import canonical_str
from .quality_metrics import library_crosscheck, quality_report, validity_report
from .stat_metrics import categorical_table, ks_table, statistical_fidelity, wasserstein_table


def evaluate_utility(original, synthetic, categorical_columns, task_type, target_column, repeats,
                     classifier_factories, regressor_factories, metadata=None, crosscheck=False, holdout=None):
    """holdout = (members, non_members) tests every model on records the generator never saw. None = random splits."""
    out = {"notes": [], "task": task_type if target_column else None, "target": target_column, "repeats": repeats}

    # ---- 1. data quality (own implementation)
    q = quality_report(original, synthetic, categorical_columns)
    v = validity_report(original, synthetic, categorical_columns)
    out.update({"shapes": q["shapes"], "pairs": q["pairs"], "shapes_score": q["shapes_score"],
                "pairs_score": q["pairs_score"], "quality": q["quality"],
                "validity_table": v["table"], "diagnostic": v["score"],
                "identical_row_share": v["synthetic_rows_identical_to_a_real_row"]})
    out["crosscheck"] = library_crosscheck(original, synthetic, metadata) if crosscheck and metadata is not None else None
    skipped_pairs = int(q["pairs"]["Score"].isna().sum())
    if skipped_pairs:
        out["notes"].append(f"{skipped_pairs} column pair(s) were excluded from Column Pair Trends because a column is constant "
                            "(correlation undefined). They are listed in the pair table with the reason.")

    # ---- 2. predictive utility
    out.update({"predictive": None, "predictive_table": pd.DataFrame(), "predictive_detail": pd.DataFrame(),
                "model_agreement": pd.DataFrame(), "importance_tables": {}, "protocol": None})
    if target_column is not None:
        use_holdout = holdout is not None
        if use_holdout:
            train_raw = holdout[0].dropna(subset=[target_column])
            test_raw = holdout[1].dropna(subset=[target_column])
        else:
            train_raw, test_raw = original.dropna(subset=[target_column]), None
        syn = synthetic.dropna(subset=[target_column])
        out["protocol"] = "holdout" if use_holdout else "random_split"

        if task_type == "Classification":
            y_train = canonical_str(train_raw[target_column]).to_numpy()
            y_syn = canonical_str(syn[target_column]).to_numpy()
            y_test = canonical_str(test_raw[target_column]).to_numpy() if use_holdout else None
            only_syn = sorted(set(y_syn) - set(y_train))
            if only_syn:
                out["notes"].append(f"Target classes that appear only in the synthetic data: {only_syn}. They can never be predicted correctly on real test rows.")
        else:
            def numeric_rows(df):
                y = pd.to_numeric(df[target_column], errors="coerce")
                return df[y.notna()], y[y.notna()].to_numpy()
            before = len(train_raw) + len(syn) + (len(test_raw) if use_holdout else 0)
            train_raw, y_train = numeric_rows(train_raw)
            syn, y_syn = numeric_rows(syn)
            y_test = None
            if use_holdout:
                test_raw, y_test = numeric_rows(test_raw)
            dropped = before - len(train_raw) - len(syn) - (len(test_raw) if use_holdout else 0)
            if dropped:
                out["notes"].append(f"{dropped} rows with a non-numeric target were dropped (not replaced by zero).")

        parts = [train_raw] + ([test_raw] if use_holdout else [])
        real_features = pd.concat(parts, ignore_index=True).drop(columns=[target_column])
        X_all, X_syn = prepare_ml_features(real_features, syn.drop(columns=[target_column]), categorical_columns)
        X_train = X_all.iloc[: len(train_raw)].reset_index(drop=True)
        X_test = X_all.iloc[len(train_raw):].reset_index(drop=True) if use_holdout else None
        runner, factories = ((run_classification, classifier_factories) if task_type == "Classification"
                             else (run_regression, regressor_factories))
        table, detail, score, imp = runner(X_train, y_train, X_syn, y_syn, factories, repeats=repeats, X_test=X_test, y_test=y_test)
        out.update({"predictive": score, "predictive_table": table, "predictive_detail": detail,
                    "model_agreement": imp["agreement"], "importance_tables": imp["tables"]})

    # ---- 3. statistical similarity
    numeric_cols = get_numeric_columns(original, categorical_columns)
    cat_cols = get_categorical_columns(original, categorical_columns)
    skipped = [c for c in original.columns if c not in numeric_cols and c not in cat_cols]
    if skipped:
        out["notes"].append(f"Columns not compared statistically because they are neither numerical nor marked categorical: {skipped}")
    out["ks"] = ks_table(original, synthetic, numeric_cols)
    out["wd"] = wasserstein_table(original, synthetic, numeric_cols)
    out["cat"] = categorical_table(original, synthetic, cat_cols)
    out["statistical"], out["stat_components"] = statistical_fidelity(out["ks"], out["wd"], out["cat"])
    if out["statistical"] is None:
        out["notes"].append("No numerical or categorical columns could be compared, so statistical fidelity is unavailable.")

    # ---- 4. composite with explicit, rescaled weights
    parts_w = {"Data quality": (out["quality"], config.WEIGHT_QUALITY),
               "Predictive utility": (out["predictive"], config.WEIGHT_PREDICTIVE),
               "Statistical fidelity": (out["statistical"], config.WEIGHT_STATISTICAL)}
    used = {k: v_ for k, v_ in parts_w.items() if v_[0] is not None}
    total = sum(w for _, w in used.values())
    out["weights"] = {k: w / total for k, (_, w) in used.items()} if total else {}
    out["composite"] = float(np.clip(sum(s * w / total for s, w in used.values()), 0, 1)) if total else None
    return out
