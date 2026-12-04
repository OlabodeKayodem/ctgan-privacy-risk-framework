import os

import numpy as np
import pandas as pd
import streamlit as st

from utils.dataset_utils import (COMMON_MISSING_TOKENS, explain_categorical_suggestions, make_metadata,
                                 normalize_missing_tokens_with_counts)
from utils.navigation import page_navigation
from utils.storage import (clear_model_artifacts, load_dataset_config, load_metadata, load_preprocessing_log,
                           load_processed_dataset, load_settings, load_uploaded_dataset, save_dataset_config,
                           save_metadata, save_preprocessing_log, save_processed_dataset, save_settings)

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("🧹 Dataset Preprocessing & Schema Configuration")
st.markdown("""
Prepare any supported tabular dataset for CTGAN. Every automatic decision is shown to you,
and every change made to your data is written to a **Preprocessing Log** that is saved and
included in the final report.
""")

settings = load_settings()

# Always start from the ORIGINAL upload, so re-applying settings never compounds earlier changes.
raw = load_uploaded_dataset()
if raw is None:
    raw = st.session_state.get("dataset")
if raw is None:
    st.warning("Please upload a dataset first.")
    st.stop()
raw = raw.copy()


def to_text(series):
    """Text form of a categorical column. Whole-number floats become '1', not '1.0', so codes stay consistent."""
    def conv(v):
        if pd.isna(v):
            return pd.NA
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v)
    return series.map(conv).astype("string")


# ------------------------------------------------------------------ 1. missing markers
st.header("1. Missing-Value Markers")
normalize_tokens = st.checkbox(
    "Convert text markers to true missing values", value=True,
    help="Markers converted: " + ", ".join(repr(t) for t in COMMON_MISSING_TOKENS),
)
st.caption("Markers: " + ", ".join(repr(t) for t in COMMON_MISSING_TOKENS) +
           ". Note that '-' may be a legitimate value in some datasets; untick the box if so.")
extra_text = st.text_input("Additional markers to treat as missing (comma separated, optional)", value="",
                           help="Example: ? is the missing marker in the Adult dataset. Nothing extra is converted unless you list it here.")
extra_tokens = [t.strip() for t in extra_text.split(",") if t.strip()]
if extra_tokens:
    st.caption("Also converting: " + ", ".join(repr(t) for t in extra_tokens))
if normalize_tokens or extra_tokens:
    df_view, token_counts = normalize_missing_tokens_with_counts(raw, extra_tokens, use_common=normalize_tokens)
else:
    df_view, token_counts = raw.copy(), pd.Series(0, index=raw.columns, dtype=int)
changed = token_counts[token_counts > 0]
if len(changed):
    st.dataframe(changed.rename("Cells converted to missing").reset_index().rename(columns={"index": "Column"}),
                 use_container_width=True, hide_index=True)
else:
    st.caption("No text markers were found.")

# ------------------------------------------------------------------ 2. column types
st.header("2. Column-Type Configuration")
rules = explain_categorical_suggestions(df_view)
st.write("The table shows the exact rule behind every automatic suggestion. You make the final choice.")
st.dataframe(rules, use_container_width=True, hide_index=True)

suggested = rules.loc[rules["Suggested categorical"], "Column"].tolist()
previous = [c for c in (load_dataset_config() or {}).get("categorical_columns", suggested) if c in df_view.columns]
categorical_columns = st.multiselect("Categorical columns", options=df_view.columns.tolist(), default=previous,
                                     help="Discrete categories and numeric codes (sex, occupation code, and so on).")
numeric_columns = [c for c in df_view.columns if c not in categorical_columns]
left, right = st.columns(2)
left.subheader("Categorical")
left.write(categorical_columns)
right.subheader("Numerical / other")
right.write(numeric_columns)

# ------------------------------------------------------------------ 3. treatment
st.header("3. Missing-Value Treatment")
remove_duplicates = st.checkbox("Remove duplicate records", value=settings.get("remove_duplicates", True))
numeric_options = ["Median", "Mean", "Zero", "Do Nothing"]
categorical_options = ["Unknown", "Mode", "Do Nothing"]
fill_numeric = st.selectbox("Numerical missing values", numeric_options,
                            index=numeric_options.index(settings.get("fill_numeric", "Median"))
                            if settings.get("fill_numeric", "Median") in numeric_options else 0)
fill_categorical = st.selectbox("Categorical missing values", categorical_options,
                                index=categorical_options.index(settings.get("fill_categorical", "Unknown"))
                                if settings.get("fill_categorical", "Unknown") in categorical_options else 0)

if st.button("🚀 Apply Preprocessing", type="primary"):
    processed = df_view.copy()
    rows_before = len(processed)
    if remove_duplicates:
        processed = processed.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before - len(processed)

    log = []
    for col in numeric_columns:
        entry = {"Column": col, "Role": "numerical", "Text markers converted": int(token_counts.get(col, 0)),
                 "Values that could not be converted to numbers": 0}
        if not pd.api.types.is_numeric_dtype(processed[col]):
            na_before = int(processed[col].isna().sum())
            converted = pd.to_numeric(processed[col], errors="coerce")
            if converted.notna().any():
                entry["Values that could not be converted to numbers"] = int(converted.isna().sum()) - na_before
                processed[col] = converted
        entry["Missing before fill"] = int(processed[col].isna().sum())
        fill_value = None
        if fill_numeric == "Median":
            fill_value = processed[col].median()
        elif fill_numeric == "Mean":
            fill_value = processed[col].mean()
        elif fill_numeric == "Zero":
            fill_value = 0
        if fill_value is not None:
            fill_value = 0 if pd.isna(fill_value) else fill_value
            processed[col] = processed[col].fillna(fill_value)
        entry["Fill rule"] = fill_numeric
        entry["Fill value"] = "none" if fill_value is None else str(round(float(fill_value), 6))
        entry["Missing after fill"] = int(processed[col].isna().sum())
        if not pd.api.types.is_numeric_dtype(processed[col]):
            entry["Warning"] = "Selected as numerical but the column is not numeric. Consider marking it categorical."
        log.append(entry)

    for col in categorical_columns:
        processed[col] = to_text(processed[col])
        entry = {"Column": col, "Role": "categorical", "Text markers converted": int(token_counts.get(col, 0)),
                 "Values that could not be converted to numbers": 0,
                 "Missing before fill": int(processed[col].isna().sum())}
        fill_value = None
        if fill_categorical == "Unknown":
            fill_value = "Unknown"
        elif fill_categorical == "Mode":
            mode = processed[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "Unknown"
        if fill_value is not None:
            processed[col] = processed[col].fillna(fill_value)
        entry["Fill rule"] = fill_categorical
        entry["Fill value"] = "none" if fill_value is None else str(fill_value)
        entry["Missing after fill"] = int(processed[col].isna().sum())
        log.append(entry)

    summary = {"extra_missing_markers": extra_tokens, "rows_before": rows_before, "duplicates_removed": duplicates_removed, "rows_after": len(processed),
               "remove_duplicates": remove_duplicates, "fill_numeric": fill_numeric, "fill_categorical": fill_categorical}

    # Anything built from an older dataset or schema is now invalid and is deleted from disk, not just from memory.
    clear_model_artifacts()
    for key in ["ctgan_model", "synthetic_data", "members", "non_members", "synthetic_source", "mia_split_type",
                "utility_run", "privacy_run", "ctgan_training_rows", "ctgan_training_mode"]:
        st.session_state.pop(key, None)

    config = {"categorical_columns": categorical_columns, "numeric_columns": numeric_columns,
              "rows": len(processed), "columns": processed.columns.tolist()}
    st.session_state.update({"dataset": processed, "categorical_columns": categorical_columns, "dataset_config": config})
    save_dataset_config(config)
    save_processed_dataset(processed)
    save_settings({"remove_duplicates": remove_duplicates, "fill_numeric": fill_numeric, "fill_categorical": fill_categorical})
    save_preprocessing_log({"summary": summary, "columns": log})

    metadata = make_metadata(processed, categorical_columns)
    st.session_state["metadata"] = metadata
    st.session_state["metadata_dict"] = metadata.to_dict()
    save_metadata(metadata)
    st.success("Preprocessing and metadata configuration completed. Any earlier model, synthetic data and results were cleared because they no longer match this schema.")

# ------------------------------------------------------------------ results
saved_log = load_preprocessing_log()
if "dataset" in st.session_state and st.session_state.get("dataset_config"):
    processed = st.session_state["dataset"]
    st.divider()
    st.header("Processed Dataset")
    st.dataframe(processed.head(10), use_container_width=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(processed))
    c2.metric("Columns", processed.shape[1])
    c3.metric("Missing Values", int(processed.isna().sum().sum()))
    c4.metric("Duplicates", int(processed.duplicated().sum()))
    st.download_button("⬇ Download Processed Dataset", processed.to_csv(index=False), "processed_dataset.csv", "text/csv")

    if saved_log:
        st.subheader("Preprocessing Log")
        s = saved_log["summary"]
        st.write(f"Rows before: **{s['rows_before']:,}** | duplicates removed: **{s['duplicates_removed']:,}** | rows after: **{s['rows_after']:,}**")
        st.dataframe(pd.DataFrame(saved_log["columns"]), use_container_width=True, hide_index=True)

    metadata_dict = st.session_state.get("metadata_dict") or load_metadata()
    if metadata_dict:
        with st.expander("Detected SDV Metadata"):
            st.json(metadata_dict)

st.divider()
if st.button("🗑 Clear Processed Dataset and Metadata"):
    for path in ["data/processed_dataset.csv", "models/metadata.json", "results/dataset_config.json", "results/preprocessing_log.json"]:
        if os.path.exists(path):
            os.remove(path)
    clear_model_artifacts()
    for key in ["metadata", "metadata_dict", "categorical_columns", "dataset_config", "ctgan_model", "synthetic_data",
                "members", "non_members", "synthetic_source", "mia_split_type", "utility_run", "privacy_run"]:
        st.session_state.pop(key, None)
    st.session_state["dataset"] = load_uploaded_dataset()
    st.success("Processed dataset, schema configuration, metadata and everything derived from them were cleared.")
    st.rerun()

page_navigation(previous_page="pages/2_Upload_Dataset.py", home_page="app.py", next_page="pages/4_Train_CTGAN.py")
