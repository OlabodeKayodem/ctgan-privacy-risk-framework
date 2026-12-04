import os

import pandas as pd
import streamlit as st

from utils import config
from utils.dataset_utils import set_global_seed
from utils.navigation import page_navigation
from utils.privacy_metrics import canonical_str
from utils.state import restore_session
from utils.storage import (SYNTHETIC_DATA_FILE, clear_evaluation_results, clear_synthetic_artifacts, load_ctgan_model,
                           load_processed_dataset, load_training_config, save_synthetic_dataset, save_synthetic_meta)
from sdv.single_table import CTGANSynthesizer

st.set_page_config(page_title="Generate Synthetic Data", page_icon="📄", layout="wide")
st.title("📄 Generate or Upload Synthetic Data")
st.markdown("""
Use the trained CTGAN model or upload synthetic tabular data from another generator.
The pipeline checks schema compatibility rather than assuming a particular dataset.
""")

restore_session()
original = st.session_state.get("dataset")
if original is None:
    original = load_processed_dataset()
if original is None:
    st.warning("Please upload and preprocess the original dataset first.")
    st.stop()
st.session_state["dataset"] = original

mode = st.radio("Synthetic data source", ["Generate using CTGAN", "Upload Existing Synthetic Dataset"], horizontal=True)

if mode == "Generate using CTGAN":
    model = st.session_state.get("ctgan_model")
    if model is None:
        model_path = load_ctgan_model()
        if model_path:
            model = CTGANSynthesizer.load(model_path)
            st.session_state["ctgan_model"] = model
    if model is None:
        st.warning("Please train the CTGAN model first.")
        st.stop()

    training_cfg = load_training_config() or {}
    if training_cfg and training_cfg.get("dataset_rows") != len(original):
        st.error("The saved CTGAN model was trained on a dataset with a different number of rows than the current "
                 "processed dataset. Retrain CTGAN before generating.")
        st.stop()
    if training_cfg and not training_cfg.get("holdout_enabled", True):
        st.warning("This model was trained without a holdout set, so the privacy evaluation will not be available.")

    rows = st.number_input("Number of Synthetic Records", min_value=10, max_value=1_000_000, value=len(original), step=10,
                           help="The number of synthetic rows changes DCR values (more synthetic rows means smaller distances). Keep it fixed when comparing runs.")
    random_seed = int(st.number_input("Random Seed", value=config.RANDOM_SEED, step=1))

    if st.button("🚀 Generate Synthetic Dataset", type="primary"):
        set_global_seed(random_seed)
        with st.spinner("Generating synthetic data..."):
            synthetic = model.sample(num_rows=int(rows))
        clear_evaluation_results()  # earlier scores belong to a different synthetic dataset
        for key in ["utility_run", "privacy_run"]:
            st.session_state.pop(key, None)
        st.session_state["synthetic_data"] = synthetic
        st.session_state["synthetic_source"] = "CTGAN"
        st.session_state["mia_split_type"] = "ctgan_training_holdout"
        save_synthetic_dataset(synthetic)
        save_synthetic_meta({"source": "CTGAN", "mia_split_type": "ctgan_training_holdout", "seed": random_seed, "rows": int(rows)})
        st.success("Synthetic dataset generated successfully.")

    if st.button("🔁 Check that sampling is reproducible"):
        with st.spinner("Sampling twice with the same seed..."):
            set_global_seed(random_seed)
            first = model.sample(num_rows=200).reset_index(drop=True)
            set_global_seed(random_seed)
            second = model.sample(num_rows=200).reset_index(drop=True)
        if first.equals(second):
            st.success("Identical: the same seed gave exactly the same synthetic data on this machine.")
        else:
            st.warning("Not identical: the same seed gave different synthetic data on this machine (for example GPU or library behaviour). "
                       "Results can vary slightly between runs, so judge the generator on averages and on the reference generators, not on one draw.")

else:
    uploaded = st.file_uploader("Upload Synthetic Dataset (CSV)", type=["csv"])
    if uploaded is not None:
        signature = (uploaded.name, uploaded.size)
        if st.session_state.get("_synthetic_upload_signature") != signature:
            try:
                synthetic = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Unable to read the synthetic dataset: {exc}")
                st.stop()
            if set(synthetic.columns) != set(original.columns):
                missing = [c for c in original.columns if c not in synthetic.columns]
                extra = [c for c in synthetic.columns if c not in original.columns]
                st.error(f"Schema mismatch. Missing columns: {missing}. Extra columns: {extra}.")
                st.stop()
            synthetic = synthetic[original.columns]
            clear_evaluation_results()
            for key in ["utility_run", "privacy_run"]:
                st.session_state.pop(key, None)
            st.session_state.update({"synthetic_data": synthetic, "synthetic_source": "Uploaded Synthetic Dataset",
                                     "mia_split_type": "reference_proxy", "_synthetic_upload_signature": signature})
            save_synthetic_dataset(synthetic)
            save_synthetic_meta({"source": "Uploaded Synthetic Dataset", "mia_split_type": "reference_proxy", "rows": len(synthetic)})
            st.success("Synthetic dataset uploaded and schema-validated.")

            cats = st.session_state.get("categorical_columns", [])
            unseen = {c: int(len(set(canonical_str(synthetic[c])) - set(canonical_str(original[c]))))
                      for c in cats if c in synthetic.columns}
            unseen = {c: n for c, n in unseen.items() if n}
            if unseen:
                st.warning(f"Categories that exist in the synthetic data but not in the original (column: number of new categories): {unseen}")
            st.info("An external generator does not reveal which records it trained on. The privacy evaluation will therefore use a "
                    "clearly labelled reference split of the original data. Treat its result as comparative, not as a true membership test.")

if "synthetic_data" in st.session_state:
    synthetic = st.session_state["synthetic_data"]
    st.divider()
    st.header("Synthetic Dataset")
    st.caption(f"Source: {st.session_state.get('synthetic_source', 'Unknown')}")
    st.dataframe(synthetic.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Original Rows", f"{len(original):,}")
    c2.metric("Synthetic Rows", f"{len(synthetic):,}")
    c3.metric("Columns", synthetic.shape[1])

    schema = pd.DataFrame({
        "Column": original.columns,
        "Original Type": original.dtypes.astype(str).values,
        "Synthetic Type": synthetic.dtypes.astype(str).values,
        "Original Missing": original.isna().sum().values,
        "Synthetic Missing": synthetic.isna().sum().values,
    })
    st.subheader("Schema Comparison")
    st.dataframe(schema, use_container_width=True, hide_index=True)

    st.download_button("⬇ Download Synthetic Dataset", synthetic.to_csv(index=False), "synthetic_dataset.csv", "text/csv")

    if st.button("🗑 Delete Saved Synthetic Dataset"):
        clear_synthetic_artifacts()
        for key in ["synthetic_data", "synthetic_source", "mia_split_type", "utility_run", "privacy_run", "_synthetic_upload_signature"]:
            st.session_state.pop(key, None)
        st.success("Saved synthetic dataset and the results computed from it were deleted.")
        st.rerun()

page_navigation(previous_page="pages/4_Train_CTGAN.py", home_page="app.py", next_page="pages/6_Utility_Evaluation.py")
