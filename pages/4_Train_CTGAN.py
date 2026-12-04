import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import config
from utils.ctgan_info import CTGAN_EXPLAINER_MD, ctgan_loss_table, ctgan_parameters
from utils.dataset_utils import make_mia_split, set_global_seed
from utils.navigation import page_navigation
from utils.provenance import library_versions
from utils.state import restore_session
from utils.storage import (clear_model_artifacts, load_ctgan_model, load_metadata, load_processed_dataset,
                           save_ctgan_loss, save_ctgan_model, save_mia_split, save_training_config)
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer

PAC = 10  # CTGAN's default "pac" setting: the batch size must be a multiple of it.

st.set_page_config(page_title="Train CTGAN", page_icon="🤖", layout="wide")
st.title("🤖 Train CTGAN Model")
st.markdown("Train CTGAN using the configured metadata. Nothing here assumes a specific column or target variable.")

restore_session()
df = st.session_state.get("dataset")
if df is None:
    df = load_processed_dataset()
if df is None:
    st.warning("Please upload and preprocess a dataset first.")
    st.stop()
st.session_state["dataset"] = df

metadata_dict = st.session_state.get("metadata_dict") or load_metadata()
if metadata_dict is None:
    st.warning("Metadata not found. Return to Preprocessing and apply the schema configuration.")
    st.stop()
metadata = st.session_state.get("metadata")
if metadata is None:
    metadata = SingleTableMetadata()
    metadata.load_from_dict(metadata_dict)
    st.session_state["metadata"] = metadata

categorical_columns = st.session_state.get("categorical_columns", [])

st.header("Dataset Information")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Categorical Columns", len(categorical_columns))
st.dataframe(df.head(10), use_container_width=True)

# ------------------------------------------------------------------ split
st.header("Privacy Evaluation Training Split")
st.caption(
    "Real records are split into **members** (used to train CTGAN) and **non-members** (held out and never shown to "
    "CTGAN). The privacy evaluation tests whether an attacker can tell the two groups apart using only the synthetic "
    "data. Identical rows are always kept on the same side of the split."
)
use_holdout = st.checkbox("Reserve a holdout set for the Membership Inference Attack (recommended)", value=True)
holdout_fraction = st.slider("Non-member holdout fraction", 0.10, 0.40, 0.20, 0.05) if use_holdout else 0.0
seed = int(st.number_input("Random seed (split, CTGAN training)", value=config.RANDOM_SEED, step=1))
if use_holdout:
    st.caption(f"About {holdout_fraction:.0%} of the distinct records become non-members and about {1 - holdout_fraction:.0%} "
               "become members. The holdout fraction is a design choice, not a privacy score.")
else:
    st.warning("Without a holdout set the Membership Inference Attack and the DCR/NNDR comparison cannot be run.")

# ------------------------------------------------------------------ parameters
st.markdown("---")
st.header("CTGAN Parameters")
st.markdown("""
**Training Epochs:** complete passes through the training data. More epochs learn more, take longer and can memorise more.

**Batch Size:** records processed per update. It must be a multiple of 10 (CTGAN's `pac` setting). If your training set is smaller than the batch size, the batch is reduced to the largest valid size and this page tells you the value that was really used.

**Embedding Dimension:** the size of CTGAN's internal representation. It is not the number of columns.
""")
st.info("Training time grows with rows, columns, distinct categories, batch size and epochs. Test the pipeline with 50 to 100 epochs first.")
epochs = st.slider("Training Epochs", 50, 1000, 100, 10,
                   help="The 1,000 limit is an application safeguard, not a CTGAN limit.")
batch_size = st.selectbox("Batch Size", [50, 100, 200, 500], index=1)
embedding_dim = st.selectbox("Embedding Dimension", [64, 128, 256], index=1)
verbose = st.checkbox("Verbose Training", value=True)

training_rows_preview = int(len(df) * (1 - holdout_fraction)) if use_holdout else len(df)
if len(df) > 250_000:
    st.warning(f"🔴 About {training_rows_preview:,} training records. Consider a representative sample.")
elif len(df) > 100_000:
    st.warning(f"🟠 Large training set (about {training_rows_preview:,} records). Training and evaluation may take much longer.")
elif len(df) > 10_000:
    st.info(f"🟡 About {training_rows_preview:,} training records.")

# ------------------------------------------------------------------ train
if st.button("🚀 Train CTGAN", type="primary"):
    if len(df) < 20:
        st.warning("The dataset is very small. CTGAN and MIA results will be unstable.")

    # A new model makes every old synthetic file and result invalid.
    clear_model_artifacts()
    for key in ["synthetic_data", "synthetic_source", "mia_split_type", "utility_run", "privacy_run"]:
        st.session_state.pop(key, None)

    split_info = None
    if use_holdout:
        members, non_members, split_info = make_mia_split(df, holdout_fraction, seed)
        save_mia_split(members, non_members)
        st.session_state["members"], st.session_state["non_members"] = members, non_members
        training_df = members
        if split_info["duplicate_rows"]:
            st.info(f"{split_info['duplicate_rows']:,} duplicate rows exist in the data. Identical rows were kept together on one side of the split.")
    else:
        training_df = df.reset_index(drop=True)
        st.session_state["members"] = training_df
        st.session_state["non_members"] = pd.DataFrame(columns=df.columns)

    if len(training_df) < PAC:
        st.error(f"At least {PAC} training records are required.")
        st.stop()
    effective_batch = max(PAC, (min(batch_size, len(training_df)) // PAC) * PAC)
    if effective_batch != batch_size:
        st.info(f"Batch size reduced from {batch_size} to {effective_batch} to fit the training set and the multiple-of-{PAC} rule.")

    set_global_seed(seed)
    with st.spinner("Training CTGAN... this may take some time."):
        synthesizer = CTGANSynthesizer(metadata=metadata, epochs=epochs, batch_size=effective_batch,
                                       embedding_dim=embedding_dim, pac=PAC, verbose=verbose)
        synthesizer.fit(training_df)
        save_ctgan_model(synthesizer)
    all_parameters = ctgan_parameters(synthesizer)
    loss_table = ctgan_loss_table(synthesizer)
    if loss_table is not None:
        save_ctgan_loss(loss_table.to_dict("records"))
    st.session_state.update({"ctgan_model": synthesizer, "ctgan_training_rows": len(training_df),
                             "ctgan_training_mode": "member_holdout" if use_holdout else "full_dataset"})
    save_training_config({
        "trained_at": datetime.now().isoformat(timespec="seconds"), "epochs": epochs,
        "batch_size_requested": batch_size, "batch_size_effective": effective_batch, "pac": PAC,
        "embedding_dim": embedding_dim, "seed": seed, "holdout_enabled": use_holdout,
        "training_rows": len(training_df), "dataset_rows": len(df),
        "split": split_info, "ctgan_parameters": all_parameters, "library_versions": library_versions(),
    })
    st.success(f"CTGAN trained on {len(training_df):,} records.")
    st.balloons()
    if use_holdout:
        st.info(f"MIA setup: {len(training_df):,} member records and {len(non_members):,} non-member records.")

existing_model = load_ctgan_model()
if existing_model and "ctgan_model" not in st.session_state:
    try:
        st.session_state["ctgan_model"] = CTGANSynthesizer.load(existing_model)
        st.info("Previously trained CTGAN model restored.")
    except Exception as exc:
        st.warning(f"A saved model could not be restored: {exc}")

st.divider()
st.header("Training Configuration")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Epochs", epochs)
c2.metric("Batch Size (requested)", batch_size)
c3.metric("Embedding Dimension", embedding_dim)
c4.metric("Training Rows", st.session_state.get("ctgan_training_rows", "Not trained"))

if existing_model and st.button("🗑 Delete Saved CTGAN Model"):
    if os.path.exists(existing_model):
        os.remove(existing_model)
    st.session_state.pop("ctgan_model", None)
    st.success("Saved CTGAN model deleted.")
    st.rerun()

# ------------------------------------------------------------------ transparency
st.divider()
st.header("CTGAN Transparency")
with st.expander("What CTGAN does, and what cannot be read from it"):
    st.markdown(CTGAN_EXPLAINER_MD)
model = st.session_state.get("ctgan_model")
if model is None:
    st.caption("Train or restore a model to see every setting it holds and its training curves.")
else:
    parameters = ctgan_parameters(model)
    if parameters:
        st.subheader("Every setting the model holds, including defaults you did not choose")
        st.dataframe(pd.DataFrame({"Setting": list(parameters.keys()), "Value": [str(v) for v in parameters.values()]}),
                     use_container_width=True, hide_index=True)
    loss = ctgan_loss_table(model)
    if loss is not None and {"Epoch", "Generator Loss", "Discriminator Loss"} <= set(loss.columns):
        st.subheader("Training loss per epoch")
        st.plotly_chart(px.line(loss, x="Epoch", y=["Generator Loss", "Discriminator Loss"], title="CTGAN training loss"),
                        use_container_width=True)
        first, last = loss.iloc[0], loss.iloc[-1]
        st.caption(f"First epoch: generator {first['Generator Loss']:.3f}, discriminator {first['Discriminator Loss']:.3f}. "
                   f"Last epoch: generator {last['Generator Loss']:.3f}, discriminator {last['Discriminator Loss']:.3f}. "
                   "Adversarial losses do not fall steadily like ordinary model errors, and they say nothing about data quality or privacy. "
                   "Use them only to spot wild instability. Quality and privacy are judged on the Utility and Privacy pages.")

page_navigation(previous_page="pages/3_Preprocessing.py", home_page="app.py", next_page="pages/5_Generate_Synthetic_Data.py")
