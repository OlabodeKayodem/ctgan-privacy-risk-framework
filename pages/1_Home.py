import os

import streamlit as st

from utils.navigation import page_navigation
from utils.state import restore_session
from utils.storage import (CTGAN_MODEL_FILE, DASHBOARD_RESULTS_FILE, DATASET_CONFIG_FILE, PRIVACY_RESULTS_FILE,
                           PROCESSED_DATA_FILE, SYNTHETIC_DATA_FILE, UPLOADED_DATA_FILE, UTILITY_RESULTS_FILE)

st.set_page_config(
    page_title="CTGAN Framework | Home",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🏠 Home Dashboard")
st.caption("Your progress through the workflow. Status is read from the files saved on disk, so it stays correct after a browser refresh.")

restore_session()


def exists(*paths):
    return all(os.path.exists(p) for p in paths)


has_synthetic = exists(SYNTHETIC_DATA_FILE)
utility_done, privacy_done = exists(UTILITY_RESULTS_FILE), exists(PRIVACY_RESULTS_FILE)

# (title, description, page, done, required)
stages = [
    ("1. Upload Dataset", "Upload and inspect the original CSV.", "pages/2_Upload_Dataset.py", exists(UPLOADED_DATA_FILE), True),
    ("2. Preprocessing", "Clean the data and configure categorical and numerical columns.", "pages/3_Preprocessing.py",
     exists(PROCESSED_DATA_FILE, DATASET_CONFIG_FILE), True),
    ("3. Train CTGAN", "Train the generator. Skip this if you will upload synthetic data from another generator.",
     "pages/4_Train_CTGAN.py", exists(CTGAN_MODEL_FILE), not has_synthetic),
    ("4. Generate Synthetic Data", "Generate records with CTGAN or upload an external synthetic dataset.",
     "pages/5_Generate_Synthetic_Data.py", has_synthetic, True),
    ("5. Utility & Quality Evaluation", "Statistical fidelity, predictive utility and data quality.",
     "pages/6_Utility_Evaluation.py", utility_done, True),
    ("6. Privacy Evaluation", "Membership inference attack, DCR and NNDR, with reference generators.", "pages/7_Privacy_Evaluation.py", privacy_done, True),
    ("7. Executive Dashboard", "Consolidated results and the release decision.", "pages/8_Dashboard.py",
     exists(DASHBOARD_RESULTS_FILE), True),
    ("8. Download Report", "Export datasets, metadata, results and the full report.", "pages/9_Download_Report.py",
     False, utility_done and privacy_done),
]

tracked = stages[:7]
required_open = [s for s in tracked if s[4] and not s[3]]
next_stage = required_open[0] if required_open else stages[7]
completed = sum(1 for s in tracked if s[3])

st.progress(completed / len(tracked), text=f"{completed} of {len(tracked)} stages completed")

with st.container(border=True):
    if required_open:
        st.subheader(f"Next step: {next_stage[0][3:]}")
    else:
        st.subheader("All stages complete")
    st.write(next_stage[1] if required_open else "Open the report to export your results.")
    st.page_link(next_stage[2], label="Continue", icon="👉")

st.header("Workflow")
for title, description, page, done, required in stages:
    with st.container(border=True):
        left, right = st.columns([4, 1])
        with left:
            if title.startswith("8."):
                state = "Ready" if required else "Available after the utility and privacy evaluations"
            elif done:
                state = "✅ Done"
            elif not required:
                state = "Not needed (synthetic data already available)"
            elif title == next_stage[0]:
                state = "👉 Next"
            else:
                state = "⬜ Pending"
            st.markdown(f"**{title}**  \n{description}  \n*{state}*")
        with right:
            st.page_link(page, label="Open", icon="➡️")

dataset = st.session_state.get("dataset")
synthetic = st.session_state.get("synthetic_data")
if dataset is not None or synthetic is not None:
    st.header("Data in use")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original rows", f"{len(dataset):,}" if dataset is not None else "none")
    c2.metric("Columns", dataset.shape[1] if dataset is not None else "none")
    c3.metric("Synthetic rows", f"{len(synthetic):,}" if synthetic is not None else "none")
    c4.metric("Synthetic source", st.session_state.get("synthetic_source", "none") if synthetic is not None else "none")

page_navigation(previous_page="app.py", home_page="app.py", next_page=next_stage[2])
