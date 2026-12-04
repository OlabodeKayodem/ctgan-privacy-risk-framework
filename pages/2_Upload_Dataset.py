import pandas as pd
import streamlit as st

from utils.navigation import page_navigation
from utils.storage import save_uploaded_dataset, clear_project_artifacts

st.set_page_config(page_title="Upload Dataset", page_icon="📂", layout="wide")
st.title("📂 Upload Dataset")
st.markdown("""
Upload a CSV tabular dataset. The framework is dataset-independent: column names,
target variables and categorical fields are configured from the uploaded data rather
than being hard-coded to a particular dataset.
""")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

# Streamlit re-runs this script on every interaction. The reset below must therefore run
# only when a DIFFERENT file arrives, otherwise any click on this page would erase all work.
if uploaded_file is not None:
    signature = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("_upload_signature") != signature:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Unable to read the CSV file: {exc}")
            st.stop()
        if df.empty:
            st.error("The uploaded CSV contains no records.")
            st.stop()
        if df.columns.duplicated().any():
            st.error("The dataset contains duplicate column names. Rename them before continuing.")
            st.stop()
        if df.shape[1] < 2:
            st.error("The framework requires at least two columns.")
            st.stop()

        clear_project_artifacts()
        st.session_state.clear()
        st.session_state["dataset"] = df
        st.session_state["dataset_name"] = uploaded_file.name
        st.session_state["_upload_signature"] = signature
        save_uploaded_dataset(df)
        st.success(f"{uploaded_file.name} loaded successfully. Previous results from any earlier dataset were cleared.")

if "dataset" not in st.session_state:
    st.info("Upload a CSV dataset to begin.")
    page_navigation(previous_page="pages/1_Home.py", home_page="app.py")
    st.stop()

df = st.session_state["dataset"]

st.header("Dataset Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", df.shape[1])
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Duplicate Rows", int(df.duplicated().sum()))

# Practical guidance thresholds, not theoretical CTGAN limits.
row_count = len(df)
if row_count <= 10_000:
    st.success("🟢 Dataset size: suitable for development, debugging and quick CTGAN tests.")
elif row_count <= 100_000:
    st.info("🟡 Dataset size: suitable for substantive experiments, but CTGAN training and evaluation may take longer as the dataset grows.")
elif row_count <= 250_000:
    st.warning("🟠 Large dataset detected. CTGAN training, quality metrics and privacy evaluation may require substantial memory and processing time. Consider a representative sample if runtime becomes excessive.")
else:
    st.warning("🔴 Very large dataset detected. The framework imposes no hard row limit because practical capacity depends on your computer and dataset complexity. Consider a representative sample before CTGAN training.")

st.caption("Guidance only: up to 10,000 rows is convenient for testing; 10,001 to 100,000 rows is a practical experimental range; above 100,000 rows is increasingly resource-intensive.")

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

info = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isna().sum().values,
    "Unique Values": df.nunique(dropna=True).values,
})
st.subheader("Column Information")
st.dataframe(info, use_container_width=True, hide_index=True)

st.caption("Next: configure categorical columns and preprocessing on the Preprocessing page.")
page_navigation(previous_page="pages/1_Home.py", home_page="app.py", next_page="pages/3_Preprocessing.py")
