import streamlit as st

st.set_page_config(
    page_title="CTGAN Privacy Risk Framework",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🔒 CTGAN Synthetic Data Utility & Privacy Evaluation")
st.caption("Research & Synthetic Data Framework • Master of Information Technology (MIT) Dissertation")

st.write(
    """
    An integrated environment for generating synthetic tabular data with CTGAN (or importing data from
    another generator) and evaluating it on four dimensions: statistical fidelity, machine-learning
    utility, data quality and privacy risk. It produces consolidated results and a downloadable report.
    """
)

with st.container(border=True):
    st.subheader("Why this framework?")
    st.write(
        """
        Synthetic data should look realistic, stay useful for analysis and limit what it reveals about the
        real individuals behind it. No single score captures all three, so each dimension below is measured
        separately and every formula is shown next to its result.
        """
    )

# ==========================================================
# THE FOUR DIMENSIONS (the only place they are explained)
# ==========================================================
st.header("📊 What is measured")

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("📈 Statistical Fidelity")
        st.write("**Question:** does each column of the synthetic data look like the original?")
        st.write("Kolmogorov-Smirnov statistic, Wasserstein distance (scaled by the real column range) and total variation distance for categorical columns. Chi-square is reported for information only.")
    with st.container(border=True):
        st.subheader("🧪 Data Quality")
        st.write("**Question:** are column shapes and relationships between columns preserved?")
        st.write("Column Shapes and Column Pair Trends (defined as in the SDMetrics documentation but calculated by this framework's own code, with every column and pair visible), plus a validity score. The SDMetrics library is used only as an optional cross-check.")
with col2:
    with st.container(border=True):
        st.subheader("🤖 Predictive Utility")
        st.write("**Question:** can models trained on synthetic data do the same job as models trained on real data?")
        st.write("Train on real versus train on synthetic, tested on the same real rows, with Logistic or Linear Regression, Random Forest and XGBoost over repeated splits.")
    with st.container(border=True):
        st.subheader("🔐 Privacy Risk")
        st.write("**Question:** can an attacker tell whether a real record was used to train the generator?")
        st.write("Distance to Closest Record (DCR) and Nearest Neighbour Distance Ratio (NNDR) for training and held-out records, and a distance-threshold Membership Inference Attack reported with confidence intervals.")

# ==========================================================
# TRADE-OFF AND LIMITS
# ==========================================================
st.divider()
st.header("⚖️ Utility and privacy trade-off")
st.write(
    """
    Making synthetic data more faithful can also make it closer to individual training records. The framework
    therefore applies a release rule with separate utility and privacy requirements, so a high utility score can
    never hide a failing privacy result.
    """
)

st.header("📋 Scope and limits")
st.write(
    """
    - Intended for structured tabular datasets. No column name or target variable is hard-coded.
    - The privacy evaluation covers one attack family (distance-based membership inference). A low result is
      not a proof of privacy.
    - Risk thresholds, score weights and release requirements are conventions chosen for this study. They are
      defined in one configuration file and printed in the app and the report.
    - For a dataset produced by an external generator, the generator's real training set is unknown, so the
      privacy result uses a labelled reference split and is comparative only.
    """
)

st.divider()
st.header("🚀 Ready to begin?")
st.write("The Home Dashboard tracks your progress through the workflow and always shows the next step.")
st.page_link("pages/1_Home.py", label="Open the Home Dashboard", icon="🏠")
