import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import config
from utils.navigation import page_navigation
from utils.state import restore_session
from utils.storage import load_privacy_results, load_utility_results, save_dashboard_results

st.set_page_config(page_title="Executive Dashboard", page_icon="📈", layout="wide")
st.title("📈 Executive Dashboard")
st.markdown("Consolidated view of statistical similarity, predictive utility, data quality and privacy risk. "
            "Only results that were actually computed are shown. A missing result is never replaced by zero.")

restore_session()
original = st.session_state.get("dataset")
synthetic = st.session_state.get("synthetic_data")
utility = load_utility_results()
privacy = load_privacy_results()

if original is None or synthetic is None:
    st.warning("Complete dataset preparation and synthetic data generation first.")
    st.stop()
missing = [name for name, res in [("Utility Evaluation", utility), ("Privacy Evaluation", privacy)] if not res]
if missing:
    st.warning("Run these pages before viewing the dashboard: " + ", ".join(missing) + ".")
    st.stop()
if utility.get("synthetic_source") != privacy.get("synthetic_source") or utility.get("synthetic_rows") != privacy.get("synthetic_rows"):
    st.error("The utility and privacy results were computed on different synthetic datasets. Re-run both evaluations on the current synthetic dataset.")
    st.stop()


def pct(v):
    return "not evaluated" if v is None else f"{v * 100:.2f}%"


composite = utility.get("composite_utility")
privacy_score = privacy["privacy_score"]
level = privacy["privacy_level"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Data Quality", pct(utility.get("quality_score")))
c2.metric("Predictive Utility", pct(utility.get("predictive_utility")))
c3.metric("Statistical Fidelity", pct(utility.get("statistical_fidelity")))
c4.metric("Privacy Preservation", pct(privacy_score))

# ------------------------------------------------------------------ framework score
st.header("Overall Framework Score")
if composite is None:
    st.warning("No utility component could be evaluated, so no framework score is available.")
    framework_score = None
else:
    utility_weight = st.slider("Weight on utility (privacy gets the rest)", 0.0, 1.0, config.DEFAULT_UTILITY_WEIGHT, 0.01)
    framework_score = utility_weight * composite + (1 - utility_weight) * privacy_score
    st.caption(f"Framework score = {utility_weight:.2f} x composite utility + {1 - utility_weight:.2f} x privacy score. "
               "The weights are a judgement, not a measurement. The release decision below does not depend on them.")
    st.metric("Framework Score", pct(framework_score))
    fig = go.Figure(go.Indicator(mode="gauge+number", value=framework_score * 100, title={"text": "Framework Score"},
                                 gauge={"axis": {"range": [0, 100]}}))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ release decision
st.header("Release Decision")
reasons = []
if composite is None:
    reasons.append("utility could not be evaluated")
elif composite < config.RELEASE_MIN_UTILITY:
    reasons.append(f"composite utility {composite:.1%} is below the {config.RELEASE_MIN_UTILITY:.0%} requirement")
if privacy_score < config.RELEASE_MIN_PRIVACY:
    reasons.append(f"privacy score {privacy_score:.1%} is below the {config.RELEASE_MIN_PRIVACY:.0%} requirement")
if level == "HIGH":
    reasons.append("the privacy risk level is HIGH")
if reasons:
    verdict = "Review before release: " + "; ".join(reasons) + "."
    st.error(verdict)
else:
    verdict = "Meets the release criteria: utility and privacy requirements are both satisfied."
    st.success(verdict)
st.caption(f"Rule: utility at least {config.RELEASE_MIN_UTILITY:.0%} AND privacy score at least {config.RELEASE_MIN_PRIVACY:.0%} AND risk level not HIGH. "
           "A strong utility score can never offset a failing privacy result.")

# ------------------------------------------------------------------ master table
st.header("Master Results Table")
rows = [
    ("Privacy", "Attack advantage (TPR minus FPR)", privacy.get("attack_advantage")),
    ("Privacy", "ROC-AUC", privacy.get("roc_auc")),
    ("Privacy", "Median DCR (members)", privacy.get("median_dcr")),
    ("Privacy", "Median DCR (non-members)", privacy.get("median_dcr_non_members")),
    ("Privacy", "Mean NNDR (members)", privacy.get("mean_nndr")),
    ("Privacy", "Exact match rate (members)", privacy.get("exact_match_rate_members")),
    ("Privacy", "Exact match rate (non-members)", privacy.get("exact_match_rate_non_members")),
    ("Utility", "Composite Utility", composite),
    ("Utility", "Predictive Utility", utility.get("predictive_utility")),
    ("Similarity", "Average KS statistic (lower is better)", utility.get("mean_ks")),
    ("Similarity", "Average normalised Wasserstein (lower is better)", utility.get("average_normalised_wasserstein")),
    ("Similarity", "Average total variation distance (lower is better)", utility.get("average_total_variation_distance")),
    ("Data quality", "Column Shapes", utility.get("column_shapes_score")),
    ("Data quality", "Column Pair Trends", utility.get("column_pair_trends_score")),
    ("Data quality", "Overall Quality", utility.get("quality_score")),
    ("Data quality", "Validity Score", utility.get("diagnostic_score")),
]
master = pd.DataFrame(rows, columns=["Category", "Metric", "Result"])
master["Result"] = master["Result"].map(lambda v: "not evaluated" if v is None else f"{v:.4f}")
st.dataframe(master, use_container_width=True, hide_index=True)

st.header("Dataset Summary")
c1, c2, c3 = st.columns(3)
c1.metric("Original Records", f"{len(original):,}")
c2.metric("Synthetic Records", f"{len(synthetic):,}")
c3.metric("Features", original.shape[1])
st.info(f"Predictive target: {utility.get('target_column') or 'not used'} | Task: {utility.get('task_type') or 'not used'} | "
        f"Synthetic source: {utility.get('synthetic_source')}")

save_dashboard_results({"framework_score": framework_score, "composite_utility": composite, "privacy_score": privacy_score,
                        "privacy_level": level, "release_verdict": verdict, "release_reasons": reasons,
                        "master_results": master.to_dict(orient="records")})
page_navigation(previous_page="pages/7_Privacy_Evaluation.py", home_page="app.py", next_page="pages/9_Download_Report.py")
