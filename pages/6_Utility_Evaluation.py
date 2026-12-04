import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import config
from utils.baselines import DESCRIPTIONS, build_references
from utils.dataset_utils import candidate_classification_targets
from utils.models import classification_models, regression_models
from utils.navigation import page_navigation
from utils.state import resolve_mia_split, restore_session
from utils.storage import load_metadata, save_utility_results
from utils.utility_engine import evaluate_utility

st.set_page_config(page_title="Utility Evaluation", page_icon="📊", layout="wide")
st.title("📊 Utility, Statistical Similarity & Data Quality Evaluation")
st.markdown("""
Three views of usefulness: data quality, predictive utility (train on synthetic, test on real) and statistical fidelity.
All quality and similarity metrics are calculated by this framework's own code, with every column and pair visible.
Nothing is calculated until you press **Run**.
""")

restore_session()
original = st.session_state.get("dataset")
synthetic = st.session_state.get("synthetic_data")
metadata = st.session_state.get("metadata_dict") or load_metadata()
categorical_columns = st.session_state.get("categorical_columns", [])
source = st.session_state.get("synthetic_source", "Unknown")

if original is None or synthetic is None:
    st.warning("Please complete preprocessing and synthetic data generation first.")
    st.stop()
if set(original.columns) != set(synthetic.columns):
    st.error("Original and synthetic datasets must contain the same columns.")
    st.stop()
synthetic = synthetic[original.columns]
st.info(f"Synthetic Dataset Source: {source} | Original rows: {len(original):,} | Synthetic rows: {len(synthetic):,}")

# ------------------------------------------------------------------ configuration
st.header("Configuration")
classification_targets = candidate_classification_targets(original)
numeric_targets = [c for c in original.select_dtypes(include=np.number).columns if original[c].nunique(dropna=True) > 10]
task_options = [t for t, available in [("Classification", classification_targets), ("Regression", numeric_targets)] if available]
task_options.append("Skip predictive utility")
task_type = st.radio("Task Type", task_options, horizontal=True)
target_column = None
if task_type != "Skip predictive utility":
    targets = classification_targets if task_type == "Classification" else numeric_targets
    previous = st.session_state.get("utility_target_column")
    target_column = st.selectbox("Target Variable", targets, index=targets.index(previous) if previous in targets else 0)
repeats = int(st.number_input("Evaluation repeats to average", min_value=1, max_value=10, value=config.PREDICTIVE_REPEATS,
                              help="Random splits, or with the holdout protocol: repeat 1 uses the whole held-out set and later repeats are bootstrap resamples of it."))
use_references = st.checkbox("Also score the two reference generators (recommended)", value=True,
                             help="Independent marginals and member copies are scored with the same code, so your result has a floor and a ceiling to be read against.")
use_crosscheck = st.checkbox("Cross-check data quality against the SDMetrics library if it is installed", value=True)
st.caption(f"Composite weights (from config): data quality {config.WEIGHT_QUALITY:.0%}, predictive {config.WEIGHT_PREDICTIVE:.0%}, "
           f"statistical fidelity {config.WEIGHT_STATISTICAL:.0%}. A skipped component is dropped and the others are rescaled.")

classifier_factories, classifier_notes = classification_models()
regressor_factories, regressor_notes = regression_models()
with st.expander("Exact model settings (all fixed, nothing tuned)"):
    notes = classifier_notes if task_type == "Classification" else regressor_notes
    for model_name, text in notes.items():
        st.markdown(f"- **{model_name}:** {text}")
    st.markdown("- The same settings are used for the model trained on real data and the model trained on synthetic data, so a gap can only come from the data. "
                "Settings not listed are the library defaults of the installed version, which the report records.")

# the member / non-member split decides which test protocol is valid
members, non_members, split_type, split_error = resolve_mia_split(original)
holdout = (members, non_members) if (not split_error and split_type != "reference_proxy") else None
if holdout is not None:
    st.success("Test protocol: models are tested on the held-out non-member records, which the generator never saw (the stricter, valid protocol).")
else:
    st.warning("Test protocol: random splits of the real data. The generator may have trained on some test rows, so a generator that memorises "
               "can look better than it is. Train CTGAN with the holdout enabled for the stricter protocol.")

# ------------------------------------------------------------------ run
if st.button("▶ Run utility evaluation", type="primary"):
    with st.spinner("Evaluating..."):
        run = evaluate_utility(original, synthetic, categorical_columns, task_type, target_column, repeats,
                               classifier_factories, regressor_factories, metadata=metadata, crosscheck=use_crosscheck, holdout=holdout)
        run["source"] = source
        run["references"] = []
        if use_references:
            if split_error:
                run["notes"].append(f"Reference generators were skipped: {split_error}")
            else:
                for name, ref in build_references(members, len(synthetic), config.RANDOM_SEED).items():
                    r = evaluate_utility(original, ref, categorical_columns, task_type, target_column, repeats,
                                         classifier_factories, regressor_factories, holdout=holdout)
                    run["references"].append({"Generator": name, "Statistical fidelity": r["statistical"], "Data quality": r["quality"],
                                              "Column shapes": r["shapes_score"], "Column pair trends": r["pairs_score"],
                                              "Predictive utility": r["predictive"], "Composite utility": r["composite"]})
        st.session_state["utility_run"] = run
        st.session_state["utility_target_column"] = target_column
        agree = run["model_agreement"]
        save_utility_results({
            "quality_score": run["quality"], "column_shapes_score": run["shapes_score"], "column_pair_trends_score": run["pairs_score"],
            "diagnostic_score": run["diagnostic"], "identical_row_share": run["identical_row_share"],
            "library_crosscheck": run["crosscheck"],
            "predictive_utility": run["predictive"], "statistical_fidelity": run["statistical"],
            "composite_utility": run["composite"], "effective_weights": run["weights"],
            "statistical_components": run["stat_components"],
            "model_agreement": agree.to_dict("records") if len(agree) else [],
            "reference_generators": run["references"],
            "mean_ks": float(run["ks"]["KS Statistic"].mean()) if len(run["ks"]) else None,
            "average_normalised_wasserstein": float(run["wd"]["Normalised Wasserstein"].mean()) if len(run["wd"]) else None,
            "average_total_variation_distance": float(run["cat"]["Total Variation Distance"].mean()) if len(run["cat"]) else None,
            "target_column": run["target"], "task_type": run["task"], "repeats": run["repeats"], "protocol": run["protocol"],
            "synthetic_source": source, "original_rows": len(original), "synthetic_rows": len(synthetic), "notes": run["notes"],
        })

run = st.session_state.get("utility_run")
if run is None:
    st.info("Press **Run utility evaluation** to compute the scores.")
    page_navigation(previous_page="pages/5_Generate_Synthetic_Data.py", home_page="app.py", next_page="pages/7_Privacy_Evaluation.py")
    st.stop()
for note in run["notes"]:
    st.warning(note)


def pct(v):
    return "not evaluated" if v is None else f"{v * 100:.2f}%"


# ------------------------------------------------------------------ 1. data quality
st.header("1. Data Quality")
st.caption("Column Shapes = average of (1 minus KS statistic) for numerical columns and (1 minus total variation distance) for categorical columns. "
           "Column Pair Trends = average over column pairs of (1 minus |real correlation minus synthetic correlation| / 2) for two numerical columns, "
           f"or (1 minus total variation distance of the joint frequency table) for any pair with a categorical column, with numerical columns cut into {config.PAIR_TREND_BINS} bins. "
           "Quality = average of the two. Every row below is one term of those averages.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Column Shapes", pct(run["shapes_score"]))
c2.metric("Column Pair Trends", pct(run["pairs_score"]))
c3.metric("Data Quality Score", pct(run["quality"]))
c4.metric("Validity Score", pct(run["diagnostic"]), help="Average of boundary adherence and category adherence. Not part of the composite.")
st.subheader("Column Shapes (one row per column)")
st.dataframe(run["shapes"], use_container_width=True, hide_index=True)
if len(run["shapes"]):
    st.plotly_chart(px.bar(run["shapes"], x="Column", y="Score", title="Column shape similarity"), use_container_width=True)
st.subheader("Column Pair Trends (one row per pair, weakest first)")
st.dataframe(run["pairs"].sort_values("Score").reset_index(drop=True), use_container_width=True, hide_index=True)
with st.expander("Validity: are synthetic values possible?"):
    st.dataframe(run["validity_table"], use_container_width=True, hide_index=True)
    st.write(f"Synthetic rows identical to a real row: **{run['identical_row_share']:.2%}**. "
             "This is informational here. Privacy implications are judged on the Privacy page, which compares training with held-out records.")

st.subheader("Cross-check against the SDMetrics library")
cc = run["crosscheck"]
if cc is None:
    st.caption("The SDMetrics library is not installed or the cross-check was switched off, so only this framework's own numbers are shown. "
               "They are the numbers used everywhere. Install `sdmetrics` to see the two side by side.")
elif "error" in cc:
    st.warning(f"The SDMetrics library could not be run: {cc['error']}. The framework's own numbers above are unaffected.")
else:
    rows = []
    for label, own, lib in [("Column Shapes", run["shapes_score"], cc["shapes"]), ("Column Pair Trends", run["pairs_score"], cc["pairs"]),
                            ("Quality", run["quality"], cc["quality"])]:
        rows.append({"Property": label, "This framework": own, "SDMetrics library": lib, "Difference": own - lib,
                     "Within tolerance": abs(own - lib) <= config.SDMETRICS_TOLERANCE})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if any(not r["Within tolerance"] for r in rows):
        st.warning(f"At least one difference exceeds {config.SDMETRICS_TOLERANCE}. Small gaps can come from different handling of missing values or bin edges. "
                   "The framework's own numbers remain the ones used.")
    else:
        st.success(f"The framework's own numbers agree with the SDMetrics library within {config.SDMETRICS_TOLERANCE}.")

# ------------------------------------------------------------------ 2. predictive
st.divider()
st.header("2. Machine Learning Predictive Utility")
if run["predictive"] is None:
    st.write("Predictive utility was skipped. It is excluded from the composite.")
else:
    if run["task"] == "Classification":
        st.caption("Formula: score = 1 minus the average over models of (|TRTR accuracy minus TSTR accuracy| + |TRTR F1 minus TSTR F1|) / 2. "
                   "TRTR = trained on real, TSTR = trained on synthetic, both tested on the same real rows. "
                   "If TRTR accuracy is barely above the majority baseline, the score says little: both models are guessing.")
    else:
        st.caption("Formula: score = 1 minus the average over models of (min(1, |MAE gap| / target std) + min(1, |R2 gap|)) / 2.")
    st.subheader(f"Target: {run['target']} ({run['task']}, mean of {run['repeats']} repeats)")
    st.caption("Protocol: " + ("tested on held-out non-member records the generator never saw." if run.get("protocol") == "holdout"
                               else "random splits of the real data (test rows may include records the generator trained on)."))
    st.dataframe(run["predictive_table"], use_container_width=True, hide_index=True)
    with st.expander("Every individual repeat"):
        st.dataframe(run["predictive_detail"], use_container_width=True, hide_index=True)
    st.metric("Predictive Utility Score", pct(run["predictive"]))

    st.subheader("What did the models learn? (model agreement)")
    st.caption("Each model is opened up: the importance of every feature in the model trained on real data is compared with the model trained on synthetic data "
               "(Spearman rank correlation: 1 = same ranking, 0 = unrelated, negative = opposite; plus the overlap of the top features). Importance is the coefficient size for linear models "
               "(features are standardised) and the built-in importance for Random Forest and XGBoost. Rankings among near-zero features are noisy, "
               "so read the agreement number together with the top-feature tables. Importance built into tree models can favour features with many distinct values. "
               "Prediction agreement (in the table above) is the share of test rows on which the real-trained and synthetic-trained models give the same answer. "
               "Even a perfect generator does not reach 100%, because two models trained on different samples of the same data also disagree on some rows. "
               "Informational only, never part of a score.")
    st.dataframe(run["model_agreement"], use_container_width=True, hide_index=True)
    for model_name, table in run["importance_tables"].items():
        with st.expander(f"Top features: {model_name}"):
            st.dataframe(table, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 3. statistical
st.divider()
st.header("3. Statistical Similarity")
st.caption("Each component is a unit-free distance between 0 and 1, so columns on different scales can be averaged. "
           "P-values are shown for information only and never enter a score: with large samples tiny differences give tiny p-values, "
           "and for identical distributions p-values are random.")
st.subheader("Kolmogorov-Smirnov (numerical columns)")
st.dataframe(run["ks"], use_container_width=True, hide_index=True)
st.subheader("Wasserstein distance (normalised by the real column range)")
st.dataframe(run["wd"], use_container_width=True, hide_index=True)
st.subheader("Categorical columns: total variation distance (score) and chi-square (information)")
st.dataframe(run["cat"], use_container_width=True, hide_index=True)
if len(run["cat"]) and (run["cat"]["Share of cells with expected count < 5"] > 0.2).any():
    st.warning("Some chi-square tests have many sparse cells (expected count below 5), so their p-values are unreliable. The total variation distance is unaffected.")
st.dataframe(pd.DataFrame({"Component": list(run["stat_components"].keys()), "Score": list(run["stat_components"].values())}),
             use_container_width=True, hide_index=True)
st.metric("Statistical Fidelity Score (equal-weight average of the components above)", pct(run["statistical"]))

# ------------------------------------------------------------------ composite
st.divider()
st.header("🏆 Composite Utility Score")
st.dataframe(pd.DataFrame({"Component": list(run["weights"].keys()), "Effective weight": [f"{w:.1%}" for w in run["weights"].values()]}),
             use_container_width=True, hide_index=True)
st.metric("Composite Utility Score", pct(run["composite"]))
st.caption("Data quality (column shapes) and statistical fidelity partly measure the same properties, so the composite is a convenient summary and not three independent pieces of evidence.")
comp = run["composite"]
if comp is None:
    interpretation = "No component could be evaluated."
elif comp >= 0.90:
    interpretation = "Excellent utility preservation."
elif comp >= 0.80:
    interpretation = "Good utility preservation."
elif comp >= 0.70:
    interpretation = "Moderate utility preservation."
else:
    interpretation = "Poor utility preservation. Review preprocessing and the CTGAN configuration."
st.write(f"{interpretation} (Bands: 90%, 80% and 70% cut-offs.)")

# ------------------------------------------------------------------ references
if run["references"]:
    st.divider()
    st.header("4. Reference Generators: a floor and a ceiling")
    for name, text in DESCRIPTIONS.items():
        st.markdown(f"- **{name}:** {text}")
    own = {"Generator": f"Your synthetic data ({run['source']})", "Statistical fidelity": run["statistical"], "Data quality": run["quality"],
           "Column shapes": run["shapes_score"], "Column pair trends": run["pairs_score"],
           "Predictive utility": run["predictive"], "Composite utility": run["composite"]}
    st.dataframe(pd.DataFrame([own] + run["references"]), use_container_width=True, hide_index=True)
    st.caption("Read your row against the other two. A generator that does little better than independent marginals on pair trends or predictive utility "
               "has not learned the relationships in the data. A generator that matches member copies everywhere may be copying records, which the Privacy page tests.")

st.download_button("⬇ Download Utility Summary",
                   pd.DataFrame({"Metric": ["Data Quality", "Column Shapes", "Column Pair Trends", "Validity", "Predictive Utility", "Statistical Fidelity", "Composite Utility"],
                                 "Score": [run["quality"], run["shapes_score"], run["pairs_score"], run["diagnostic"], run["predictive"], run["statistical"], run["composite"]]}).to_csv(index=False),
                   "utility_report.csv", "text/csv")
page_navigation(previous_page="pages/5_Generate_Synthetic_Data.py", home_page="app.py", next_page="pages/7_Privacy_Evaluation.py")
