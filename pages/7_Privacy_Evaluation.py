import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from utils import config
from utils.baselines import DESCRIPTIONS, build_references
from utils.navigation import page_navigation
from utils.privacy_metrics import (classify_risk, dcr_summary, evaluate_mia, nndr_summary,
                                   privacy_score_from_advantage)
from utils.state import resolve_mia_split, restore_session
from utils.storage import save_privacy_results

st.set_page_config(page_title="Privacy Evaluation", page_icon="🔒", layout="wide")
st.title("🔒 Privacy Risk Evaluation")
st.markdown("Membership disclosure risk measured with one transparent attack (a threshold on the distance to the closest synthetic record), "
            "plus DCR and NNDR for members and non-members.")

restore_session()
original = st.session_state.get("dataset")
synthetic = st.session_state.get("synthetic_data")
categorical_columns = st.session_state.get("categorical_columns", [])
source = st.session_state.get("synthetic_source", "Unknown")

if original is None or synthetic is None:
    st.warning("Please complete dataset preparation and synthetic data generation first.")
    st.stop()
if set(original.columns) != set(synthetic.columns):
    st.error("Original and synthetic datasets do not have the same schema.")
    st.stop()
synthetic = synthetic[original.columns]

# ------------------------------------------------------------------ resolve the member / non-member split
members, non_members, split_type, split_error = resolve_mia_split(original)
if split_error:
    st.error(split_error)
    st.stop()

st.info(f"Synthetic dataset source: **{source}** | members: **{len(members):,}** | non-members: **{len(non_members):,}** | synthetic rows: **{len(synthetic):,}**")
if split_type == "reference_proxy":
    st.warning("This synthetic dataset came from an external generator. The member / non-member split is a reference proxy (a random 20% holdout), "
               "because the generator's true training set is unknown. Use the result for comparison, not as proof of privacy.")
st.markdown(
    "**How to read this page.** Members were used to train CTGAN; non-members were held out. If the synthetic data memorised its training records, "
    "members sit **closer** to the synthetic data than non-members do, and an attacker can exploit that. If both groups are equally close, nothing is leaking through this route."
)
with st.expander("Exact attack protocol and decision rules"):
    st.markdown(config.METHODOLOGY_MD)

# ------------------------------------------------------------------ run
use_references = st.checkbox("Also attack the two reference generators (recommended)", value=True,
                             help="Independent marginals should show almost no leakage and member copies should show a lot. Your generator is read between them.")
if st.button("▶ Run privacy evaluation", type="primary"):
    with st.spinner("Computing distances and running the attack..."):
        mia = evaluate_mia(members, non_members, synthetic, categorical_columns)
        dcr_table, dcr_cmp = dcr_summary(mia)
        nndr_table = nndr_summary(mia)
    adv = mia["Attack_Advantage"]
    level = classify_risk(adv)
    score = privacy_score_from_advantage(adv)
    exact_m = float(dcr_table.loc[dcr_table.Group == "Members", "Exact match rate (distance = 0)"].iloc[0])
    exact_n = float(dcr_table.loc[dcr_table.Group == "Non-members", "Exact match rate (distance = 0)"].iloc[0])
    recommendation = {
        "HIGH": "Do not release without additional privacy controls (for example differential privacy, fewer epochs, or removing copied records).",
        "MODERATE": "Suitable only for controlled research use under governance. Investigate the exact-match rate and retrain with fewer epochs if it is not near zero.",
        "LOW": "No measurable membership leakage under this attack. This does not prove privacy against stronger or different attacks.",
    }[level]
    references = []
    if use_references:
        with st.spinner("Attacking the reference generators..."):
            for name, ref in build_references(members, len(synthetic), config.RANDOM_SEED).items():
                ref_mia = evaluate_mia(members, non_members, ref, categorical_columns)
                ref_dcr, _ = dcr_summary(ref_mia)
                references.append({"Generator": name, "Attack advantage": ref_mia["Attack_Advantage"],
                                   "Advantage CI low": ref_mia["Attack_Advantage_CI"][0], "Advantage CI high": ref_mia["Attack_Advantage_CI"][1],
                                   "ROC-AUC": ref_mia["ROC_AUC"], "Risk level": classify_risk(ref_mia["Attack_Advantage"]),
                                   "Exact match rate (members)": float(ref_dcr["Exact match rate (distance = 0)"].iloc[0])})
    st.session_state["privacy_run"] = {"references": references, "mia": mia, "dcr": dcr_table, "dcr_cmp": dcr_cmp, "nndr": nndr_table, "level": level,
                                        "score": score, "recommendation": recommendation, "exact_m": exact_m, "exact_n": exact_n}
    save_privacy_results({
        "privacy_score": score, "privacy_level": level, "recommendation": recommendation,
        "attack_advantage": adv, "attack_advantage_ci": mia["Attack_Advantage_CI"],
        "roc_auc": mia["ROC_AUC"], "roc_auc_ci": mia["ROC_AUC_CI"],
        "distinguishable_from_chance": mia["distinguishable_from_chance"],
        "tpr": mia["TPR"], "fpr": mia["FPR"], "balanced_accuracy": mia["Balanced_Accuracy"],
        "attack_accuracy": mia["Accuracy"], "majority_baseline": mia["Majority_Baseline"], "precision": mia["Precision"],
        "mean_dcr": float(dcr_table.Mean.iloc[0]), "median_dcr": float(dcr_table.Median.iloc[0]),
        "mean_dcr_non_members": float(dcr_table.Mean.iloc[1]), "median_dcr_non_members": float(dcr_table.Median.iloc[1]),
        "dcr_median_ratio": dcr_cmp["median_ratio_members_over_nonmembers"],
        "share_members_closer_than_holdout_median": dcr_cmp["share_members_closer_than_holdout_median"],
        "mann_whitney_p": dcr_cmp["mann_whitney_p_members_closer"],
        "mean_nndr": float(nndr_table.Mean.iloc[0]), "median_nndr": float(nndr_table.Median.iloc[0]),
        "mean_nndr_non_members": float(nndr_table.Mean.iloc[1]),
        "exact_match_rate_members": exact_m, "exact_match_rate_non_members": exact_n,
        "members_used": mia["n_members_used"], "non_members_used": mia["n_non_members_used"],
        "evaluation_records": mia["n_evaluation"], "calibration_records": mia["n_calibration"],
        "threshold_distance": mia["threshold_distance"],
        "reference_generators": references,
        "synthetic_source": source, "split_type": split_type,
        "synthetic_rows": len(synthetic), "seed": config.RANDOM_SEED,
    })

run = st.session_state.get("privacy_run")
if run is None:
    st.info("Press **Run privacy evaluation** to compute the results.")
    page_navigation(previous_page="pages/6_Utility_Evaluation.py", home_page="app.py", next_page="pages/8_Dashboard.py")
    st.stop()

mia, level, score = run["mia"], run["level"], run["score"]
adv, adv_ci, auc_ci = mia["Attack_Advantage"], mia["Attack_Advantage_CI"], mia["ROC_AUC_CI"]

# ------------------------------------------------------------------ attack results
st.header("Membership Inference Attack")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Attack advantage (TPR minus FPR)", f"{adv:.3f}", help="0 means the attacker does no better than guessing.")
c2.metric("ROC-AUC", f"{mia['ROC_AUC']:.3f}", help="0.5 means no ability to separate members from non-members.")
c3.metric("True positive rate", f"{mia['TPR']:.3f}")
c4.metric("False positive rate", f"{mia['FPR']:.3f}")
st.write(f"95% confidence interval: advantage **{adv_ci[0]:.3f} to {adv_ci[1]:.3f}**, ROC-AUC **{auc_ci[0]:.3f} to {auc_ci[1]:.3f}**. "
         + ("The attack is **statistically distinguishable from chance** (the AUC interval is above 0.5)."
            if mia["distinguishable_from_chance"] else
            "The attack is **not statistically distinguishable from chance** (the AUC interval includes 0.5)."))
st.dataframe(pd.DataFrame({
    "Item": ["Members used", "Non-members used", "Records used to choose the threshold", "Records used for evaluation",
             "Chosen distance threshold (Gower)", "Gower columns", "Balanced accuracy", "Plain accuracy", "Accuracy of always guessing the larger class", "Precision (depends on the member ratio)"],
    "Value": [mia["n_members_used"], mia["n_non_members_used"], mia["n_calibration"], mia["n_evaluation"],
              ("none found (the attack predicts nobody)" if mia["threshold_distance"] is None else f"{mia['threshold_distance']:.5f}"), mia["n_gower_columns"], f"{mia['Balanced_Accuracy']:.3f}", f"{mia['Accuracy']:.3f}",
              f"{mia['Majority_Baseline']:.3f}", f"{mia['Precision']:.3f}"]}), use_container_width=True, hide_index=True)
st.caption("Plain accuracy is shown only for completeness. It is misleading when members and non-members are not equally frequent, which is why the verdict uses TPR minus FPR.")

left, right = st.columns(2)
with left:
    cm = np.array([[mia["TN"], mia["FP"]], [mia["FN"], mia["TP"]]])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                    x=["Predicted non-member", "Predicted member"], y=["Actual non-member", "Actual member"],
                    title="Confusion matrix (evaluation half)")
    st.plotly_chart(fig, use_container_width=True)
with right:
    fpr, tpr, _ = roc_curve(mia["y_test"], mia["scores_test"])
    roc = go.Figure()
    roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Attack (AUC {mia['ROC_AUC']:.3f})"))
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Pure guessing", line=dict(dash="dash")))
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    st.plotly_chart(roc, use_container_width=True)

# ------------------------------------------------------------------ record level
st.header("Record-Level Evidence: Distance to the Closest Synthetic Record")
hist = pd.concat([pd.DataFrame({"DCR": mia["dist_members"]["D1"], "Group": "Members"}),
                  pd.DataFrame({"DCR": mia["dist_non_members"]["D1"], "Group": "Non-members"})])
st.plotly_chart(px.histogram(hist, x="DCR", color="Group", barmode="overlay", opacity=0.6, nbins=60, histnorm="probability",
                             title="If the two histograms overlap, members are not closer to the synthetic data than non-members"),
                use_container_width=True)
cmp_ = run["dcr_cmp"]
c1, c2, c3 = st.columns(3)
c1.metric("Median DCR members / non-members", f"{cmp_['median_ratio_members_over_nonmembers']:.3f}", help="Near 1 is healthy. Well below 1 suggests memorisation.")
c2.metric("Members closer than the holdout median", f"{cmp_['share_members_closer_than_holdout_median']:.1%}", help="50% is expected when nothing leaks.")
c3.metric("Mann-Whitney p-value (members closer)", f"{cmp_['mann_whitney_p_members_closer']:.4f}", help="Small value means members are significantly closer.")
t1, t2 = st.columns(2)
with t1:
    st.subheader("Distance to Closest Record (DCR)")
    st.dataframe(run["dcr"], use_container_width=True, hide_index=True)
    st.caption("Exact match rate = share of real records that have an identical synthetic record. Compare members with non-members: a gap means copying.")
with t2:
    st.subheader("Nearest Neighbour Distance Ratio (NNDR)")
    st.dataframe(run["nndr"], use_container_width=True, hide_index=True)
    st.caption("NNDR = nearest distance / second nearest distance. Values near 0 mean one synthetic record almost duplicates the real record.")

# ------------------------------------------------------------------ references
if run["references"]:
    st.header("Reference Generators: a floor and a ceiling")
    for name, text in DESCRIPTIONS.items():
        st.markdown(f"- **{name}:** {text}")
    own = {"Generator": f"Your synthetic data ({source})", "Attack advantage": adv, "Advantage CI low": adv_ci[0], "Advantage CI high": adv_ci[1],
           "ROC-AUC": mia["ROC_AUC"], "Risk level": level, "Exact match rate (members)": run["exact_m"]}
    st.dataframe(pd.DataFrame([own] + run["references"]), use_container_width=True, hide_index=True)
    st.caption("The attack is the same for all three rows. Independent marginals is the leakage you get with no record-level memory. "
               "Member copies is the leakage of pure memorisation. If your row sits near the ceiling, the generator is copying; if it sits near the floor, it is not.")

# ------------------------------------------------------------------ verdict
st.header("Overall Privacy Assessment")
icon = {"HIGH": "🔴", "MODERATE": "🟡", "LOW": "🟢"}[level]
c1, c2 = st.columns(2)
c1.metric("Privacy Preservation Score", f"{score * 100:.2f}%", help="1 minus max(0, attack advantage).")
c2.metric("Risk level", f"{icon} {level}")
analysis = (f"The threshold attack achieved an advantage of {adv:.3f} (95% CI {adv_ci[0]:.3f} to {adv_ci[1]:.3f}) and ROC-AUC {mia['ROC_AUC']:.3f}. "
            f"{run['exact_m']:.2%} of members and {run['exact_n']:.2%} of non-members have an exact synthetic copy. "
            f"Rule applied: HIGH at {config.RISK_HIGH_ADVANTAGE} or more, MODERATE at {config.RISK_MODERATE_ADVANTAGE} or more, otherwise LOW.")
{"HIGH": st.error, "MODERATE": st.warning, "LOW": st.success}[level](analysis)
st.write(f"**Recommendation:** {run['recommendation']}")
st.caption("Scope: this evaluates one attack family (distance-based membership inference). A low risk here does not guarantee protection against attribute inference or stronger attacks.")

summary = pd.DataFrame({
    "Metric": ["Attack advantage", "Advantage CI low", "Advantage CI high", "ROC-AUC", "AUC CI low", "AUC CI high", "TPR", "FPR",
               "Median DCR members", "Median DCR non-members", "Mean NNDR members", "Mean NNDR non-members", "Exact match rate members", "Exact match rate non-members"],
    "Value": [adv, adv_ci[0], adv_ci[1], mia["ROC_AUC"], auc_ci[0], auc_ci[1], mia["TPR"], mia["FPR"],
              run["dcr"].Median.iloc[0], run["dcr"].Median.iloc[1], run["nndr"].Mean.iloc[0], run["nndr"].Mean.iloc[1], run["exact_m"], run["exact_n"]]})
st.dataframe(summary, use_container_width=True, hide_index=True)
st.download_button("⬇ Download Privacy Report", summary.to_csv(index=False), "privacy_report.csv", "text/csv")

page_navigation(previous_page="pages/6_Utility_Evaluation.py", home_page="app.py", next_page="pages/8_Dashboard.py")
