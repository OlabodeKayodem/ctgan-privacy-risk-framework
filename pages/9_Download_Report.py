import json
from datetime import datetime

import pandas as pd
import streamlit as st

from utils import config
from utils.navigation import page_navigation
from utils.provenance import library_versions
from utils.state import restore_session
from utils.storage import (load_ctgan_loss, load_dashboard_results, load_metadata, load_preprocessing_log, load_privacy_results,
                           load_training_config, load_utility_results)

st.set_page_config(page_title="Download Report", page_icon="📥", layout="wide")
st.title("📥 Download Centre")

restore_session()
dataset = st.session_state.get("dataset")
synthetic = st.session_state.get("synthetic_data")
metadata = st.session_state.get("metadata") or load_metadata()
if dataset is None:
    st.warning("No original dataset is available.")
    st.stop()

utility, privacy, dashboard = load_utility_results(), load_privacy_results(), load_dashboard_results()
training, prep = load_training_config(), load_preprocessing_log()
if not utility or not privacy:
    st.warning("The report needs saved results. Run the Utility Evaluation and Privacy Evaluation pages first. "
               "Nothing is filled in with placeholder zeros.")


def f(v, digits=4):
    return "not evaluated" if v is None else f"{v:.{digits}f}"


def g(res, key):
    return None if not res else res.get(key)


lines = [
    "CTGAN Synthetic Data Utility & Privacy Evaluation Framework",
    f"Report generated: {datetime.now().strftime('%d %B %Y, %I:%M:%S %p')}",
    "",
    "DATA",
    f"Synthetic dataset source: {st.session_state.get('synthetic_source', 'Unknown')}",
    f"Original records: {len(dataset):,} | Synthetic records: {len(synthetic) if synthetic is not None else 0:,} | Features: {dataset.shape[1]}",
]
if prep:
    s = prep["summary"]
    lines += [f"Preprocessing: {s['rows_before']:,} rows in, {s['duplicates_removed']:,} duplicates removed, {s['rows_after']:,} rows out. "
              f"Numerical missing: {s['fill_numeric']}. Categorical missing: {s['fill_categorical']}."]
if training:
    lines += [f"CTGAN: {training['epochs']} epochs, batch size {training['batch_size_effective']} (requested {training['batch_size_requested']}), "
              f"embedding {training['embedding_dim']}, seed {training['seed']}, holdout {'on' if training['holdout_enabled'] else 'off'}, "
              f"{training['training_rows']:,} training rows."]
if training and training.get("ctgan_parameters"):
    lines += ["CTGAN settings actually used (including defaults): " + "; ".join(f"{k}={v}" for k, v in training["ctgan_parameters"].items())]
loss_rows = load_ctgan_loss()
if loss_rows:
    lines += [f"CTGAN loss, first epoch: generator {loss_rows[0]['Generator Loss']:.3f}, discriminator {loss_rows[0]['Discriminator Loss']:.3f}; "
              f"last epoch: generator {loss_rows[-1]['Generator Loss']:.3f}, discriminator {loss_rows[-1]['Discriminator Loss']:.3f} (stability only, not a quality measure)."]
lines += [
    "",
    "UTILITY",
    f"Data quality: {f(g(utility, 'quality_score'))} (column shapes {f(g(utility, 'column_shapes_score'))}, pair trends {f(g(utility, 'column_pair_trends_score'))}, validity {f(g(utility, 'diagnostic_score'))})",
    f"SDMetrics library cross-check: {g(utility, 'library_crosscheck') or 'not run (library not installed or switched off)'}",
    f"Predictive utility: {f(g(utility, 'predictive_utility'))} (target: {g(utility, 'target_column') or 'none'}, task: {g(utility, 'task_type') or 'none'})",
    f"Statistical fidelity: {f(g(utility, 'statistical_fidelity'))}",
    f"Model agreement (real-trained vs synthetic-trained): {g(utility, 'model_agreement') or 'not evaluated'}",
    f"Composite utility: {f(g(utility, 'composite_utility'))} (effective weights: {g(utility, 'effective_weights')})",
    "",
    "PRIVACY",
    f"Risk level: {g(privacy, 'privacy_level') or 'not evaluated'} | Privacy preservation score: {f(g(privacy, 'privacy_score'))}",
    f"Attack advantage (TPR minus FPR): {f(g(privacy, 'attack_advantage'))} | 95% CI: {g(privacy, 'attack_advantage_ci')}",
    f"ROC-AUC: {f(g(privacy, 'roc_auc'))} | 95% CI: {g(privacy, 'roc_auc_ci')} | distinguishable from chance: {g(privacy, 'distinguishable_from_chance')}",
    f"Median DCR members / non-members: {f(g(privacy, 'median_dcr'))} / {f(g(privacy, 'median_dcr_non_members'))}",
    f"Exact match rate members / non-members: {f(g(privacy, 'exact_match_rate_members'))} / {f(g(privacy, 'exact_match_rate_non_members'))}",
    f"Membership split: {g(privacy, 'split_type') or 'unknown'}",
    f"Recommendation: {g(privacy, 'recommendation') or 'not available'}",
    "",
    "REFERENCE GENERATORS (same code, same split; read your generator between these)",
    "Utility: " + str(g(utility, "reference_generators") or "not run"),
    "Privacy: " + str(g(privacy, "reference_generators") or "not run"),
    "",
    "SOFTWARE VERSIONS (this machine, now)",
    "; ".join(f"{k} {v}" for k, v in library_versions().items()),
    ("Versions when CTGAN was trained: " + "; ".join(f"{k} {v}" for k, v in training["library_versions"].items())
     if training and training.get("library_versions") else "Versions at training time were not recorded."),
    "",
    "RELEASE DECISION",
    (dashboard or {}).get("release_verdict", "Open the Executive Dashboard to compute the release decision."),
]
summary = "\n".join(lines)

st.header("Executive Summary")
st.text_area("Summary", summary, height=420)
st.download_button("⬇ Download Executive Summary", summary, "executive_summary.txt", "text/plain")

st.header("Master Results Table")
if dashboard and dashboard.get("master_results"):
    master = pd.DataFrame(dashboard["master_results"])
    st.dataframe(master, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download Master Results CSV", master.to_csv(index=False), "master_results.csv", "text/csv")
else:
    master = pd.DataFrame(columns=["Category", "Metric", "Result"])
    st.info("Open the Executive Dashboard once to build the master results table.")

st.header("Original and Synthetic Data")
st.download_button("⬇ Download Original (processed) Dataset", dataset.to_csv(index=False), "original_dataset.csv", "text/csv")
if synthetic is not None:
    st.download_button("⬇ Download Synthetic Dataset", synthetic.to_csv(index=False), "synthetic_dataset.csv", "text/csv")
if metadata is not None:
    metadata_dict = metadata.to_dict() if hasattr(metadata, "to_dict") else metadata
    st.download_button("⬇ Download Metadata", json.dumps(metadata_dict, indent=4), "metadata.json", "application/json")
if prep:
    st.download_button("⬇ Download Preprocessing Log", pd.DataFrame(prep["columns"]).to_csv(index=False), "preprocessing_log.csv", "text/csv")

report = (summary + "\n\nMASTER RESULTS\n" + master.to_string(index=False) + "\n\n"
          + config.METHODOLOGY_MD.replace("`", "").replace("**", "").replace("*", "") + "\n\nNOTES\n"
          + "\n".join(f"- {n}" for n in (g(utility, "notes") or ["none"])))
st.header("Complete Evaluation Report")
st.text_area("Report Preview", report, height=500)
st.download_button("⬇ Download Complete Evaluation Report", report, "CTGAN_Evaluation_Report.txt", "text/plain")

st.header("Study Scope")
st.info("The framework is intended for structured tabular datasets. Predictive utility is configured per dataset; privacy and statistical "
        "evaluations use the dataset schema rather than hard-coded field names. Privacy results cover distance-based membership inference only.")

page_navigation(previous_page="pages/8_Dashboard.py", home_page="app.py")
