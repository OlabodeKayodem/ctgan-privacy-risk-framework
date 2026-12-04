import json
import os

import pandas as pd

DATA_DIR = "data"
MODEL_DIR = "models"
RESULT_DIR = "results"

UPLOADED_DATA_FILE = os.path.join(DATA_DIR, "uploaded_dataset.csv")
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, "processed_dataset.csv")
SYNTHETIC_DATA_FILE = os.path.join(DATA_DIR, "synthetic_dataset.csv")
MIA_MEMBERS_FILE = os.path.join(DATA_DIR, "mia_members.csv")
MIA_NON_MEMBERS_FILE = os.path.join(DATA_DIR, "mia_non_members.csv")
METADATA_FILE = os.path.join(MODEL_DIR, "metadata.json")
CTGAN_MODEL_FILE = os.path.join(MODEL_DIR, "trained_ctgan.pkl")
SETTINGS_FILE = os.path.join(RESULT_DIR, "settings.json")
DATASET_CONFIG_FILE = os.path.join(RESULT_DIR, "dataset_config.json")
PREPROCESSING_LOG_FILE = os.path.join(RESULT_DIR, "preprocessing_log.json")
TRAINING_CONFIG_FILE = os.path.join(RESULT_DIR, "training_config.json")
CTGAN_LOSS_FILE = os.path.join(RESULT_DIR, "ctgan_loss.json")
SYNTHETIC_META_FILE = os.path.join(RESULT_DIR, "synthetic_meta.json")
UTILITY_RESULTS_FILE = os.path.join(RESULT_DIR, "utility_results.json")
PRIVACY_RESULTS_FILE = os.path.join(RESULT_DIR, "privacy_results.json")
DASHBOARD_RESULTS_FILE = os.path.join(RESULT_DIR, "dashboard_results.json")

for directory in (DATA_DIR, MODEL_DIR, RESULT_DIR):
    os.makedirs(directory, exist_ok=True)


def _remove(paths):
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def _save_csv(df, path):
    df.to_csv(path, index=False)


def _load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def save_uploaded_dataset(df): _save_csv(df, UPLOADED_DATA_FILE)
def load_uploaded_dataset(): return _load_csv(UPLOADED_DATA_FILE)
def save_processed_dataset(df): _save_csv(df, PROCESSED_DATA_FILE)
def load_processed_dataset(): return _load_csv(PROCESSED_DATA_FILE)
def save_synthetic_dataset(df): _save_csv(df, SYNTHETIC_DATA_FILE)
def load_synthetic_dataset(): return _load_csv(SYNTHETIC_DATA_FILE)


def save_mia_split(members, non_members):
    _save_csv(members, MIA_MEMBERS_FILE)
    _save_csv(non_members, MIA_NON_MEMBERS_FILE)


def load_mia_split():
    return _load_csv(MIA_MEMBERS_FILE), _load_csv(MIA_NON_MEMBERS_FILE)


def save_metadata(metadata):
    data = metadata.to_dict() if hasattr(metadata, "to_dict") else metadata
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_metadata():
    if not os.path.exists(METADATA_FILE):
        return None
    with open(METADATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def save_ctgan_model(model): model.save(CTGAN_MODEL_FILE)
def load_ctgan_model(): return CTGAN_MODEL_FILE if os.path.exists(CTGAN_MODEL_FILE) else None


def save_results(filename, results):
    with open(os.path.join(RESULT_DIR, filename), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, default=str)


def load_results(filename):
    path = os.path.join(RESULT_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_settings(settings): save_results("settings.json", settings)
def load_settings(): return load_results("settings.json") or {}
def save_dataset_config(config): save_results("dataset_config.json", config)
def load_dataset_config(): return load_results("dataset_config.json")
def save_preprocessing_log(log): save_results("preprocessing_log.json", log)
def load_preprocessing_log(): return load_results("preprocessing_log.json")
def save_training_config(cfg): save_results("training_config.json", cfg)
def load_training_config(): return load_results("training_config.json")
def save_ctgan_loss(rows): save_results("ctgan_loss.json", rows)
def load_ctgan_loss(): return load_results("ctgan_loss.json")
def save_synthetic_meta(meta): save_results("synthetic_meta.json", meta)
def load_synthetic_meta(): return load_results("synthetic_meta.json") or {}
def save_utility_results(results): save_results("utility_results.json", results)
def load_utility_results(): return load_results("utility_results.json")
def save_privacy_results(results): save_results("privacy_results.json", results)
def load_privacy_results(): return load_results("privacy_results.json")
def save_dashboard_results(results): save_results("dashboard_results.json", results)
def load_dashboard_results(): return load_results("dashboard_results.json")


# ------------------------------------------------------------------ invalidation
# Anything computed from an older dataset, schema, model or synthetic file must never
# be silently reused. These helpers delete such stale files from disk, not just from the session.
def clear_evaluation_results():
    """Results that depend on the synthetic dataset."""
    _remove([UTILITY_RESULTS_FILE, PRIVACY_RESULTS_FILE, DASHBOARD_RESULTS_FILE])


def clear_synthetic_artifacts():
    _remove([SYNTHETIC_DATA_FILE, SYNTHETIC_META_FILE])
    clear_evaluation_results()


def clear_model_artifacts():
    """Everything that depends on the processed dataset and schema."""
    _remove([MIA_MEMBERS_FILE, MIA_NON_MEMBERS_FILE, CTGAN_MODEL_FILE, TRAINING_CONFIG_FILE, CTGAN_LOSS_FILE])
    clear_synthetic_artifacts()


def clear_project_artifacts():
    """A new upload invalidates everything derived from the previous one."""
    _remove([PROCESSED_DATA_FILE, METADATA_FILE, SETTINGS_FILE, DATASET_CONFIG_FILE, PREPROCESSING_LOG_FILE])
    clear_model_artifacts()
