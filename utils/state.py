import streamlit as st

from . import config
from .dataset_utils import make_mia_split
from .storage import (load_dataset_config, load_metadata, load_mia_split, load_processed_dataset, load_synthetic_dataset,
                      load_synthetic_meta)


def restore_session():
    """
    Rebuild the session from disk after a browser refresh. Without this, the schema
    (especially which columns are categorical) is silently lost while the data survives,
    and later pages would treat categorical codes as numbers.
    """
    ss = st.session_state
    cfg = load_dataset_config()
    if cfg:
        if ss.get("categorical_columns") is None:
            ss["categorical_columns"] = cfg.get("categorical_columns", [])
        if not ss.get("dataset_config"):
            processed = load_processed_dataset()
            if processed is not None:
                ss["dataset"] = processed
                ss["dataset_config"] = cfg
    if ss.get("metadata_dict") is None:
        metadata = load_metadata()
        if metadata:
            ss["metadata_dict"] = metadata
    dataset = ss.get("dataset")
    if ss.get("synthetic_data") is None and dataset is not None:
        synthetic = load_synthetic_dataset()
        if synthetic is not None and set(synthetic.columns) == set(dataset.columns):
            meta = load_synthetic_meta()
            ss["synthetic_data"] = synthetic
            ss["synthetic_source"] = meta.get("source", "Previously saved dataset")
            ss["mia_split_type"] = meta.get("mia_split_type", "ctgan_training_holdout")


def resolve_mia_split(original):
    """
    Return (members, non_members, split_type, error). Used by BOTH evaluation pages, so the utility
    reference generators and the privacy attack always use the same split.
    """
    ss = st.session_state
    split_type = ss.get("mia_split_type", "ctgan_training_holdout")
    if split_type == "reference_proxy":
        members, non_members, _ = make_mia_split(original, 0.20, config.RANDOM_SEED)
    else:
        members, non_members = ss.get("members"), ss.get("non_members")
        if members is None or non_members is None:
            members, non_members = load_mia_split()
    if members is None or non_members is None or len(non_members) == 0:
        return None, None, split_type, "No valid member / non-member split is available. Retrain CTGAN with the holdout enabled."
    if set(members.columns) != set(original.columns) or len(members) + len(non_members) != len(original):
        return None, None, split_type, ("The saved member / non-member split does not match the current dataset "
                                        "(different columns or row count). Retrain CTGAN so the split is rebuilt.")
    return members, non_members, split_type, None
