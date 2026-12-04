"""Record exactly which software produced the results (reproducibility, not scoring)."""
from importlib import metadata

LIBRARIES = ["sdv", "ctgan", "rdt", "torch", "scikit-learn", "xgboost", "sdmetrics", "scipy", "numpy", "pandas", "streamlit"]


def library_versions():
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out
