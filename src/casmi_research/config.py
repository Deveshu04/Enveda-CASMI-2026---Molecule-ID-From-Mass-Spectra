"""Provenance: original.

Locations shared by the builders and analyses. Each can be set through an environment variable:

    CASMI_KAGGLE_USER   account that owns the datasets and notebooks the builders create (hosted notebook platform)
    CASMI_DATA_DIR      local folder with the challenge data and derived tables (not distributed)
    CASMI_RUNS_DIR      local folder with downloaded run outputs
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_USER = os.environ.get("CASMI_KAGGLE_USER", "your-username")
DATA_DIR = Path(os.environ.get("CASMI_DATA_DIR", REPO_ROOT / "data"))
RUNS_DIR = Path(os.environ.get("CASMI_RUNS_DIR", REPO_ROOT / "runs"))


def dataset(slug: str) -> str:
    """Full reference of a dataset or notebook owned by KAGGLE_USER."""
    return f"{KAGGLE_USER}/{slug}"
