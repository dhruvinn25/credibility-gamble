"""Paths used by every notebook and script.

The raw CSV is too large for the repo. Its location is resolved in this order:
  1. the LC_RAW_CSV environment variable
  2. "raw_csv" in local_config.json at the repo root (gitignored, one per machine)
  3. data/raw/accepted_2007_to_2018Q4.csv
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "figures"
TABLEAU = ROOT / "tableau"

RAW_NAME = "accepted_2007_to_2018Q4.csv"


def _local(key: str) -> str | None:
    local = ROOT / "local_config.json"
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8-sig")).get(key)
    return None


def raw_csv() -> Path:
    env = os.environ.get("LC_RAW_CSV")
    if env:
        return Path(env)
    path = _local("raw_csv")
    return Path(path) if path else DATA / "raw" / RAW_NAME


def team_clean_parquet() -> Path:
    """The team's cleaned table from Part A (lending_club_1st_draft.ipynb): 776,276 finished loans × 76 columns.

    Resolved from LC_CLEAN_PARQUET, then "clean_parquet" in local_config.json, then data/loans_clean.parquet.
    """
    env = os.environ.get("LC_CLEAN_PARQUET")
    if env:
        return Path(env)
    path = _local("clean_parquet")
    return Path(path) if path else DATA / "loans_clean.parquet"


# Processed files, all rebuilt by notebooks/01_cleaning.ipynb
RAW_PARQUET = DATA / "loans_raw.parquet"      # raw CSV as-is, every column kept as text
CLEAN_PARQUET = DATA / "loans_clean.parquet"  # typed and cleaned, all loans
MODEL_PARQUET = DATA / "loans_model.parquet"  # matured loans with a known outcome
TABLEAU_CSV = TABLEAU / "loans_dashboard.csv"
