"""Shared test fixtures. They only use files committed to the repository (no network, no raw data):
models/mobility_type_model.joblib, data/processed/zone_hour_counts.parquet and data/processed/zone_clusters.csv.
"""
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import DEFAULT_MODEL_PATH, app
from hidden_districts import data as d
from hidden_districts import drift


@pytest.fixture(scope="session")
def client():
    """A test client for the API. Using it inside `with` runs the start-up code, which loads the model."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def artifact() -> dict:
    return joblib.load(DEFAULT_MODEL_PATH)


@pytest.fixture(scope="session")
def stage1_labels() -> pd.DataFrame:
    """The Stage 1 cluster of each of the 138 zones (zone_id -> cluster, cluster_name)."""
    return pd.read_csv(d.PROCESSED / "zone_clusters.csv").set_index("zone_id")


@pytest.fixture(scope="session")
def zone_counts(stage1_labels: pd.DataFrame) -> pd.DataFrame:
    """The 48 hourly pickup counts (wd_00..we_23) of every clustered zone, built from the processed data."""
    return drift.hourly_count_table(d.load_counts(), stage1_labels.index)

