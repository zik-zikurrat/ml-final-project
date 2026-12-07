"""Tests of the saved model file models/mobility_type_model.joblib."""
import numpy as np
import sklearn

from hidden_districts import data as d


def test_artifact_has_everything_the_api_and_the_drift_monitor_need(artifact):
    assert set(artifact) == {"model_version", "pipeline", "cluster_names", "feature_order", "reference", "training"}
    assert artifact["cluster_names"] == {0: "Nightlife", 1: "All-day hub", 2: "Morning commuter"}
    assert artifact["feature_order"] == d.PROFILE_COLUMNS
    assert artifact["reference"]["features"].shape == (138, 48)
    assert artifact["reference"]["max_distance_to_centre"] > 0


def test_artifact_was_trained_with_the_installed_scikit_learn(artifact):
    """A pickled model is only safe to load with the scikit-learn version that saved it."""
    assert artifact["training"]["sklearn_version"] == sklearn.__version__


def test_reference_labels_are_the_stage1_labels(artifact, stage1_labels):
    labels = stage1_labels.loc[artifact["reference"]["zone_ids"], "cluster"].to_numpy()

    assert np.array_equal(artifact["reference"]["labels"], labels)
    assert np.array_equal(artifact["pipeline"].predict(artifact["reference"]["features"]), labels)
