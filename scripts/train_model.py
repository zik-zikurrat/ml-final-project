"""Train the final mobility-type model chosen in Stage 1, save it for the API and log the run to MLflow.

Run from the repository root:

    python scripts/train_model.py

What it does:
1. builds the 48 hour-share features of the 138 active zones (hidden_districts.data.zone_profiles);
2. fits StandardScaler + KMeans (k = 3, n_init = 10, random_state = 42), exactly as in Stage 1;
3. checks that training is deterministic (a second fit gives the same model) and that the labels are the
   Stage 1 labels in data/processed/zone_clusters.csv;
4. saves models/mobility_type_model.joblib: the fitted pipeline, the cluster names, the feature order and the
   training reference statistics used by the drift monitor;
5. logs parameters, metrics and the model file to MLflow (local file store ./mlruns, experiment "hidden-districts").
"""
import hashlib
import os

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn

from hidden_districts import clustering
from hidden_districts import data as d

MODEL_VERSION = "1.0.0"          # bump this by hand for every model that is deployed (see docs/ROLLBACK.md)
MODEL_PATH = d.ROOT / "models" / "mobility_type_model.joblib"
STAGE1_LABELS_PATH = d.PROCESSED / "zone_clusters.csv"
TRACKING_URI = (d.ROOT / "mlruns").as_uri()      # a plain folder in the repository, no MLflow server needed
EXPERIMENT_NAME = "hidden-districts"


def load_training_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hourly counts, zone facts and the 138 zone profiles (one row per zone, 48 shares + total_pickups)."""
    counts = d.load_counts()
    # zones 264 and 265 have "N/A" as borough and name in the TLC lookup; Stage 1 filled them the same way
    zones = d.load_zones().fillna({"borough": "Unknown", "service_zone": "Unknown", "zone": "Unknown location"})
    profiles = d.zone_profiles(counts, min_trips=d.MIN_TRIPS_PER_YEAR)
    return counts, zones, profiles


def check_deterministic(profiles: pd.DataFrame, pipeline) -> None:
    """Fit the model a second time and stop if anything differs (fixed seed -> identical model)."""
    second = clustering.fit_final_model(profiles)
    same_labels = np.array_equal(pipeline[-1].labels_, second[-1].labels_)
    same_centres = np.allclose(pipeline[-1].cluster_centers_, second[-1].cluster_centers_)
    if not (same_labels and same_centres):
        raise SystemExit("Training is not deterministic: two fits with the same seed gave different models.")


def name_clusters(counts: pd.DataFrame, zones: pd.DataFrame, profiles: pd.DataFrame, labels: np.ndarray) -> dict:
    """{cluster id: plain name}, using the same naming rules as Stage 1 (hidden_districts.clustering)."""
    ratio = clustering.weekday_weekend_ratio(counts)
    summary = clustering.cluster_summary(profiles, labels, zones, ratio)
    return {int(cluster): name for cluster, name in clustering.name_clusters(summary).items()}


def check_against_stage1(profiles: pd.DataFrame, labels: np.ndarray, names: dict) -> None:
    """Stop if the model does not reproduce the Stage 1 labels and names zone by zone."""
    stage1 = pd.read_csv(STAGE1_LABELS_PATH).set_index("zone_id").reindex(profiles.index)
    same_ids = np.array_equal(stage1["cluster"].to_numpy(), labels)
    same_names = stage1["cluster_name"].tolist() == [names[label] for label in labels]
    if not (same_ids and same_names):
        raise SystemExit("The trained model does not match the Stage 1 clusters in data/processed/zone_clusters.csv.")


def reference_statistics(pipeline, features: np.ndarray, zone_ids: np.ndarray, names: dict) -> dict:
    """What the drift monitor and the API need to know about the training data.

    Stored as plain numpy arrays and lists, so the API can load the file without pandas.
    """
    labels = pipeline[-1].labels_
    distances = pipeline.transform(features)                  # distance of every zone to each of the 3 centres
    own_distance = distances[np.arange(len(labels)), labels]  # distance to the centre of its own cluster
    return {
        "zone_ids": zone_ids.tolist(),
        "features": features,                                 # 138 x 48 shares: the reference sample for PSI / KS
        "labels": labels.tolist(),
        "type_shares": {names[c]: float(np.mean(labels == c)) for c in sorted(names)},
        "max_distance_to_centre": float(own_distance.max()),  # the API flags profiles farther than any training zone
    }


def fingerprint(features: np.ndarray) -> str:
    """A short hash of the training matrix: the same data always gives the same fingerprint."""
    return hashlib.sha256(np.ascontiguousarray(features).tobytes()).hexdigest()[:16]


def main() -> None:
    counts, zones, profiles = load_training_data()
    features = clustering.feature_matrix(profiles)            # 138 zones x 48 shares, in d.PROFILE_COLUMNS order

    pipeline = clustering.fit_final_model(profiles)           # StandardScaler + KMeans(k=3, n_init=10, seed=42)
    check_deterministic(profiles, pipeline)
    labels = pipeline[-1].labels_
    names = name_clusters(counts, zones, profiles, labels)
    check_against_stage1(profiles, labels, names)

    scores = clustering.clustering_scores(pipeline[0].transform(features), labels)
    sizes = {names[c]: int(np.sum(labels == c)) for c in sorted(names)}
    params = {"k": clustering.CHOSEN_K, "method": clustering.CHOSEN_METHOD, "n_init": clustering.N_INIT,
              "random_state": clustering.SEED, "scaler": "StandardScaler", "min_trips_per_year": d.MIN_TRIPS_PER_YEAR,
              "n_zones": features.shape[0], "n_features": features.shape[1], "model_version": MODEL_VERSION}
    size_metrics = {f"zones_in_type_{c}": sizes[names[c]] for c in sorted(names)}
    metrics = {**scores, "k": clustering.CHOSEN_K, "inertia": float(pipeline[-1].inertia_), **size_metrics}
    data_fingerprint = fingerprint(features)

    # MLflow 3 keeps the plain-folder store only in "maintenance mode" and refuses it unless this flag is set
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"kmeans-k{clustering.CHOSEN_K}-v{MODEL_VERSION}") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_version": MODEL_VERSION, "data_fingerprint": data_fingerprint,
                         "sklearn_version": sklearn.__version__})
        mlflow.log_dict({"cluster_names": names, "cluster_sizes": sizes, "feature_order": d.PROFILE_COLUMNS},
                        "model_card.json")

        artifact = {
            "model_version": MODEL_VERSION,
            "pipeline": pipeline,
            "cluster_names": names,
            "feature_order": list(d.PROFILE_COLUMNS),
            "reference": reference_statistics(pipeline, features, profiles.index.to_numpy(), names),
            "training": {"params": params, "metrics": metrics, "data_fingerprint": data_fingerprint,
                         "sklearn_version": sklearn.__version__, "mlflow_run_id": run.info.run_id},
        }
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")

    print(f"model {MODEL_VERSION} saved to {MODEL_PATH.relative_to(d.ROOT)} (MLflow run {run.info.run_id})")
    print(f"types: {sizes}")
    print("scores: " + ", ".join(f"{name} {value:.4f}" for name, value in scores.items()))
    print(f"data fingerprint: {data_fingerprint}")


if __name__ == "__main__":
    main()
