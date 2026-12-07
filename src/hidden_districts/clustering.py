"""Stage 1 helpers: the feature matrix, the final clustering model, cluster summaries and names.

The notebook notebooks/01_clustering.ipynb explains every choice made here.
"""
from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from hidden_districts import data as d

SEED = 42
CHOSEN_K = 3                 # chosen in the notebook, Section 3 (wins 4 of 6 criteria)
CHOSEN_METHOD = "kmeans"
N_INIT = 10                  # restarts per fit; the best run is kept

WEEKDAY_COLUMNS = [f"wd_{h:02d}" for h in range(24)]
WEEKEND_COLUMNS = [f"we_{h:02d}" for h in range(24)]
MORNING_HOURS = [6, 7, 8, 9]                 # weekday morning rush, 06:00-09:59
NIGHT_HOURS = [22, 23, 0, 1, 2, 3]           # weekend night out, 22:00-03:59
NIGHTLIFE_MIN_SHARE = 0.40                   # weekend night share above this -> "Nightlife"
MORNING_PEAK_LAST_HOUR = 10                  # weekday peak at or before 10:00 -> "Morning commuter"
SQ_FEET_TO_KM2 = 0.09290304 / 1e6
ZONE_SHAPEFILE = d.ROOT / "data" / "external" / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"


# ---------------------------------------------------------------- features and models

def feature_matrix(profiles: pd.DataFrame) -> np.ndarray:
    """The 48 hour-share columns as a float array (one row per zone)."""
    return profiles[d.PROFILE_COLUMNS].to_numpy(dtype=float)


def make_model(k: int, method: str = "kmeans", seed: int = SEED) -> Pipeline:
    """An unfitted pipeline: standardise each of the 48 columns, then cluster into k groups."""
    if method == "kmeans":
        algorithm = KMeans(n_clusters=k, n_init=N_INIT, random_state=seed)
    elif method == "gmm":
        # 'diag': each cluster has its own variance per hour but no correlations between hours,
        # because 138 zones are far too few to estimate a full 48 x 48 covariance per cluster
        algorithm = GaussianMixture(n_components=k, covariance_type="diag", n_init=N_INIT, random_state=seed)
    else:
        raise ValueError(f"unknown method: {method}")
    return make_pipeline(StandardScaler(), algorithm)


def fit_final_model(profiles: pd.DataFrame, k: int = CHOSEN_K, method: str = CHOSEN_METHOD,
                    seed: int = SEED) -> Pipeline:
    """Fit the chosen model (scaler + algorithm) on the zone profiles."""
    return make_model(k, method, seed).fit(feature_matrix(profiles))


def clustering_scores(features_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """Three internal criteria for one clustering (features must already be standardised)."""
    return {"silhouette": silhouette_score(features_scaled, labels),
            "davies_bouldin": davies_bouldin_score(features_scaled, labels),
            "calinski_harabasz": calinski_harabasz_score(features_scaled, labels)}


def elbow_k(ks: list, inertias: list) -> int:
    """The k farthest from the straight line joining the first and last point of the (rescaled) inertia curve."""
    x = (np.asarray(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.asarray(inertias) - inertias[-1]) / (inertias[0] - inertias[-1])
    distance_to_line = np.abs(x + y - 1) / np.sqrt(2)     # the line goes from (0, 1) to (1, 0)
    return int(ks[int(np.argmax(distance_to_line))])


def null_dataset(features: np.ndarray, kind: str, seed: int) -> np.ndarray:
    """A dataset of the same shape that has no cluster structure by construction.

    'shuffled': every column is shuffled on its own, so the link between hours of the same zone is lost.
    'gaussian': one multivariate normal blob with the same mean and covariance as the real data.
    """
    rng = np.random.default_rng(seed)
    if kind == "shuffled":
        return np.column_stack([rng.permutation(features[:, j]) for j in range(features.shape[1])])
    if kind == "gaussian":
        return rng.multivariate_normal(features.mean(axis=0), np.cov(features, rowvar=False), size=len(features))
    raise ValueError(f"unknown null kind: {kind}")


# ---------------------------------------------------------------- association measures

def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    """Cramer's V between two categorical arrays: 0 = no association, 1 = one determines the other."""
    table = contingency_matrix(a, b)
    smaller_side = min(table.shape) - 1
    if smaller_side == 0:
        return np.nan
    chi2 = chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * smaller_side)))


def bootstrap_scores(labels: np.ndarray, proxies: pd.DataFrame, score: Callable, n_boot: int = 1000,
                     seed: int = SEED) -> pd.DataFrame:
    """Score(labels, proxy) on n_boot bootstrap resamples of zones; one column per proxy.

    The same resampled zones are used for every proxy in a row, so differences between columns are fair.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(labels), len(labels))
        rows.append({name: score(labels[idx], proxies[name].to_numpy()[idx]) for name in proxies.columns})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- describing and naming clusters

def zone_areas_km2() -> pd.Series:
    """Land area of every taxi zone in km^2 (from the TLC shapefile, projected in feet)."""
    shapes = gpd.read_file(ZONE_SHAPEFILE).dissolve(by="LocationID")
    return (shapes.geometry.area * SQ_FEET_TO_KM2).rename("area_km2")


def weekday_weekend_ratio(counts: pd.DataFrame) -> pd.Series:
    """Per zone: average pickups on a weekday divided by average pickups on a weekend day."""
    is_weekend = pd.to_datetime(counts["date"]).dt.day_of_week >= 5
    n_weekend_days = counts.loc[is_weekend, "date"].nunique()
    n_weekdays = counts.loc[~is_weekend, "date"].nunique()
    weekday_mean = counts[~is_weekend].groupby("zone_id")["pickups"].sum() / n_weekdays
    weekend_mean = counts[is_weekend].groupby("zone_id")["pickups"].sum() / n_weekend_days
    return (weekday_mean / weekend_mean).rename("weekday_weekend_ratio")


def cluster_summary(profiles: pd.DataFrame, labels: np.ndarray, zones: pd.DataFrame,
                    ratio: pd.Series) -> pd.DataFrame:
    """One row per cluster with the plain-language facts used to name and describe it.

    profiles: d.zone_profiles(...); labels: cluster per zone (same order); zones: d.load_zones();
    ratio: weekday_weekend_ratio(counts).
    """
    table = profiles.assign(cluster=np.asarray(labels))
    table = table.join(zones.set_index("zone_id")[["zone", "borough", "median_income"]]).join(ratio)
    rows = []
    for cluster, group in table.groupby("cluster"):
        weekday = group[WEEKDAY_COLUMNS].mean()          # average weekday profile of the cluster
        weekend = group[WEEKEND_COLUMNS].mean()
        busiest = group.sort_values("total_pickups", ascending=False)["zone"].head(4)
        boroughs = group["borough"].fillna("Unknown").value_counts(normalize=True)
        rows.append({
            "cluster": cluster,
            "n_zones": len(group),
            "pickups_millions": group["total_pickups"].sum() / 1e6,
            "busiest_zones": ", ".join(busiest.fillna("Unknown location")),
            "weekday_peak_hour": int(np.argmax(weekday.to_numpy())),
            "weekend_peak_hour": int(np.argmax(weekend.to_numpy())),
            "weekday_morning_share": weekday[[f"wd_{h:02d}" for h in MORNING_HOURS]].sum(),
            "weekend_night_share": weekend[[f"we_{h:02d}" for h in NIGHT_HOURS]].sum(),
            "weekday_weekend_ratio": group["weekday_weekend_ratio"].median(),
            "main_borough": boroughs.index[0],
            "main_borough_share": boroughs.iloc[0],
            "median_income": group["median_income"].median(),
            "zones_with_income": int(group["median_income"].notna().sum()),
        })
    return pd.DataFrame(rows).set_index("cluster")


def behaviour_name(row: pd.Series) -> str:
    """Name one cluster from its average hourly shape, using two readable rules."""
    if row["weekend_night_share"] >= NIGHTLIFE_MIN_SHARE:
        return "Nightlife"
    if row["weekday_peak_hour"] <= MORNING_PEAK_LAST_HOUR:
        return "Morning commuter"
    return "All-day hub"


def name_clusters(summary: pd.DataFrame) -> dict:
    """{cluster id: name}. If two clusters get the same name, the main borough is added to tell them apart."""
    names = summary.apply(behaviour_name, axis=1)
    with_borough = names + " (" + summary["main_borough"] + ")"
    return names.where(~names.duplicated(keep=False), with_borough).to_dict()
