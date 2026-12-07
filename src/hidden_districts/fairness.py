"""Stage 3 helpers: the hourly demand table, the demand model, per-zone errors and fairness statistics.

The notebook notebooks/03_fairness.ipynb explains every choice made here.
"""
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hidden_districts import data as d

SEED = 42
MIN_TRIPS = 1000                          # zones with at least 1,000 pickups in 2024 (218 zones)
TEST_START = pd.Timestamp("2024-11-01")   # train: January-October, test: November-December
LAG_DAYS = 7                              # "same hour last week" is known when we forecast one week ahead
NOT_CLUSTERED = 3                         # mobility-type code for zones too small for Stage 1 (< 5,000 trips)
MOBILITY_NAMES = {0: "Nightlife", 1: "All-day hub", 2: "Morning commuter", NOT_CLUSTERED: "Not clustered"}
FEATURES = ["hour", "day_of_week", "holiday", "snow_cm", "zone_mean", "lag_7d", "mobility_type"]
MAX_ITER = 300                            # boosting rounds (early stopping usually stops sooner)
LEARNING_RATE = 0.1


# ---------------------------------------------------------------- the hourly table

def hourly_table(counts: pd.DataFrame, zone_ids: np.ndarray) -> pd.DataFrame:
    """One row for every (zone, date, hour) of 2024: pickups (0 when there was no trip), weather and calendar.

    The raw counts only list hours with at least one pickup, so the missing hours are added as zeros.
    """
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    grid = pd.MultiIndex.from_product([sorted(zone_ids), dates, range(24)], names=["zone_id", "date", "hour"])
    table = grid.to_frame(index=False)
    table = table.merge(counts[counts["zone_id"].isin(zone_ids)], on=["zone_id", "date", "hour"], how="left")
    table["pickups"] = table["pickups"].fillna(0).astype(int)
    table = table.merge(d.load_weather()[["date", "snow_cm", "holiday"]], on="date", how="left")
    table["day_of_week"] = table["date"].dt.day_of_week          # 0 = Monday ... 6 = Sunday
    table["is_test"] = table["date"] >= TEST_START
    return table


def add_lag(table: pd.DataFrame) -> pd.DataFrame:
    """Add lag_7d = the zone's pickups at the same hour 7 days earlier (missing for the first week of January)."""
    table = table.sort_values(["zone_id", "date", "hour"]).reset_index(drop=True)
    rows_per_week = LAG_DAYS * 24     # the grid is complete, so 168 rows back = same hour one week earlier
    lag = table.groupby("zone_id")["pickups"].shift(rows_per_week)
    return table.assign(lag_7d=lag)


def add_zone_means(table: pd.DataFrame) -> pd.DataFrame:
    """Add zone_mean = the zone's average pickups for that day of week and hour, from the TRAINING months only."""
    train = table[~table["is_test"]]
    means = train.groupby(["zone_id", "day_of_week", "hour"])["pickups"].mean().rename("zone_mean")
    return table.merge(means.reset_index(), on=["zone_id", "day_of_week", "hour"], how="left")


def add_mobility_type(table: pd.DataFrame, zone_clusters: pd.DataFrame) -> pd.DataFrame:
    """Add the Stage 1 mobility type (0, 1, 2); zones that Stage 1 did not cluster get NOT_CLUSTERED (3)."""
    types = zone_clusters.set_index("zone_id")["cluster"]
    mobility = table["zone_id"].map(types).fillna(NOT_CLUSTERED).astype(int)
    return table.assign(mobility_type=mobility)


# ---------------------------------------------------------------- the demand model

def make_model(seed: int = SEED) -> HistGradientBoostingRegressor:
    """Gradient-boosted trees with a Poisson loss (the right loss for counts: predictions are never negative).

    The seed changes the 10% of training rows held out for early stopping and the rows used to build the bins.
    """
    return HistGradientBoostingRegressor(loss="poisson", max_iter=MAX_ITER, learning_rate=LEARNING_RATE,
                                         categorical_features=["mobility_type"], early_stopping=True,
                                         random_state=seed)


def fit_and_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int = SEED,
                    weights: np.ndarray | None = None) -> np.ndarray:
    """Fit a fresh model on the training rows (optionally weighted) and return its predictions for the test rows."""
    model = make_model(seed)
    model.fit(train[FEATURES], train["pickups"], sample_weight=weights)
    return model.predict(test[FEATURES])


def zone_weights(train: pd.DataFrame, upweighted_zones: pd.Index, weight: float) -> np.ndarray:
    """Sample weights for the mitigation: rows of the chosen zones count `weight` times, all other rows once."""
    return np.where(train["zone_id"].isin(upweighted_zones), float(weight), 1.0)


# ---------------------------------------------------------------- errors

def zone_errors(test: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    """Per zone: test pickups, WAPE = sum|y - yhat| / sum y and bias = sum(yhat - y) / sum y.

    Bias < 0 means under-prediction: the city would send fewer cabs than people need.
    """
    errors = pd.DataFrame({"zone_id": test["zone_id"].to_numpy(), "pickups": test["pickups"].to_numpy(),
                           "error": np.asarray(prediction) - test["pickups"].to_numpy()})
    errors["abs_error"] = errors["error"].abs()
    per_zone = errors.groupby("zone_id")[["pickups", "error", "abs_error"]].sum()
    return pd.DataFrame({"test_pickups": per_zone["pickups"],
                         "wape": per_zone["abs_error"] / per_zone["pickups"],
                         "bias": per_zone["error"] / per_zone["pickups"]})


def zone_errors_by_block(test: pd.DataFrame, prediction: np.ndarray, hours_per_block: int) -> pd.DataFrame:
    """zone_errors after adding up actual and predicted pickups over blocks of hours of each day.

    hours_per_block = 1 gives the hourly errors, 3 gives 00-02, 03-05, ..., 24 gives whole days.
    """
    rows = test[["zone_id", "date", "hour", "pickups"]].assign(prediction=np.asarray(prediction))
    rows["block"] = rows["hour"] // hours_per_block
    summed = rows.groupby(["zone_id", "date", "block"], as_index=False)[["pickups", "prediction"]].sum()
    return zone_errors(summed, summed["prediction"].to_numpy())


def overall_wape(test: pd.DataFrame, prediction: np.ndarray) -> float:
    """WAPE over all test rows of all zones together (dominated by the busy zones)."""
    y = test["pickups"].to_numpy()
    return float(np.abs(np.asarray(prediction) - y).sum() / y.sum())


def overall_bias(test: pd.DataFrame, prediction: np.ndarray) -> float:
    """Signed bias over all test rows of all zones together."""
    y = test["pickups"].to_numpy()
    return float((np.asarray(prediction) - y).sum() / y.sum())


def noise_floor(test: pd.DataFrame, prediction: np.ndarray, seeds: list) -> pd.Series:
    """Per zone: the WAPE that even a perfect forecaster would get, from pure chance.

    Pickups in one hour are random (a Poisson count). If the true average of an hour were exactly our
    prediction, the actual count would still land above or below it. We draw such random counts around the
    prediction and score the prediction against them; the result is averaged over the seeds.
    """
    floors = []
    for seed in seeds:
        random_counts = np.random.default_rng(seed).poisson(np.asarray(prediction))
        floors.append(zone_errors(test.assign(pickups=random_counts), prediction)["wape"])
    return pd.concat(floors, axis=1).mean(axis=1).rename("noise_floor")


# ---------------------------------------------------------------- fairness statistics

def difference(low: np.ndarray, high: np.ndarray) -> float:
    """Mean of the low-income group minus mean of the high-income group."""
    return float(np.mean(low) - np.mean(high))


def ratio(low: np.ndarray, high: np.ndarray) -> float:
    """Mean of the low-income group divided by mean of the high-income group."""
    return float(np.mean(low) / np.mean(high))


def bootstrap_gap(low: pd.Series, high: pd.Series, statistic: Callable = difference, n_boot: int = 1000,
                  seed: int = SEED) -> dict:
    """A gap statistic between two groups of zones with a 95% bootstrap interval.

    Each resample draws zones with replacement inside each group, so both group sizes stay fixed.
    """
    rng = np.random.default_rng(seed)
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    resampled = [statistic(rng.choice(low, low.size), rng.choice(high, high.size)) for _ in range(n_boot)]
    return {"estimate": statistic(low, high), "ci_low": float(np.percentile(resampled, 2.5)),
            "ci_high": float(np.percentile(resampled, 97.5)), "n_low": int(low.size), "n_high": int(high.size)}


def bootstrap_mean(values: pd.Series, n_boot: int = 1000, seed: int = SEED) -> dict:
    """The mean of one group of zones with a 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    resampled = [rng.choice(values, values.size).mean() for _ in range(n_boot)]
    return {"mean": float(values.mean()), "ci_low": float(np.percentile(resampled, 2.5)),
            "ci_high": float(np.percentile(resampled, 97.5)), "n": int(values.size)}


# ---------------------------------------------------------------- proxies

def proxy_auc(features: pd.DataFrame, is_low_income: np.ndarray, seeds: list) -> list:
    """How well the features alone tell low-income zones from the others: cross-validated ROC AUC, one per seed.

    A logistic regression is fitted in 5 folds (each seed shuffles the folds differently).
    AUC 0.5 = the features carry no income information, 1.0 = they reveal income group perfectly.
    """
    x = pd.get_dummies(features, drop_first=True, dtype=float)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    aucs = []
    for seed in seeds:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        aucs.append(float(cross_val_score(model, x, is_low_income, cv=folds, scoring="roc_auc").mean()))
    return aucs


# ---------------------------------------------------------------- what explains the errors?

def adjusted_r2(y: pd.Series, predictors: pd.DataFrame) -> float:
    """Adjusted R^2 of a linear regression of y on the predictors (categorical columns are one-hot encoded).

    'Adjusted' subtracts the share a set of pure-noise columns of the same size would explain on average,
    so a group with more columns does not win just because it has more columns.
    """
    x = pd.get_dummies(predictors, drop_first=True, dtype=float)
    r2 = LinearRegression().fit(x, y).score(x, y)
    n, p = x.shape
    return float(1 - (1 - r2) * (n - 1) / (n - p - 1))


def variance_split(y: pd.Series, infrastructure: pd.DataFrame, people: pd.DataFrame) -> dict:
    """How much of y each block explains alone, together, uniquely, and in common (adjusted R^2)."""
    r2_infra = adjusted_r2(y, infrastructure)
    r2_people = adjusted_r2(y, people)
    r2_both = adjusted_r2(y, pd.concat([infrastructure, people], axis=1))
    return {"infrastructure_alone": r2_infra, "people_alone": r2_people, "both": r2_both,
            "infrastructure_unique": r2_both - r2_people, "people_unique": r2_both - r2_infra,
            "shared": r2_infra + r2_people - r2_both}


def bootstrap_variance_split(y: pd.Series, infrastructure: pd.DataFrame, people: pd.DataFrame,
                             n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """variance_split on n_boot resamples of zones (one row per resample)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        rows.append(variance_split(y.iloc[idx].reset_index(drop=True),
                                   infrastructure.iloc[idx].reset_index(drop=True),
                                   people.iloc[idx].reset_index(drop=True)))
    return pd.DataFrame(rows)
