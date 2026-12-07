"""Stage 4 helpers: drift measures (PSI and the KS test) and the "new bus lane" simulation.

The notebook notebooks/04_mlops_drift.ipynb explains how these are used. This module only needs numpy, pandas
and scipy, so the tests can import it without the heavy packages of Stage 1.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

WEEKDAY_COLUMNS = [f"wd_{h:02d}" for h in range(24)]
WEEKEND_COLUMNS = [f"we_{h:02d}" for h in range(24)]
PROFILE_COLUMNS = WEEKDAY_COLUMNS + WEEKEND_COLUMNS   # same order as hidden_districts.data.PROFILE_COLUMNS

N_BINS = 10             # PSI compares the share of zones in 10 bins (the deciles of the reference sample)
MIN_SHARE = 1e-4        # an empty bin counts as 0.01 %, otherwise log(0) would be minus infinity
PSI_WARNING = 0.10      # usual rule of thumb: PSI < 0.10 no real change,
PSI_ALERT = 0.25        # 0.10 - 0.25 moderate change (look at it), > 0.25 large change (act)
KS_ALPHA = 0.05         # significance level of the two-sample Kolmogorov-Smirnov test

BUS_LANE_HOURS = [7, 8, 9, 16, 17, 18, 19]    # weekday rush hours: 07:00-09:59 and 16:00-19:59
BUS_LANE_REDUCTION = 0.30                      # the bus lane takes 30 % of the taxi pickups in those hours


# ---------------------------------------------------------------- Population Stability Index

def psi_from_shares(reference_share: np.ndarray, current_share: np.ndarray) -> float:
    """PSI = sum over bins of (current - reference) * ln(current / reference).

    Both inputs are shares that sum to 1. Every term is >= 0, so PSI = 0 only if the two distributions are equal.
    """
    reference_share = np.clip(np.asarray(reference_share, dtype=float), MIN_SHARE, None)
    current_share = np.clip(np.asarray(current_share, dtype=float), MIN_SHARE, None)
    return float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))


def bin_edges(reference: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """The inner cut points between bins: the 10%, 20%, ..., 90% quantiles of the reference sample.

    Values below the first cut go to the first bin and values above the last cut go to the last bin, so a new
    value can never fall outside the bins.
    """
    inner_quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    return np.unique(np.quantile(np.asarray(reference, dtype=float), inner_quantiles))


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of the values that falls into each bin defined by `edges` (len(edges) + 1 bins)."""
    bin_index = np.searchsorted(edges, np.asarray(values, dtype=float), side="right")
    return np.bincount(bin_index, minlength=len(edges) + 1) / len(bin_index)


def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = N_BINS) -> float:
    """PSI of one numeric feature: bins come from the reference sample, then both samples are counted in them."""
    edges = bin_edges(reference, n_bins)
    return psi_from_shares(bin_shares(reference, edges), bin_shares(current, edges))


def category_shares(labels: np.ndarray, categories: list) -> np.ndarray:
    """Share of each category in `labels`, in the order of `categories` (a missing category gets 0)."""
    labels = np.asarray(labels)
    return np.array([np.mean(labels == category) for category in categories])


def psi_categorical(reference_labels: np.ndarray, current_labels: np.ndarray, categories: list) -> float:
    """PSI of a categorical variable, here the predicted mobility type: each category is one bin."""
    return psi_from_shares(category_shares(reference_labels, categories), category_shares(current_labels, categories))


def alert_level(psi_value: float) -> str:
    """'ok' below 0.10, 'warning' from 0.10 to 0.25, 'alert' above 0.25."""
    if psi_value > PSI_ALERT:
        return "alert"
    if psi_value > PSI_WARNING:
        return "warning"
    return "ok"


# ---------------------------------------------------------------- per-feature report

def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list = PROFILE_COLUMNS) -> pd.DataFrame:
    """One row per feature: PSI, its alert level, and the two-sample KS test (statistic and p-value).

    reference: the training profiles (one row per zone); current: the new profiles of the same kind.
    The KS p-value is the asymptotic one: accurate for samples of 100+ zones, while the exact method fails
    (with a warning) when the two samples are almost identical.
    """
    rows = []
    for column in columns:
        value = psi(reference[column], current[column])
        ks = ks_2samp(reference[column], current[column], method="asymp")
        rows.append({"feature": column, "psi": value, "level": alert_level(value),
                     "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue)})
    return pd.DataFrame(rows).set_index("feature")


def zone_psi(reference: pd.DataFrame, current: pd.DataFrame, columns: list = WEEKDAY_COLUMNS) -> pd.Series:
    """Per zone: PSI between its own reference and current hourly shares (each hour is one bin).

    A zone's 24 weekday shares already form a distribution (they sum to 1), so no binning is needed.
    Unlike feature_drift, every zone is compared with itself, so a change in a few zones is not diluted
    by the many zones that did not change.
    """
    values = [psi_from_shares(reference.loc[zone, columns], current.loc[zone, columns]) for zone in reference.index]
    return pd.Series(values, index=reference.index, name="zone_psi")


# ---------------------------------------------------------------- building profiles and simulating drift

def hourly_count_table(counts: pd.DataFrame, zone_ids: np.ndarray) -> pd.DataFrame:
    """One row per zone: its total pickups in each weekday hour (wd_00..wd_23) and weekend hour (we_00..we_23).

    These 48 counts are exactly what the API's /predict endpoint receives for one zone.
    """
    is_weekend = pd.to_datetime(counts["date"]).dt.day_of_week >= 5
    column = np.where(is_weekend, "we_", "wd_") + counts["hour"].astype(int).map("{:02d}".format)
    table = counts.assign(column=column).pivot_table(index="zone_id", columns="column", values="pickups",
                                                     aggfunc="sum", fill_value=0)
    return table.reindex(index=zone_ids, columns=PROFILE_COLUMNS, fill_value=0).astype(float)


def to_shares(count_table: pd.DataFrame) -> pd.DataFrame:
    """Turn counts into shares: each zone's weekday half and weekend half are divided by their own total.

    This is the same normalisation as hidden_districts.data.zone_profiles and the API.
    """
    weekday = count_table[WEEKDAY_COLUMNS]
    weekend = count_table[WEEKEND_COLUMNS]
    return pd.concat([weekday.div(weekday.sum(axis=1), axis=0), weekend.div(weekend.sum(axis=1), axis=0)], axis=1)


def simulate_bus_lane(count_table: pd.DataFrame, corridor_zone_ids: list, reduction: float = BUS_LANE_REDUCTION,
                      hours: list = BUS_LANE_HOURS) -> pd.DataFrame:
    """A new table in which the corridor zones lose `reduction` of their weekday pickups in the given hours.

    Weekends and all other zones are unchanged. The input table is not modified.
    """
    new_table = count_table.copy()
    rush_columns = [f"wd_{h:02d}" for h in hours]
    on_corridor = new_table.index.isin(corridor_zone_ids)
    new_table.loc[on_corridor, rush_columns] = new_table.loc[on_corridor, rush_columns] * (1 - reduction)
    return new_table


def resample_days(counts: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A 'new year' of counts with no real change: the dates are drawn with replacement (bootstrap of days).

    A date drawn twice counts twice, a date not drawn counts zero. This copies the day-to-day randomness of real
    data, so it shows how much PSI moves when nothing has changed.
    """
    rng = np.random.default_rng(seed)
    dates = np.sort(counts["date"].unique())
    draws = rng.integers(0, len(dates), size=len(dates))
    times_drawn = pd.Series(np.bincount(draws, minlength=len(dates)), index=dates)
    return counts.assign(pickups=counts["pickups"] * counts["date"].map(times_drawn).to_numpy())
