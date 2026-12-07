"""Tests of the drift toolkit in src/hidden_districts/drift.py."""
import numpy as np
import pandas as pd
import pytest

from hidden_districts import data as d
from hidden_districts import drift

SEED = 42


@pytest.fixture
def sample() -> np.ndarray:
    return np.random.default_rng(SEED).normal(loc=0.0, scale=1.0, size=1000)


def test_psi_of_identical_data_is_zero(sample):
    assert drift.psi(sample, sample.copy()) == pytest.approx(0.0, abs=1e-12)


def test_psi_of_a_second_sample_from_the_same_distribution_is_small(sample):
    other = np.random.default_rng(SEED + 1).normal(loc=0.0, scale=1.0, size=1000)

    assert drift.psi(sample, other) < drift.PSI_WARNING


def test_psi_of_shifted_data_is_above_the_alert_threshold(sample):
    shifted = sample + 1.0                     # every value moves by one standard deviation

    assert drift.psi(sample, shifted) > drift.PSI_ALERT


def test_psi_of_categories():
    reference = np.array([0] * 18 + [1] * 78 + [2] * 42)       # the training type sizes
    same = reference.copy()
    many_moved = np.array([0] * 18 + [1] * 38 + [2] * 82)     # 40 hub zones became commuter zones

    assert drift.psi_categorical(reference, same, [0, 1, 2]) == pytest.approx(0.0, abs=1e-12)
    assert drift.psi_categorical(reference, many_moved, [0, 1, 2]) > drift.PSI_ALERT


@pytest.mark.parametrize(("value", "level"), [(0.0, "ok"), (0.10, "ok"), (0.11, "warning"),
                                              (0.25, "warning"), (0.26, "alert")])
def test_alert_levels(value, level):
    assert drift.alert_level(value) == level


def test_feature_report_has_psi_and_ks_for_every_feature(sample):
    reference = pd.DataFrame({"a": sample, "b": sample[::-1]})
    current = pd.DataFrame({"a": sample, "b": sample[::-1] + 1.0})   # only b changes

    report = drift.feature_drift(reference, current, columns=["a", "b"])

    assert list(report.index) == ["a", "b"]
    assert report.loc["a", "psi"] == pytest.approx(0.0, abs=1e-12)
    assert report.loc["a", "ks_p_value"] == pytest.approx(1.0)
    assert report.loc["b", "level"] == "alert"
    assert report.loc["b", "ks_p_value"] < drift.KS_ALPHA


def test_bus_lane_only_changes_weekday_rush_hours_of_corridor_zones():
    table = pd.DataFrame(100.0, index=[1, 2], columns=drift.PROFILE_COLUMNS)

    new_table = drift.simulate_bus_lane(table, corridor_zone_ids=[1], reduction=0.30)

    rush = [f"wd_{h:02d}" for h in drift.BUS_LANE_HOURS]
    other = [column for column in drift.PROFILE_COLUMNS if column not in rush]
    assert (new_table.loc[1, rush] == 70.0).all()
    assert (new_table.loc[1, other] == 100.0).all()
    assert (new_table.loc[2] == 100.0).all()
    assert (table == 100.0).all().all()           # the input table is not modified


def test_zone_psi_is_zero_for_unchanged_zones_and_positive_for_the_corridor():
    rng = np.random.default_rng(SEED)
    table = pd.DataFrame(rng.integers(50, 500, size=(3, 48)).astype(float), index=[10, 20, 30],
                         columns=drift.PROFILE_COLUMNS)
    reference = drift.to_shares(table)

    current = drift.to_shares(drift.simulate_bus_lane(table, corridor_zone_ids=[20]))
    values = drift.zone_psi(reference, current)

    assert values[10] == pytest.approx(0.0, abs=1e-12)
    assert values[30] == pytest.approx(0.0, abs=1e-12)
    assert values[20] > 0.005


def test_shares_sum_to_one_per_half():
    rng = np.random.default_rng(SEED)
    table = pd.DataFrame(rng.integers(1, 50, size=(5, 48)), columns=drift.PROFILE_COLUMNS)

    shares = drift.to_shares(table)

    assert np.allclose(shares[drift.WEEKDAY_COLUMNS].sum(axis=1), 1.0)
    assert np.allclose(shares[drift.WEEKEND_COLUMNS].sum(axis=1), 1.0)


def test_count_table_gives_the_training_features():
    """Counts -> shares (what the API does) must give exactly the Stage 1 training profiles."""
    counts = d.load_counts()
    profiles = d.zone_profiles(counts)

    shares = drift.to_shares(drift.hourly_count_table(counts, profiles.index))

    assert drift.PROFILE_COLUMNS == d.PROFILE_COLUMNS
    assert np.allclose(shares.to_numpy(), profiles[d.PROFILE_COLUMNS].to_numpy())


def test_resampled_days_keep_the_same_rows_and_are_reproducible():
    counts = d.load_counts()

    first = drift.resample_days(counts, seed=0)
    again = drift.resample_days(counts, seed=0)

    assert len(first) == len(counts)
    assert first["pickups"].equals(again["pickups"])
    assert not first["pickups"].equals(counts["pickups"])
