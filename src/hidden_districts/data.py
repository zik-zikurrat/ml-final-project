"""Loading the processed data and building the feature tables every stage uses."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
SEED = 42
MIN_TRIPS_PER_YEAR = 5000      # zones with fewer pickups have profiles that are mostly noise


def load_counts():
    """Pickups per zone, date and hour (2024, yellow + green taxi)."""
    return pd.read_parquet(PROCESSED / "zone_hour_counts.parquet")


def load_zones():
    """Zone id, borough, name, population and median household income (ACS 2020-2024)."""
    return pd.read_csv(PROCESSED / "zones.csv")


def load_weather():
    """Daily snowfall, precipitation, mean temperature and federal-holiday flag."""
    return pd.read_csv(PROCESSED / "weather_daily.csv", parse_dates=["date"])


def active_zones(counts=None, min_trips=MIN_TRIPS_PER_YEAR):
    counts = load_counts() if counts is None else counts
    totals = counts.groupby("zone_id")["pickups"].sum()
    return totals[totals >= min_trips].index.to_numpy()


def zone_profiles(counts=None, min_trips=MIN_TRIPS_PER_YEAR):
    """One row per zone: share of the zone's pickups in each hour, separately for weekdays and weekends.

    48 columns: wd_00..wd_23 (weekday) and we_00..we_23 (weekend). Each half sums to 1, so the profile
    describes *when* people travel from the zone, not *how many* (volume is kept in `total_pickups`).
    """
    counts = load_counts() if counts is None else counts
    counts = counts[counts["zone_id"].isin(active_zones(counts, min_trips))].copy()
    counts["part"] = np.where(pd.to_datetime(counts["date"]).dt.dayofweek >= 5, "we", "wd")
    table = counts.pivot_table(index="zone_id", columns=["part", "hour"], values="pickups",
                               aggfunc="sum", fill_value=0)
    profiles = {}
    for part in ("wd", "we"):
        block = table[part].reindex(columns=range(24), fill_value=0)
        block = block.div(block.sum(axis=1), axis=0)
        block.columns = [f"{part}_{h:02d}" for h in range(24)]
        profiles[part] = block
    out = pd.concat([profiles["wd"], profiles["we"]], axis=1)
    out["total_pickups"] = counts.groupby("zone_id")["pickups"].sum()
    return out


PROFILE_COLUMNS = [f"wd_{h:02d}" for h in range(24)] + [f"we_{h:02d}" for h in range(24)]


def daily_curves(counts=None, min_trips=MIN_TRIPS_PER_YEAR):
    """One row per (zone, date): the 24 hourly pickup counts of that day, plus day labels."""
    counts = load_counts() if counts is None else counts
    counts = counts[counts["zone_id"].isin(active_zones(counts, min_trips))]
    wide = counts.pivot_table(index=["zone_id", "date"], columns="hour", values="pickups",
                              aggfunc="sum", fill_value=0).reindex(columns=range(24), fill_value=0)
    wide.columns = [f"h_{h:02d}" for h in range(24)]
    wide = wide.reset_index()
    weather = load_weather()
    wide = wide.merge(weather, on="date", how="left")
    wide["weekend"] = (pd.to_datetime(wide["date"]).dt.dayofweek >= 5).astype(int)
    wide["snow_day"] = (wide["snow_cm"] >= 1.0).astype(int)
    return wide


HOUR_COLUMNS = [f"h_{h:02d}" for h in range(24)]
