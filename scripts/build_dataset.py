"""Download public data and build the processed datasets used by every notebook.

Sources (all public):
- NYC TLC Trip Record Data, yellow and green taxi, 2024 (pickup time and pickup zone only)
- NYC TLC taxi zone shapefile and lookup table
- US Census ACS 2020-2024 5-year: median household income (B19013) and population (B01003)
  by census tract, with 2023 TIGER tract boundaries, via the Census Reporter API
- Open-Meteo historical weather archive: daily snowfall, precipitation and temperature in Manhattan

Outputs in data/processed/:
- zone_hour_counts.parquet : pickups per zone, date and hour
- zones.csv                : zone id, borough, name, population, median household income
- weather_daily.csv        : daily weather and holiday flag

Run: python scripts/build_dataset.py   (about 10 minutes, downloads about 650 MB once)
"""
import io
import json
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
RAW, EXT, OUT = ROOT / "data/raw", ROOT / "data/external", ROOT / "data/processed"
for d in (RAW, EXT, OUT):
    d.mkdir(parents=True, exist_ok=True)

TLC = "https://d37ci6vzurychx.cloudfront.net"
YEAR = 2024
HEADERS = {"User-Agent": "hidden-districts-ml-course-project/0.1 (student research, non-commercial)"}
NYC_COUNTIES = ["36005", "36047", "36061", "36081", "36085"]   # Bronx, Brooklyn, Manhattan, Queens, Staten Island


def download(url, path):
    if path.exists():
        return path
    print("downloading", url)
    with requests.get(url, stream=True, headers=HEADERS, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


def fetch_json(url, cache_path, tries=5):
    # Census Reporter sometimes answers with an error under load: retry, and keep a local copy
    import time
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    for attempt in range(tries):
        data = requests.get(url, headers=HEADERS, timeout=120).json()
        if "error" not in data and ("features" in data or "data" in data):
            cache_path.write_text(json.dumps(data))
            return data
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {str(data)[:200]}")


def build_trip_counts():
    frames = []
    for color, time_col in [("yellow", "tpep_pickup_datetime"), ("green", "lpep_pickup_datetime")]:
        for month in range(1, 13):
            name = f"{color}_tripdata_{YEAR}-{month:02d}.parquet"
            path = download(f"{TLC}/trip-data/{name}", RAW / name)
            df = pd.read_parquet(path, columns=[time_col, "PULocationID"])
            df = df[(df[time_col].dt.year == YEAR) & (df[time_col].dt.month == month)]
            counts = (df.assign(date=df[time_col].dt.date, hour=df[time_col].dt.hour)
                        .groupby(["PULocationID", "date", "hour"]).size().rename("pickups").reset_index())
            frames.append(counts)
            print(f"  {name}: {len(df):,} trips")
    counts = pd.concat(frames).groupby(["PULocationID", "date", "hour"], as_index=False)["pickups"].sum()
    counts = counts.rename(columns={"PULocationID": "zone_id"})
    counts["date"] = pd.to_datetime(counts["date"])
    counts.to_parquet(OUT / "zone_hour_counts.parquet", index=False)
    print("zone_hour_counts:", counts.shape)


def build_zone_income():
    zip_path = download(f"{TLC}/misc/taxi_zones.zip", EXT / "taxi_zones.zip")
    lookup = pd.read_csv(download(f"{TLC}/misc/taxi_zone_lookup.csv", EXT / "taxi_zone_lookup.csv"))
    zdir = EXT / "taxi_zones"
    if not zdir.exists():
        zipfile.ZipFile(zip_path).extractall(zdir)
    shp = next(zdir.rglob("*.shp"))
    zones = gpd.read_file(shp).to_crs(4326)[["LocationID", "geometry"]].rename(columns={"LocationID": "zone_id"})
    zones = zones.dissolve(by="zone_id").reset_index()           # a few zones have several polygons

    tracts, values = [], {}
    for county in NYC_COUNTIES:
        geo = fetch_json(f"https://api.censusreporter.org/1.0/geo/show/tiger2023?geo_ids=140|05000US{county}",
                         EXT / f"tracts_{county}.geojson")
        tracts.append(gpd.GeoDataFrame.from_features(geo["features"], crs=4326))
        data = fetch_json("https://api.censusreporter.org/1.0/data/show/latest?table_ids=B19013,B01003"
                          f"&geo_ids=140|05000US{county}", EXT / f"acs_{county}.json")
        for geoid, tables in data["data"].items():
            values[geoid] = {"income": tables["B19013"]["estimate"]["B19013001"],
                             "population": tables["B01003"]["estimate"]["B01003001"]}
    tracts = pd.concat(tracts, ignore_index=True)
    tracts["income"] = tracts["geoid"].map(lambda g: values.get(g, {}).get("income"))
    tracts["population"] = tracts["geoid"].map(lambda g: values.get(g, {}).get("population"))
    tracts = tracts.dropna(subset=["income", "population"])
    tracts = tracts[tracts["population"] > 0]

    # Each tract's centre is assigned to the taxi zone it falls in; zone income is the population-weighted
    # mean of its tracts' median household incomes (an approximation, stated in the report).
    centres = tracts.copy()
    centres["geometry"] = tracts.to_crs(2263).representative_point().to_crs(4326)
    joined = gpd.sjoin(centres, zones, predicate="within")
    agg = joined.groupby("zone_id").apply(
        lambda g: pd.Series({"population": g["population"].sum(),
                             "median_income": (g["income"] * g["population"]).sum() / g["population"].sum(),
                             "n_tracts": len(g)}), include_groups=False).reset_index()
    out = lookup.rename(columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone",
                                 "service_zone": "service_zone"}).merge(agg, on="zone_id", how="left")
    out.to_csv(OUT / "zones.csv", index=False)
    print("zones:", out.shape, "with income:", out["median_income"].notna().sum())


def build_weather():
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.78&longitude=-73.97"
           f"&start_date={YEAR}-01-01&end_date={YEAR}-12-31"
           "&daily=snowfall_sum,precipitation_sum,temperature_2m_mean&timezone=America%2FNew_York")
    daily = requests.get(url, headers=HEADERS, timeout=120).json()["daily"]
    w = pd.DataFrame(daily).rename(columns={"time": "date", "snowfall_sum": "snow_cm",
                                            "precipitation_sum": "precip_mm", "temperature_2m_mean": "temp_c"})
    w["date"] = pd.to_datetime(w["date"])
    holidays = USFederalHolidayCalendar().holidays(f"{YEAR}-01-01", f"{YEAR}-12-31")
    w["holiday"] = w["date"].isin(holidays).astype(int)
    w.to_csv(OUT / "weather_daily.csv", index=False)
    print("weather:", w.shape, "snow days:", (w["snow_cm"] > 0).sum(), "holidays:", w["holiday"].sum())


if __name__ == "__main__":
    build_zone_income()
    build_weather()
    build_trip_counts()
