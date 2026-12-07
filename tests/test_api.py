"""Tests of the FastAPI service: health, valid predictions, input validation (422) and determinism."""
import json

import pandas as pd
import pytest

from app.schemas import EXAMPLE_PROFILE
from hidden_districts import drift

EAST_VILLAGE = 79            # a typical Nightlife zone in Stage 1
CROWN_HEIGHTS_NORTH = 61     # a typical Morning commuter zone (the example profile in app/schemas.py)
ONES = [1.0] * 24


def profile_request(zone_counts: pd.DataFrame, zone_id: int) -> dict:
    """The JSON body that /predict expects for one zone: its 24 weekday and 24 weekend counts."""
    row = zone_counts.loc[zone_id]
    return {"weekday": row[drift.WEEKDAY_COLUMNS].tolist(), "weekend": row[drift.WEEKEND_COLUMNS].tolist()}


def test_health_is_ok_and_reports_the_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "1.0.0"
    assert body["mobility_types"] == ["Nightlife", "All-day hub", "Morning commuter"]


def test_predict_returns_type_name_and_a_distance_per_type(client):
    response = client.post("/predict", json=EXAMPLE_PROFILE)

    assert response.status_code == 200
    body = response.json()
    assert body["mobility_type_id"] == 2
    assert body["mobility_type"] == "Morning commuter"
    assert set(body["distances"]) == {"Nightlife", "All-day hub", "Morning commuter"}
    assert min(body["distances"], key=body["distances"].get) == body["mobility_type"]   # nearest centre wins
    assert body["unusual_profile"] is False


@pytest.mark.parametrize("length", [0, 23, 25])
def test_predict_rejects_a_list_that_is_not_24_long(client, length):
    response = client.post("/predict", json={"weekday": [1.0] * length, "weekend": ONES})

    assert response.status_code == 422


def test_predict_rejects_a_negative_count(client):
    response = client.post("/predict", json={"weekday": [-5.0] + [1.0] * 23, "weekend": ONES})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "weekday", 0]


@pytest.mark.parametrize("zero_part", ["weekday", "weekend"])
def test_predict_rejects_all_zeros(client, zero_part):
    body = {"weekday": ONES, "weekend": ONES, zero_part: [0.0] * 24}

    response = client.post("/predict", json=body)

    assert response.status_code == 422
    assert "zero" in response.json()["detail"][0]["msg"]


@pytest.mark.parametrize("bad_body", [
    {"weekday": ONES},                                  # weekend list missing
    {"weekday": ["many"] + [1.0] * 23, "weekend": ONES},  # not a number
])
def test_predict_rejects_missing_or_non_numeric_input(client, bad_body):
    assert client.post("/predict", json=bad_body).status_code == 422


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity"])
def test_predict_rejects_nan_and_infinity_with_422_not_500(client, bad_value):
    raw_json = '{"weekday": [' + bad_value + ", 1" * 23 + '], "weekend": ' + json.dumps(ONES) + "}"

    response = client.post("/predict", content=raw_json, headers={"content-type": "application/json"})

    assert response.status_code == 422


def test_unusual_profile_is_flagged(client):
    only_4am = [0.0] * 4 + [100.0] + [0.0] * 19       # every pickup at 04:00: no training zone looks like this

    body = client.post("/predict", json={"weekday": only_4am, "weekend": only_4am}).json()

    assert body["unusual_profile"] is True


def test_only_the_shape_matters_not_the_volume(client):
    ten_times = {part: [10 * value for value in values] for part, values in EXAMPLE_PROFILE.items()}

    original = client.post("/predict", json=EXAMPLE_PROFILE).json()
    scaled = client.post("/predict", json=ten_times).json()

    assert scaled == original


def test_known_zone_gets_the_same_answer_every_time(client, zone_counts):
    request = profile_request(zone_counts, EAST_VILLAGE)

    answers = [client.post("/predict", json=request).json() for _ in range(3)]

    assert answers[0]["mobility_type"] == "Nightlife"
    assert answers[0] == answers[1] == answers[2]


def test_api_reproduces_stage1_types_for_all_138_zones(client, zone_counts, stage1_labels):
    predicted = {zone_id: client.post("/predict", json=profile_request(zone_counts, zone_id)).json()["mobility_type"]
                 for zone_id in stage1_labels.index}

    assert predicted == stage1_labels["cluster_name"].to_dict()
    assert predicted[CROWN_HEIGHTS_NORTH] == "Morning commuter"
