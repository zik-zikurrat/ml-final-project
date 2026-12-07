"""FastAPI service: assigns a zone's hourly taxi-pickup profile to one of the three mobility types.

Start it locally from the repository root:   uvicorn app.main:app --port 8000
Then open http://localhost:8000/docs to try the endpoints.

The model file is loaded once, when the service starts. Its path can be changed with the MODEL_PATH
environment variable (used to roll back to an older model, see docs/ROLLBACK.md).
"""
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import HOURS_PER_DAY, Health, Prediction, ZoneProfile

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mobility_type_model.joblib"


def load_artifact(path: Path) -> dict:
    """The dictionary saved by scripts/train_model.py: pipeline, cluster names, feature order, reference stats."""
    return joblib.load(path)


def to_features(profile: ZoneProfile, feature_order: list[str]) -> np.ndarray:
    """Counts -> shares (each list divided by its total), arranged in the training column order. Shape (1, 48)."""
    weekday_share = np.asarray(profile.weekday, dtype=float) / sum(profile.weekday)
    weekend_share = np.asarray(profile.weekend, dtype=float) / sum(profile.weekend)
    shares = {}
    for hour in range(HOURS_PER_DAY):
        shares[f"wd_{hour:02d}"] = weekday_share[hour]
        shares[f"we_{hour:02d}"] = weekend_share[hour]
    return np.array([[shares[name] for name in feature_order]])


def predict_type(features: np.ndarray, artifact: dict) -> Prediction:
    """Nearest cluster centre in the standardised space (this is exactly what KMeans.predict does)."""
    pipeline = artifact["pipeline"]
    names = artifact["cluster_names"]
    distances = pipeline.transform(features)[0]      # scaler, then the distance to each of the 3 centres
    type_id = int(np.argmin(distances))
    return Prediction(
        mobility_type_id=type_id,
        mobility_type=names[type_id],
        distances={names[i]: round(float(distance), 4) for i, distance in enumerate(distances)},
        unusual_profile=bool(distances[type_id] > artifact["reference"]["max_distance_to_centre"]),
        model_version=artifact["model_version"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once at start-up: load the model into memory so every request can reuse it."""
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    app.state.artifact = load_artifact(model_path)
    yield


app = FastAPI(
    title="Hidden Districts: mobility type API",
    description="Assigns a zone's 24 weekday + 24 weekend hourly taxi pickups to a mobility type "
                "(Nightlife, All-day hub, Morning commuter). Trained on NYC taxi zones, 2024.",
    version="1.0.0",          # version of the API code; the model's own version is reported by GET /health
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    """HTTP 422 with the location and reason of every broken rule.

    FastAPI's default handler also echoes the bad input back; that crashes when the input is NaN or Infinity
    (Python's JSON reader accepts them, but they cannot be written back as JSON), so we leave the input out.
    """
    details = [{"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/health")
def health(request: Request) -> Health:
    """Liveness check: the service is up and a model is loaded."""
    artifact = request.app.state.artifact
    return Health(status="ok", model_version=artifact["model_version"],
                  mobility_types=list(artifact["cluster_names"].values()))


@app.post("/predict")
def predict(profile: ZoneProfile, request: Request) -> Prediction:
    """Mobility type of one zone from its hourly pickup counts (validated by ZoneProfile)."""
    artifact = request.app.state.artifact
    features = to_features(profile, artifact["feature_order"])
    return predict_type(features, artifact)
