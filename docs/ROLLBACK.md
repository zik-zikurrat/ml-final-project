## Rollback plan for the mobility-type API

A **rollback** returns the service to the previous working version when a *release* is bad: the new image or model
breaks the service or gives clearly wrong answers. Drift in the city (the drift alarms in
`notebooks/04_mlops_drift.ipynb`) is **not** a reason to roll back. An older model was trained on even older data, so
drift is handled by retraining and releasing a new version (see the alert policy in Section 8 of that notebook).

### 1. What is versioned

Every release has **one version number** (`MODEL_VERSION` in `scripts/train_model.py`, now `1.0.0`). The same number
appears in four places:

| Artifact | Where it lives | How to recognise it |
|---|---|---|
| Model file | `models/mobility_type_model.joblib`, committed to git; the release commit is tagged `model-v1.0.0` | `model_version` inside the file, also returned by `GET /health`; `training.data_fingerprint` (hash of the training matrix) and `training.mlflow_run_id` |
| MLflow run | local store `./mlruns`, experiment `hidden-districts` | run name `kmeans-k3-v1.0.0`; tags `model_version`, `data_fingerprint`, `sklearn_version`; parameters, metrics, and the model file under `artifacts/model/` |
| Docker image | `hidden-districts-api:1.0.0` (CI also builds `hidden-districts-api:<git sha>`) | `GET /health` shows the version of the model inside |
| Code | git tag `model-v1.0.0` | the tag points at the commit the image was built from |

Rules:

* A version number is **never reused** and an image tag is never overwritten. A fixed release gets a new number
  (`1.0.1`).
* The previous image is **kept** on the server (do not `docker image prune` it) until the new version has run cleanly
  for at least one week.
* `mlruns/` is git-ignored because it is a local folder. In a real deployment it would live on a shared disk or an
  MLflow server. The git tag remains the permanent copy of the model file.
* A pickled scikit-learn model only loads safely with the scikit-learn version that saved it. `requirements-api.txt`
  pins `scikit-learn==1.9.1` (and the training versions of numpy and scipy). A model may only be served by an image
  whose scikit-learn matches the MLflow tag `sklearn_version` of the model's run.

### 2. Releasing a version (what makes a rollback possible)

1. Bump `MODEL_VERSION` and run `python scripts/train_model.py`. It refuses to save a model if two fits differ, and
   (for version 1.x) if the labels differ from the Stage 1 labels in `data/processed/zone_clusters.csv`. A model
   trained on new data replaces that check with a review of the new types (notebook Section 7).
2. CI must be green: `ruff check .`, `pytest`, `docker build`.
3. `docker build -t hidden-districts-api:<version> .`, start it, and check that `GET /health` shows the new version
   and that `POST /predict` with the example profile (Crown Heights North) returns *Morning commuter*.
4. `git tag model-v<version>` and note the MLflow run id next to the version in the release notes.
5. Replace the running container (see 5.A) and keep the previous image.

### 3. When to roll back

| Trigger | Threshold | Seen by |
|---|---|---|
| Health check fails | 3 failed checks in a row (the image's `HEALTHCHECK` runs every 30 s) | Docker / monitoring |
| Service does not start | the container exits at start-up, e.g. the model file is missing or cannot be unpickled (rehearsed: a wrong `MODEL_PATH` stops the container with `Application startup failed`) | Docker |
| Server errors | more than 1% of requests answer HTTP 5xx over 15 minutes (a bad request is a 422, not a 5xx) | API logs |
| Wrong answers on known zones | after a release, the API's types for the 138 reference zones differ from the types the release was approved with (`tests/test_api.py::test_api_reproduces_stage1_types_for_all_138_zones` does this check) | release check |
| Sudden jump of unusual profiles | right after a release, more than 5% of requests in a day come back with `unusual_profile = true` (0% of the training zones are unusual). A jump right after a release points to a bug, e.g. a wrong feature order. A slow rise over months is drift, not a rollback case. | API logs |

**Not rollback triggers:** feature PSI, KS tests, type PSI and per-zone PSI alarms. They describe the city, not the
release. The one exception: if a *new* version was released to deal with drift and it behaves worse than the
previous one on the checks above, roll it back.

### 4. Who decides

| Role | Decides | How fast |
|---|---|---|
| On-call engineer | technical triggers (health check, start-up failure, 5xx rate) | rolls back **at once**, without a meeting, then informs the model owner |
| Model owner (ML engineer) | model-quality triggers (wrong answers on known zones, unusual-profile jump) | within one working day; may also decide to keep the version |
| Project owner at the city (transport department) | is informed of every rollback; approves the next release | before the next release |

In this course project the student fills all three roles.

### 5. How to roll back

**A. Previous image still on the server (fastest, under a minute).**

```bash
docker stop mobility-api && docker rm mobility-api
docker run -d --name mobility-api -p 8000:8000 --restart unless-stopped hidden-districts-api:<previous version>
curl http://localhost:8000/health          # "model_version" must show the previous version
```

**B. Image no longer available: rebuild it from the git tag.**

```bash
git checkout model-v<previous version>
docker build -t hidden-districts-api:<previous version> .
# then run it as in A
```

**C. Keep the running code, swap only the model file** (for example when a new model was released inside an
unchanged image). Take the old model file from its MLflow run and point `MODEL_PATH` at it:

```bash
export MLFLOW_TRACKING_URI=file:./mlruns MLFLOW_ALLOW_FILE_STORE=true
python -c "import mlflow; print(mlflow.search_runs(experiment_names=['hidden-districts'], \
  filter_string=\"tags.model_version = '<previous version>'\")[['run_id', 'tags.sklearn_version']])"
mlflow artifacts download --run-id <run id> --artifact-path model --dst-path ./rollback
docker run -d --name mobility-api -p 8000:8000 -v "$PWD/rollback/model:/srv/rollback:ro" \
  -e MODEL_PATH=/srv/rollback/mobility_type_model.joblib hidden-districts-api:<current version>
```

Only use C if the `sklearn_version` tag of the old run equals the scikit-learn of the running image; otherwise use A
or B. (Rehearsed on version 1.0.0: the file downloaded from MLflow was byte-identical to the committed model, and the
container served it through `MODEL_PATH`.)

**After every rollback:**

1. Check `GET /health` (version) and one `POST /predict` with the example profile (*Morning commuter*).
2. Write a short incident note: trigger, time, the bad version, the version now running, who decided.
3. Fix the problem and release it under a **new** version number.
