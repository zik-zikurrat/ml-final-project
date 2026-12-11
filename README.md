# The Hidden Districts: mobility types of a city from taxi data

Final project for **Machine Learning II (RK2)**, instructor Kaussylkhanova A.T.
Student: **Polevchshikov Zakariya**, group IT2-2312.
Variant 1: *"The Hidden Districts of Almaty (Urban Mobility)"*.

City officials believe that the city has a few districts with different travel habits, but nobody has labels. This
project lets the data say how many **mobility types** exist, describes them, and tests whether they reflect
infrastructure or people. Almaty publishes no zone-level taxi data, so **New York City stands in for Almaty**: every
NYC yellow and green taxi pickup of 2024 (41.8 million trips), counted per taxi zone, date and hour. The methods
transfer to Almaty; the numbers do not.

**Thesis:** *"Clusters of urban behaviour reflect infrastructure, not people."*
**Verdict: partly supported.** The types follow infrastructure (TLC service zone) about as strongly as income (the
difference is not statistically clear) and clearly more strongly than population density. The forecast errors follow
taxi volume, which itself goes with income. In New York infrastructure and income are drawn on the same map, so the
data cannot prove "not people". The full argument is in
[`reports/report.md`](reports/report.md) ([PDF](reports/report.pdf)).

## Results at a glance

| Stage | What was done | Key result |
|---|---|---|
| 1. Clustering | 48 hourly shares per zone, KMeans / GMM / Ward, k = 2..10, null models | 3 types: *Nightlife* (18 zones), *All-day hub* (78), *Morning commuter* (42); final model silhouette 0.296 vs 0.207 ± 0.013 for a structureless null (0.301 ± 0.008 over 5 seeds) |
| 1. Thesis test | Cramér's V of the types with infrastructure and people proxies (125 zones) | service zone 0.48 [0.38, 0.59], income 0.39 [0.32, 0.49], density 0.20; at k = 2 income and borough lead |
| 2. Generative | β-VAE and conditional WGAN-GP for daily demand curves | no mode collapse (coverage 0.75-0.94 vs 0.03-0.21 for a collapsed control); synthetic rare days did not improve rare-day detection (PR-AUC 0.195 ± 0.012 vs 0.199) |
| 3. Fairness | Poisson gradient boosting, hourly demand one week ahead | WAPE 0.927 in the poorest vs 0.414 in the richest quartile, almost all noise floor; outer-borough zones under-predicted by about 18% whatever their income (vs 5.6% in rich Manhattan), and 85 of the 100 poorer zones are there |
| 4. MLOps | MLflow, FastAPI, Docker, CI, drift study | a simulated bus lane fires no population alarm (max PSI 0.024); per-zone PSI flags all 8 corridor zones |

## Repository structure

```text
app/                       FastAPI service: main.py (endpoints), schemas.py (input validation)
data/raw/                  downloaded TLC trip files (git-ignored, rebuilt by build_dataset.py)
data/external/             taxi zone shapefile, census tracts, ACS income tables
data/processed/            zone_hour_counts.parquet, zones.csv, weather_daily.csv, zone_clusters.csv
docs/                      ROLLBACK.md (rollback plan), demo_script.md (2-minute demo video script)
models/                    mobility_type_model.joblib (the deployed model, version 1.0.0)
notebooks/                 01_clustering, 02_generative, 03_fairness, 04_mlops_drift (executed, with outputs)
reports/                   report, model_card, case_study, essay_2030 (.md and .pdf), figures/
results/                   stage1.json ... stage4.json: every number quoted in the notebooks and the report
scripts/                   build_dataset.py (download and build the data), train_model.py (train + MLflow)
tools/md2pdf.py            Markdown -> PDF converter for the reports (headless Google Chrome)
src/hidden_districts/      data.py, clustering.py, generative.py, fairness.py, drift.py (helper functions)
tests/                     test_api.py, test_drift.py, test_model_artifact.py
.github/workflows/ci.yml   CI: ruff, pytest, docker build and a smoke test
Dockerfile, requirements-api.txt   the API image and its pinned libraries
requirements.txt, pyproject.toml   the full research environment and the hidden_districts package
requirements-lock.txt      exact versions of that environment (use it to reproduce results/*.json exactly)
```

## How to reproduce

Python 3.12 is recommended (3.10 or newer works). All randomness is fixed (`SEED = 42`, seed lists such as 0-4).

```bash
# 1. environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt  # the exact versions behind results/*.json (requirements.txt: looser, newer)
pip install -e .                      # makes `from hidden_districts import data` work in notebooks and scripts

# 2. data (downloads about 650 MB once, about 10 minutes)
python scripts/build_dataset.py

# 3. notebooks, in this order (each writes results/stageN.json and reports/figures/stageN_*.png)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 notebooks/01_clustering.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 notebooks/02_generative.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 notebooks/03_fairness.ipynb

# 4. train the deployed model and log it to MLflow (checks it against the Stage 1 labels)
python scripts/train_model.py

# 5. the drift study (it loads models/mobility_type_model.joblib)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 notebooks/04_mlops_drift.ipynb
```

Notebook 01 writes `data/processed/zone_clusters.csv`, which notebooks 02-04 and `train_model.py` read. The whole
pipeline runs on a laptop CPU in about 10-15 minutes after the download. Re-running with the versions in
`requirements-lock.txt` reproduced every `results/*.json` number exactly on the original machine; other library
versions (or another CPU) can change KMeans, UMAP and neural-network results slightly.

To rebuild the PDFs (`tools/md2pdf.py` needs Google Chrome, the `markdown` package from the lock file, and internet
access for the KaTeX maths fonts):

```bash
python tools/md2pdf.py reports/report.md reports/report.pdf
python tools/md2pdf.py reports/model_card.md reports/model_card.pdf
python tools/md2pdf.py reports/case_study.md reports/case_study.pdf
python tools/md2pdf.py reports/essay_2030.md reports/essay_2030.pdf
```

## Running the API

The service assigns a zone's hourly taxi pickups to one of the three mobility types. It takes **counts** (24 weekday
and 24 weekend hourly pickups, for any period) and turns them into shares itself.

**Locally:**

```bash
uvicorn app.main:app --port 8000
# interactive docs: http://localhost:8000/docs
```

**With Docker:**

```bash
docker build -t hidden-districts-api:1.0.0 .
docker run --rm -p 8000:8000 hidden-districts-api:1.0.0
```

**Calls:**

```bash
curl http://localhost:8000/health
# {"status":"ok","model_version":"1.0.0","mobility_types":["Nightlife","All-day hub","Morning commuter"]}

# Crown Heights North (Brooklyn), its 2024 pickups per hour on weekdays and on weekend days
curl -X POST http://localhost:8000/predict -H "content-type: application/json" -d '{
  "weekday": [226,129,75,69,370,1072,1563,1867,2094,1649,1256,1199,1215,1166,1137,924,753,749,724,583,391,294,333,360],
  "weekend": [339,145,69,84,147,158,299,312,378,496,486,457,467,503,475,405,284,331,329,382,337,263,303,412]}'
# {"mobility_type_id":2,"mobility_type":"Morning commuter",
#  "distances":{"Nightlife":11.7858,"All-day hub":7.3094,"Morning commuter":1.9744},
#  "unusual_profile":false,"model_version":"1.0.0"}

# a wrong request is rejected with HTTP 422 and the broken rule
curl -X POST http://localhost:8000/predict -H "content-type: application/json" \
  -d '{"weekday": [1, 2, 3], "weekend": [1, 2, 3]}'
```

`unusual_profile` is `true` when a profile is farther from its nearest type than any training zone was. The model
file can be swapped without rebuilding the image with the `MODEL_PATH` environment variable (see the rollback plan).

## Tests and lint

```bash
pytest -q          # API (health, predictions, 422 validation), drift functions, the saved model file
ruff check .       # code, scripts, tests and notebooks
```

CI (`.github/workflows/ci.yml`) runs `ruff check .`, `pytest` and a Docker build with a `/health` and `/predict`
smoke test on every push and pull request. The tests only use committed files (no network, no raw data).

## MLflow

`scripts/train_model.py` logs every training run to a local MLflow store in `./mlruns`, experiment `hidden-districts`:
parameters (k, seed, scaler, zone filter), metrics (silhouette, Davies-Bouldin, Calinski-Harabasz, cluster sizes),
tags (`model_version`, `data_fingerprint`, `sklearn_version`) and the model file. MLflow 3 needs a flag to use a plain
folder store:

```bash
export MLFLOW_ALLOW_FILE_STORE=true
mlflow ui --backend-store-uri ./mlruns      # then open http://localhost:5000
```

`mlruns/` is git-ignored: a fresh run gives an identical model (same data fingerprint) but a new run id. The run
behind the committed model (experiment `hidden-districts`, run `kmeans-k3-v1.0.0`, id
`b73f7d6815e840168f2e707b45dfa3f1`) is recorded in `results/stage4.json` (`model.mlflow_run_id`) and inside the model
file; this screenshot of it in `mlflow ui` shows its tags, metrics and parameters:

<img src="reports/figures/stage4_mlflow_run.png" alt="MLflow run kmeans-k3-v1.0.0: tags, metrics and parameters" width="560">

## Drift monitoring

The drift study is `notebooks/04_mlops_drift.ipynb`, the functions are in `src/hidden_districts/drift.py`.
Scenario: a new bus lane on Flatbush Avenue (Brooklyn) moves 30% of weekday rush-hour taxi pickups in 8 corridor
zones to the bus (simulated).

- **"No change" is not "PSI = 0".** A resampled year with the same habits gives a largest feature PSI of
  0.123 ± 0.017, and 2.2 ± 1.1 of the 48 features cross the 0.10 warning line by chance.
- **One bus lane is invisible to population-level alarms**: largest feature PSI 0.024, no KS test rejects, type PSI 0,
  and no zone changes type, even at -80%.
- **Wide changes are seen**: with -30% in 70 zones, 10.6 ± 2.1 features cross 0.10; with 100 zones, 6.6 ± 0.9 cross
  0.25.
- **Per-zone monitoring finds the corridor**: comparing each zone with itself, with a threshold calibrated on the
  no-change control (0.0136), flags all 8 corridor zones, with 3.6 ± 2.6 false alarms among the other 130 zones.
- **Data drift, not concept drift**: refitting the clusters after the change agrees with the deployed model as well as
  refits on unchanged data do (ARI 0.853 ± 0.104 vs 0.899 ± 0.104), and k = 3 stays best.

Alert policy: 5 or more features above PSI 0.10 (the largest count in the 5 resampled no-change years was 4; this
threshold rests on only 5 samples, so its false-alarm rate is not known) or any feature above 0.25 means city-wide
drift: find the cause, run the concept-drift check, and retrain if needed. A zone above the per-zone threshold
is reported to the transport department; it needs no model action.

## Rollback plan

The full plan is in [`docs/ROLLBACK.md`](docs/ROLLBACK.md). In short:

- **What is versioned.** One version number (`MODEL_VERSION` in `scripts/train_model.py`, now `1.0.0`) appears in the
  model file, the MLflow run (tags `model_version`, `data_fingerprint`, `sklearn_version`), the Docker image tag
  (`hidden-districts-api:1.0.0`) and the git tag (`model-v1.0.0`). A version number is never reused, and the previous
  image is kept for at least one week after a release.
- **When to roll back.** A bad *release*: 3 failed health checks in a row, the container does not start, more than 1%
  HTTP 5xx answers over 15 minutes, wrong types for the 138 reference zones, or more than 5% `unusual_profile`
  answers in a day right after a release. **Drift is not a reason to roll back**; it is handled by retraining.
- **Who decides.** The on-call engineer rolls back technical failures at once; the model owner decides on model-quality
  problems within one working day; the city's project owner is informed and approves the next release.
- **How.** (A) Restart the previous image:

  ```bash
  docker stop mobility-api && docker rm mobility-api
  docker run -d --name mobility-api -p 8000:8000 --restart unless-stopped hidden-districts-api:<previous version>
  curl http://localhost:8000/health        # must show the previous model_version
  ```

  (B) If that image is gone, rebuild it from the git tag (`git checkout model-v<previous version>`, `docker build`).
  (C) Keep the running image and load the old model file from MLflow through `MODEL_PATH`, but only if its
  `sklearn_version` tag matches the image. After every rollback: check `/health` and one `/predict`, write a short
  incident note, and release the fix under a new version number.

## Model Card

[`reports/model_card.md`](reports/model_card.md) ([PDF](reports/model_card.pdf)) describes both models (the deployed
mobility-type model and the hourly demand forecast studied for fairness): intended and out-of-scope uses, metrics,
fairness results, ethical considerations and caveats.

## Data sources and licences

| Data | Source | Licence / terms |
|---|---|---|
| Taxi trips 2024 (yellow and green), taxi zone shapefile and lookup | [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | free public data under the NYC.gov Terms of Use; the TLC does not guarantee accuracy |
| Median household income (B19013), population (B01003), ACS 2020-2024 5-year, tract boundaries | US Census Bureau via the [Census Reporter](https://censusreporter.org) API | US federal government data, public domain in the US |
| Daily snowfall, precipitation, temperature (Manhattan) | [Open-Meteo](https://open-meteo.com) historical weather API | CC BY 4.0 (credit Open-Meteo.com); the free API is for non-commercial use |
| US federal holidays | `pandas` USFederalHolidayCalendar | computed, no licence needed |

The raw files are not stored in git; `scripts/build_dataset.py` downloads them again. Income is used only to evaluate
the models, never as an input.

## Related documents

- [`reports/case_study.md`](reports/case_study.md) ([PDF](reports/case_study.pdf), 1 page): Boston's Street Bump app
  and the bias of "found" data.
- [`reports/essay_2030.md`](reports/essay_2030.md) ([PDF](reports/essay_2030.pdf), 1 page): this project in 2030
  (foundation models, the EU AI Act and Kazakhstan's AI law, edge AI, explainability).
- [`docs/demo_script.md`](docs/demo_script.md): script for the 2-minute demo video.

## AI assistance

An AI assistant (Claude, by Anthropic) was used to help write the code, the notebooks and the texts of this
repository was written by student Polevchshikov Zakariya. The student reviewed code, ran every notebook, script and test, checked the numbers against the
results files, and can explain every line.
