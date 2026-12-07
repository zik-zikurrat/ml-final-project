# Demo video script (2 minutes)

**Goal:** show the question, the three mobility types, the honest thesis verdict, and the working API, in under two
minutes. Speak about 140 words a minute; the spoken text below is about 280 words.

## Before recording

- Build the image once: `docker build -t hidden-districts-api:1.0.0 .` (so no build runs on camera).
- Open in tabs: `README.md`, `reports/figures/stage1_cluster_profiles.png`, `reports/figures/stage1_cluster_map.png`,
  `reports/figures/stage2_vae_latent.png`, `reports/figures/stage3_zone_errors.png`,
  `reports/figures/stage4_alarm_sensitivity.png`, `reports/report.pdf` (page 1).
- Terminal with a large font, in the repository folder. Prepare the `curl` commands from the README.

## Script

| Time | Show | Say |
|---|---|---|
| 0:00-0:12 | `README.md`, title and thesis | "I'm Zakariya Polevchshikov, group IT2-2312. My project: can taxi data show the hidden districts of a city? Almaty has no open taxi data, so New York's 41.8 million taxi trips of 2024 stand in. The thesis: clusters of urban behaviour reflect infrastructure, not people." |
| 0:12-0:35 | `stage1_cluster_profiles.png`, then `stage1_cluster_map.png` | "Each zone is described by the share of its pickups in each hour, weekdays and weekends. KMeans with three clusters wins four of six criteria. We get Nightlife, an All-day hub and Morning commuter zones. A blob with no clusters already scores silhouette 0.21, our final model 0.30: the types are real, but modest." |
| 0:35-0:50 | `stage2_vae_latent.png` | "A variational autoencoder shows that the place shapes a day more than the calendar: 38 percent of the variance against 15 over five seeds, though a place mixes infrastructure and residents. A conditional GAN generates holidays and snow days without mode collapse, but the synthetic days did not help a rare-day detector." |
| 0:50-1:10 | `stage3_zone_errors.png` | "A demand forecast is far less accurate in poor zones, 0.93 against 0.41, but that is mostly chance in quiet zones. The real harm: outer-borough zones, rich or poor, are under-predicted by 18 percent, rich Manhattan by 6, and that is where most poorer zones are. Income is never an input, yet volume reveals it." |
| 1:10-1:35 | Terminal: `docker run --rm -p 8000:8000 hidden-districts-api:1.0.0`, `curl .../health`, `curl .../predict` with Crown Heights North, then a request with 3 values | "The model is logged in MLflow and served by FastAPI in Docker. Health is OK, model 1.0.0. Crown Heights North comes back as Morning commuter. A broken request gets a 422 error." |
| 1:35-1:50 | `stage4_alarm_sensitivity.png` | "A simulated bus lane is invisible to the usual drift alarms. Per-zone monitoring finds all eight corridor zones. The rollback plan is in the docs." |
| 1:50-2:00 | `reports/report.pdf`, page 1 | "Verdict: partly supported. The types follow infrastructure about as much as income, but I cannot prove 'not people'. Thank you." |

## If something goes wrong

- If Docker is slow to start, run the API with `uvicorn app.main:app --port 8000` instead; the calls are the same.
- If time runs over, drop the 422 example first, then the drift figure.
