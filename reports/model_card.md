<div style="zoom:0.78" markdown="1">

# Model Card: Hidden Districts

Structure after Mitchell et al. (2019). All numbers come from `results/stage1.json` and `results/stage3.json`,
reproduced by `notebooks/01_clustering.ipynb` and `notebooks/03_fairness.ipynb`.

**Model details.** Machine Learning II final project (RK2), Polevchshikov Zakariya, group IT2-2312; data year 2024.
**(A) Mobility-type assignment, deployed:** StandardScaler + KMeans (k = 3, seed 42) on the 48 hourly pickup shares
(24 weekday, 24 weekend) of 138 NYC taxi zones; it returns *Nightlife*, *All-day hub* or *Morning commuter* and is
served by the FastAPI service in `app/` (`POST /predict`, model version 1.0.0, `models/mobility_type_model.joblib`).
**(B) Hourly demand forecast, studied for fairness, not deployed:** HistGradientBoostingRegressor with Poisson loss
and 7 inputs (hour, day of week, holiday, snowfall, the zone's January-October mean for that weekday and hour, the
same hour one week earlier, the mobility type). Income is never an input to either model.

**Intended use.** Planning support for a city transport office: *when* each district travels (A) and a one-week-ahead
estimate of taxi demand per zone and hour (B), read by people with other evidence. NYC data stand in for Almaty, which
has no public zone-level taxi data.

**Out-of-scope uses.** Decisions about individual people; pricing, policing or credit by district; cutting service in
"quiet" areas or areas of a given type; automatic dispatch without bias monitoring; any other city (including Almaty)
without retraining and re-evaluation.

**Factors.** Zone income (ACS 2020-2024 median household income, quartiles over 201 zones), borough (Manhattan vs
outer boroughs), TLC service zone, zone volume (pickups per hour), mobility type, season.

**Metrics.** (A) silhouette, Davies-Bouldin, bootstrap ARI. (B) per-zone WAPE = sum|y - yhat| / sum y and bias =
sum(yhat - y) / sum y (negative = fewer cabs sent). Q1 - Q4 gaps with 95% bootstrap CIs (1,000 resamples of zones);
mean ± std over 5 seeds.

**Training and evaluation data.** NYC TLC yellow and green taxi trip records 2024 (41.8 M pickups), TLC taxi zones,
Open-Meteo weather, US federal holidays. (A) all of 2024, 138 zones with >= 5,000 pickups. (B) 218 zones with >= 1,000
pickups, trained on 8 January - 31 October 2024 (1.56 M zone-hours) and evaluated on 1 November - 31 December 2024
(319,152 zone-hours, 7.4 M pickups, no shuffling); fairness analysis on the 201 zones with an income estimate.

**Quantitative analyses.**

| Result | Value | Interval or detail |
|---|---|---|
| (A) silhouette / stability ARI, k = 3 | 0.296 / 0.73 ± 0.15 | structureless null: 0.207 ± 0.013 |
| (A) Cramer's V: service zone / income quartile | 0.48 / 0.39 | [0.38, 0.59] / [0.32, 0.49]; at k = 2 income leads |
| (B) WAPE: model / last week / hist. mean | 0.255 / 0.311 / 0.267 | model, 5 seeds: 0.2550 ± 0.0003 |
| (B) zone WAPE, Q1 (poorest) vs Q4 (richest) | 0.927 vs 0.414 | gap 0.513 [0.389, 0.630], ratio 2.24 [1.81, 2.82] |
| (B) zone bias, Q1 vs Q4 | -13.7% vs -11.6% | gap -0.021 [-0.061, 0.019], ratio 1.18 [0.87, 1.63] |
| (B) excess WAPE above the noise floor, Q1 vs Q4 | 0.016 vs 0.125 | gap -0.108 [-0.148, -0.068]: less in poor zones |
| (B) bias, outer boroughs: poor (85) / rich (61) | -18.1% / -18.2% | gap +0.001 [-0.034, 0.035]; rich Manhattan -5.6% |
| (B) WAPE variance: volume etc. / income / income beyond | 93.1% / 18.0% / 0.2% | last: [-0.0, 0.6]; etc. = service zone, type |
| (B) bias variance: income beyond volume etc. | 5.0% | [1.0, 11.2]; richer zones more under-predicted |
| Proxy: zone volume tells Q1 from Q4 | AUC 0.878 ± 0.004 | mobility type: AUC 0.827 ± 0.007 |
| Mitigation: up-weight Q1, w = 1 -> 16 | WAPE 0.255 -> 0.266 | gap 0.513 -> 0.507; Q1 unchanged |
| Daily instead of hourly totals | WAPE gap 0.068 | [0.030, 0.104] |

**Ethical considerations.** Hourly forecasts are far less accurate in low-income zones, and outer-borough zones (home
to 85 of the 100 below-median-income zones) are under-predicted by about 18%, rich or poor. This is explained by
volume and location; income adds little beyond them, but the harm falls mostly on poorer areas. Removing income does
not help: volume and mobility type are income proxies. Taxi records show trips served, not need, so under-served areas
look quiet and a dispatch loop could make this worse; app-based for-hire vehicles are missing. Type labels are not
neutral: 68% of *Morning commuter* zones are below the median income (Stage 1: 36 of 41 in the lower half), so a type
must never be read as a judgement about residents.

**Caveats and recommendations.** (A) is reliable only for zones with at least 5,000 pickups a year; the API flags
profiles far from every type (`unusual_profile`). Do not use hourly forecasts alone for quiet zones (median Q1 zone:
0.5 pickups an hour; Q1 hourly WAPE 0.93); plan them in 3-hour or daily blocks. Report bias per borough and income
group weekly and correct under-prediction with human review. Do not up-weight low-income zones: it makes rich zones
worse without helping poor ones. Treat events separately. The test covers two months of one year; retrain and re-check
fairness before any use in Almaty.

</div>
