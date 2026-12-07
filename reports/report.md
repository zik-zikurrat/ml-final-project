# The Hidden Districts: mobility types of a city from taxi data

<div class="titlebox" markdown="1">
**Student:** Polevchshikov Zakariya, group IT2-2312  
**Course:** Machine Learning II, RK2 (final project). **Instructor:** Kaussylkhanova A.T.  
**Variant 1:** "The Hidden Districts of Almaty (Urban Mobility)", with New York City data as a stand-in for Almaty  
**Repository:** https://github.com/zik-zikurrat/ml-final-project  
</div>

## Thesis and verdict

> **"Clusters of urban behaviour reflect infrastructure, not people."** Verdict: **partly supported.** The mobility
> types follow infrastructure about as strongly as income (the difference is not statistically clear) and clearly more
> strongly than population density. In New York infrastructure and income are drawn on the same map, so these data
> cannot prove the words "not people".

**Strongest evidence for.** (1) The types are most strongly associated with the TLC service zone (Cramér's V 0.48,
95% CI [0.38, 0.59]) and only weakly with population density (V 0.20); the difference, +0.28 [0.12, 0.37], excludes 0.
(2) Differences in forecast error (WAPE) between zones are mostly counting noise set by volume (WAPE vs noise floor:
Spearman 0.97); volume, service zone and type explain 93.1% [91.6, 94.6] of them, income adds 0.2% [−0.0, 0.6]. But
volume goes with income (Spearman 0.45) and the type is the label under test.
*Neutral:* the place shapes a day more than the calendar (zone 38 ± 1%, date 15 ± 1% of a VAE's latent variance,
5 seeds), but a place mixes infrastructure and residents.

**Strongest evidence against.** (1) Income is almost as strongly associated with the types (V 0.39 [0.32, 0.49]); the
service-zone lead of +0.09 [−0.02, 0.18] includes 0, service zone and income are themselves linked (V 0.63), and at
k = 2 income (V 0.57) and borough (0.62) beat the service zone (0.53); its lead holds for k = 3-6. (2) *Morning
commuter* is a low-income type: 36 of its 41 zones with income (88%) are in the two lowest income quartiles.
(3) The under-prediction lands mostly on poorer areas: outer-borough zones are under-predicted by about 18% whatever
their income (low income 18.1%, high 18.2%), rich Manhattan by 5.6%, and 85 of the 100 below-median-income zones are
in the outer boroughs. For bias, income adds 5.0% [1.0, 11.2] of explained variance beyond volume, service zone and
type. (4) The airport, the most obvious piece of infrastructure, does not form a type of its own.

## 1. Problem

City officials believe that the city has a few districts with different travel habits, but nobody has labels. The task
is to let the data say how many *mobility types* exist, describe them, and test whether they reflect infrastructure or
people. Almaty publishes no zone-level taxi data, so New York City, which publishes every taxi trip, stands in for it:
the methods transfer, the numbers do not. Four stages: (1) clustering of zones, (2) generative models of single days,
(3) a fairness audit of a demand forecaster, (4) an API for the clustering model with drift monitoring and a rollback
plan. Every number below comes from `results/stage1.json` to `results/stage4.json`, written by the four notebooks.
Seeds are fixed (`SEED = 42`, seed lists 0-4), and random results are given as mean ± std or with a 95% bootstrap CI;
single runs are marked "seed 42".

## 2. Data

| Source | What is used | Unit |
|---|---|---|
| NYC TLC Trip Records 2024 (yellow, green taxi); TLC zone shapefile | pickup time and zone of 41,829,354 trips | pickups per zone, date, hour |
| US Census ACS 2020-2024 5-year (B19013, B01003), Census Reporter API | tract median household income, population | US dollars; residents |
| Open-Meteo historical weather API (Manhattan); US federal holidays | daily snowfall; 11 holidays | cm; flag per date |

**Assumptions.** A zone's income is the population-weighted mean of the medians of the census tracts whose
representative point lies in the zone; 35 zones (parks, airports, two pseudo-zones) have none. Income is used **only
for evaluation**, never as a model input. A snow day has at least 1 cm of snow (8 dates). Everything is built by
`scripts/build_dataset.py`.

**Filtering.** An hourly count is roughly Poisson, so its relative noise is about $1/\sqrt{m}$ for $m$ expected
pickups. In a zone with 5,000 pickups a year, each weekend hour of the profile (e.g. all Saturday and Sunday 14:00
pickups) collects about 58 pickups a year, so its share has 13% noise; at 1,000, only 12 (29%). Stages 1 and 4
therefore use the **138 zones with at least 5,000 pickups** (99.45% of all trips), Stage 2 the 85 zones with at
least 20,000, and Stage 3 the 218 zones with at least 1,000, because a fairness audit needs the quiet zones. Of the 127
zones dropped at 5,000, 119 are in the outer boroughs. Manhattan alone has 88.0% of the pickups, the Bronx 0.3%.

## 3. Methods

**Stage 1: clustering.** A zone is described by 48 shares: the fraction of its weekday pickups in each of the 24 hours,
and the same for weekends. Shares, not counts, so that a cluster describes *when* a zone travels, not how big it is;
a StandardScaler is part of the pipeline because the column spreads differ 6-fold. For k = 2..10 we fit KMeans and a
diagonal Gaussian mixture (GMM) with 5 seeds and record five criteria plus the stability over 20 bootstrap samples
(adjusted Rand index, ARI). Two **null models** (20 datasets each) test whether the structure is real: columns shuffled
one by one, and one Gaussian blob with the real mean and covariance. The thesis test computes Cramér's V and adjusted
mutual information (AMI) between the clusters and infrastructure or people proxies on the same 125 zones (1,000
bootstrap resamples).

**Stage 2: generative models.** A zone-day (30,791 curves) is described by 24 hour shares plus a volume index
$\log(\text{day total}/\text{usual day total})$; whole dates are split into 255 training, 37 validation and 74 test
dates. A β-VAE (8 latent dimensions) is studied for its latent space and in a β sweep. A conditional WGAN-GP generates
weekdays, weekends, holidays and snow days and is checked for mode collapse (coverage against a deliberately collapsed
control), quality (MMD), usefulness (train on synthetic, test on real, TSTR) and privacy (distance to the closest
training record).

**Stage 3: fairness.** A HistGradientBoostingRegressor with Poisson loss forecasts pickups per zone and hour one week
ahead from 7 inputs (hour, day of week, holiday, snowfall, the zone's January-October mean, the count 7 days earlier,
the mobility type), trained on 8 January-31 October 2024 and tested on November-December (319,152 zone-hours). Per zone,
$\text{WAPE} = \sum|y-\hat y| / \sum y$ and $\text{bias} = \sum(\hat y - y) / \sum y$ (negative = fewer cabs than
needed). The **noise floor**, the WAPE of a perfect forecaster, is simulated with Poisson counts around the forecast.

**Stage 4: MLOps and drift.** `scripts/train_model.py` refits the Stage 1 model deterministically, checks all 138
labels and logs the run to MLflow. A FastAPI service (`GET /health`, `POST /predict`) runs in Docker; CI lints, tests
and builds the image. A simulated bus lane on Flatbush Avenue (Brooklyn) moves 30% of weekday rush-hour pickups in 8
corridor zones to the bus. Drift is measured with the population stability index (PSI) and KS tests on the 48
features, PSI on the predicted types, and a per-zone PSI with a threshold from a no-change control.

## 4. Results

### 4.1 Stage 1: three mobility types

<div style="break-inside: avoid" markdown="1">

*Table 1. Choosing k (mean ± std over 5 seeds; bootstrap ARI over 20 samples).*

| k | silhouette | Davies-Bouldin | Calinski-Harabasz | bootstrap ARI |
|---|---|---|---|---|
| 2 | 0.272 ± 0.002 | 1.483 ± 0.002 | 44.65 ± 0.00 | 0.52 ± 0.33 |
| **3** | **0.301 ± 0.008** | **1.189 ± 0.019** | **52.92 ± 0.03** | **0.73 ± 0.15** |
| 4 | 0.225 ± 0.002 | 1.324 ± 0.016 | 47.93 ± 0.06 | 0.58 ± 0.19 |
| 5 | 0.225 ± 0.002 | 1.294 ± 0.003 | 45.11 ± 0.03 | 0.68 ± 0.16 |

</div>

k = 3 wins 4 of 6 criteria; the elbow points to k = 5 and the GMM BIC keeps falling up to k = 10. The final model
(StandardScaler + KMeans, k = 3, seed 42) has silhouette 0.296, Davies-Bouldin 1.203 and CH 52.94. It is robust to the
seed (ARI 0.899 ± 0.104), to removing the scaler (0.811) and to removing the pseudo-zones (0.948), but other algorithms
disagree at the edges: KMeans vs GMM ARI 0.523 ± 0.064, vs Ward 0.536; 22 of 138 zones change group.

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage1_cluster_profiles.png" style="width:66%">

*Figure 1. Average hourly profile of each type (band: middle 50% of zones); JFK and LaGuardia in black.*

</div>

**The three types** (Figure 1, Figure 2; income = median over zones with data):

- **Nightlife**, 18 zones (East Village, Williamsburg, Greenpoint): peaks at 23:00 on weekdays and 01:00 on weekends,
  52% of weekend pickups between 22:00 and 04:00; half in the Boro Zone; income $111k.
- **All-day hub**, 78 zones with 87% of the clustered trips (Midtown, Kips Bay, all three airports): flat from late
  morning, peaks at 18:00 / 17:00; 42% Boro Zone; income $128k.
- **Morning commuter**, 42 zones (Crown Heights, Flatbush, East Concourse): peaks at 07:00 / 09:00, 34% of weekday
  pickups between 06:00 and 10:00; 95% Boro Zone; income $77k.

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage1_cluster_map.png" style="width:28%">

*Figure 2. The types on the map; grey zones (fewer than 5,000 pickups) are not clustered.*

</div>

**Is the structure real?** A Gaussian blob with the real covariance, which has no clusters, already scores silhouette
0.207 ± 0.013 and CH 44.9 ± 3.2 at k = 3 (Figure 3). The real data beat it on silhouette (0.296, z = 7.1, p = 0.048,
the smallest possible with 20 nulls) but only weakly on CH (z = 2.5); shuffled hours score 0.022. The types are real
but **modest** structure on a continuous night-morning-afternoon gradient. Pictures exaggerate them: the same labels
have silhouette 0.43 in the PCA plane and 0.31 in UMAP, and only PCA keeps global distances (distance correlation
0.93, UMAP 0.72 ± 0.01, t-SNE 0.67 ± 0.00, as it starts from PCA). There is no airport type: JFK (zone silhouette
0.41) and LaGuardia (0.44) sit in the hub.

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage1_null_model.png" style="width:76%">

*Figure 3. Real zones against 20 structureless datasets of each kind; right: KMeans cuts one blob into three "types".*

</div>

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage1_association.png" style="width:56%">

*Figure 4. Association of the types with infrastructure (blue) and people (orange) proxies, 125 zones, 95% CI.
Inside the Boro Zone (81 zones) income (V 0.32) and borough (V 0.31) are equally strong.*

</div>

### 4.2 Stage 2: generative models of a day

<div style="break-inside: avoid" markdown="1">

*Table 2. VAE and GAN on test days (± = std over seeds 0-4; VAE rows: the five β = 1 VAEs).*

| Measure | Result | Reference |
|---|---|---|
| VAE reconstruction MSE (scaled) | 0.298 ± 0.007 (seed 42: 0.302) | 7.4 ± 0.5 of 8 dims active |
| latent variance explained by zone / date | 37.9 ± 0.9% / 15.0 ± 0.6% | inputs 32% / 12% |
| GAN coverage: weekday / weekend / holiday / snow | 0.75 / 0.76 / 0.94 / 0.94 (± ≤ 0.03) | real 0.96 / 0.94 / 0.78 / 0.89 |
| GAN MMD: weekday; holiday | 0.0036 ± 0.0012; 0.0197 ± 0.0065 | floor 0.0010; 0.0186 |
| TSTR PR-AUC (random 0.054) | real 0.199; real + synth. 0.195 ± 0.012 | synthetic only 0.155 ± 0.017 |
| near-copies: weekday; holiday | 0.6%; 9.2 ± 2.7% | 5% expected |

</div>

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage2_vae_latent.png" style="width:42%">

*Figure 5. VAE latent codes of 30,791 zone-days, coloured by day type (left) and by mobility type (right).*

</div>

The VAE's latent space is smooth (from an East Village Wednesday to a Sunday the 22:00-04:00 share grows step by step
from 18% to 60%) and organised **by place first**. Raising β from 0.25 to 8 traded reconstruction (MSE 0.217 → 0.738)
for a simpler code (KL 9.83 → 0.39 nats). The GAN learns shape and volume (the seed-42 GAN's holidays have 70% of a
usual day's trips, real ones 73%) and shows **no mode collapse**: it covers 75-94% of real days against 3-21% for a
collapsed control, though only 65-71% of Nightlife days. Two results are **negative**: synthetic rare days did not
improve rare-day detection, and synthetic holidays are near-copies about twice as often as expected.

### 4.3 Stage 3: is demand predicted worse in low-income zones?

The model beats both baselines: overall WAPE 0.2550 ± 0.0003 (5 seeds) against 0.311 for "same hour last week" and
0.267 for the historical mean. The mobility type does not change accuracy (0.2553 with it, 0.2554 without).

<div style="break-inside: avoid" markdown="1">

*Table 3. Q1 (51 zones) vs Q4 (50 zones); 95% CI from 1,000 bootstrap resamples of zones.*

| Measure | Q1 (poorest) | Q4 (richest) | Gap or ratio [95% CI] |
|---|---|---|---|
| mean zone WAPE | 0.927 | 0.414 | gap 0.513 [0.389, 0.630]; ratio 2.24 [1.81, 2.82] |
| mean zone bias | −13.7% | −11.6% | gap −0.021 [−0.061, 0.019] |
| noise floor (perfect forecaster) | 0.911 | 0.289 | excess-WAPE gap −0.108 [−0.148, −0.068] |
| median pickups per hour | 0.50 | 64.9 | |
| WAPE of daily totals | 0.322 | 0.254 | gap 0.068 [0.030, 0.104] |

</div>

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage3_zone_errors.png" style="width:60%">

*Figure 6. Hourly WAPE (left) and bias (right) of each zone against its volume; black line: noise floor.*

</div>

By the plain metric the model is far worse in poor zones, but almost all of the gap is the noise floor (Figure 6): a
zone's WAPE and its floor correlate at 0.97, and baselines without machine learning show the same gap (0.616 and
0.514). Volume, service zone and type explain 93.1% of the WAPE differences; income adds 0.2% [−0.0, 0.6]. The real
harm is **bias**, and it follows place: outer-borough zones are under-predicted by about 18% whatever their income
(low income −18.1%, high income −18.2%), rich Manhattan by 5.6%; inside the outer boroughs income changes neither
WAPE (+0.023 [−0.092, 0.131]) nor bias (+0.001 [−0.034, 0.035]), and Q2 (−18%), not Q1 (−14%), is the most
under-predicted quartile. Since 85 of the 100 below-median-income zones are in the outer boroughs, the harm still
lands mostly on poorer areas. For bias, income adds 5.0% [1.0, 11.2] beyond volume, service zone and type, but in the
opposite direction: at equal volume richer zones are slightly more under-predicted. The model never sees income, yet
zone volume alone tells Q1 from Q4 with AUC 0.878 ± 0.004: "fairness through unawareness" fails. Up-weighting Q1
zones (w = 1 → 16) raised overall WAPE from 0.2551 to 0.2659 and narrowed the gap only from 0.5128 to 0.5071, by
making Q4 worse; it aims at the WAPE gap, which is mostly noise, and leaves the bias gap unchanged (−0.023 → −0.024).
The practical answers are daily or 3-hour blocks for quiet zones and a weekly bias check per area.

### 4.4 Stage 4: deployment and drift

The retrained model reproduces all 138 Stage 1 labels (silhouette 0.2965, data fingerprint `a7c5b06242336b72`, MLflow
run id in `results/stage4.json`); the
API rebuilds the features from raw counts with zero difference and returns the type, the distance to each type centre
and an `unusual_profile` flag.

<div style="break-inside: avoid" markdown="1">

*Table 4. Drift signals (± = std over 5 resampled years or random zone choices).*

| Scenario | max feature PSI | features > 0.10 / 0.25 | type PSI | zones re-typed |
|---|---|---|---|---|
| no change (new year) | 0.123 ± 0.017 | 2.2 ± 1.1 / 0 | 0.0003 | 1.2 ± 0.8 |
| bus lane −30% / −80% | 0.024 / 0.042 | 0 / 0 | 0 | 0 |
| −30% in 70 zones | 0.211 ± 0.040 | 10.6 ± 2.1 / 0.2 ± 0.4 | 0.0002 | 0.6 ± 0.5 |
| −30% in 100 zones | 0.359 ± 0.034 | 14.6 ± 0.5 / 6.6 ± 0.9 | 0.0002 | 0.8 ± 0.4 |
| −30% in all 138 zones | 1.154 | 18 / 13 | 0.0003 | 1 |

</div>

<div style="break-inside: avoid" markdown="1">

<img src="figures/stage4_alarm_sensitivity.png" style="width:76%">

*Figure 7. How large a change must be before the alarms fire (grey band: no-change control).*

</div>

The bus lane removes 14,784 pickups (8.2% of the corridor's trips), yet no population-level alarm fires: the largest
KS gap is 0.036 where 0.163 is needed, and with day-to-day noise the bus-lane years (largest PSI 0.126 ± 0.020) look
like no-change years. A **per-zone** PSI with a threshold calibrated on the no-change control (0.0136, chosen on seeds
0-4, checked on seeds 5-9) flags all 8 corridor zones (8.0 ± 0.0), with 3.6 ± 2.6 false alarms among the other 130.
Clusters refit after the change agree with the deployed model as well as refits on unchanged data do (ARI 0.853 ± 0.104
vs 0.899 ± 0.104) and k = 3 stays best: **data drift without concept drift**. The rollback plan (`docs/ROLLBACK.md`)
therefore separates bad releases (roll back) from drift (retrain and release a new version).

## 5. Limitations

- **Taxis are not mobility.** Ride-hailing apps, buses, the subway and walking are missing; pickups count trips served,
  not need; the 127 quiet zones are not clustered at all.
- **Coarse people proxy.** Income is a census average assigned by tract centre, not the riders' income, and service
  zone and income are linked (V 0.63), so one observational year cannot separate them.
- **Choices and small samples.** k = 3 is not unanimous; the association intervals keep the labels fixed. Stage 2 tests
  on only 4 rare dates (339 curves), and its 6,000 GAN steps were fixed in an earlier prototype (not in the
  repository) that looked at test metrics, as notebook 02 states.
- **Simulation and leakage.** The 30% bus-lane effect is assumed. The Stage 1 types use the full year, but refitting
  them on January-October changed the forecast WAPE by only 0.0004.

## 6. Case study: Boston's Street Bump

*Condensed from `reports/case_study.md`.* From 2011 Boston's Office of New Urban Mechanics ran Street Bump, an app
that reported bumps automatically from a driving resident's phone accelerometer and GPS. The reports mapped smartphone
ownership as much as road damage: in 2013 only 18% of Americans aged 65+ owned a smartphone (56% of all adults), and
ownership was lower in poorer areas, so their streets sent fewer signals. Kate Crawford's "The Hidden Biases in Big
Data" (Harvard Business Review, 2013) made it the standard example; the city first piloted the app with its own
inspectors and worked with academics on the gaps. Our taxi data share the flaw: 127 quiet zones fall out of the
clustering, and the outer boroughs, home to 85 of the 100 poorer zones, are under-predicted by about 18%. Lessons:
treat a missing signal as *unknown*, not zero; add a source that covers every area by design; monitor bias per area.

## 7. My project in 2030

*Condensed from `reports/essay_2030.md`.* **Foundation models** for time series (Chronos, TimesFM) would solve
Almaty's cold start but not the noise floor, which poor zones have already reached (WAPE 0.927, floor 0.911).
**Regulation:** the EU AI Act (Annex III, point 2) treats AI used as a safety component in road-traffic management as
high-risk; our planning tool scores zones, not people, and is most likely minimal-risk until it dispatches cars or times
traffic lights (high-risk rules apply from 2 December 2027). Kazakhstan's AI law No. 230-VIII (in force since 18
January 2026) lets users ask what a decision was based on and requires synthetic content, such as Stage 2's days, to be
labelled. **Edge AI:** the model (a scaler and three centres of 48 numbers) fits on a sensor that sends only a type and a drift alarm, never
single trips. **Explainability:** beyond the distance to each type, the forecaster must show its uncertainty.

## 8. Conclusion

The data support **three mobility types** in New York (*Nightlife*, *All-day hub*, *Morning commuter*; silhouette
0.301 ± 0.008 over 5 seeds, bootstrap ARI 0.73 ± 0.15), real but modest: the final model's 0.296 beats a structureless
blob's 0.207 ± 0.013, but not by much. The place shapes a day more than the calendar; a conditional GAN makes
realistic rare days, but they did not help a rare-day detector; the deployed model stays stable under a simulated bus
lane that only per-zone monitoring can see. The evidence leans towards infrastructure, yet income is nearly as
strongly associated with the types, and the under-prediction follows place, not income (the Q1-Q4 bias gap's CI
includes 0), yet lands mostly on poorer areas. The defensible thesis is: *clusters of urban behaviour reflect
infrastructure about as much as people, and where both share a map, the effects on people cannot be ignored.* For
Almaty the pipeline transfers; the three New York types are hypotheses to test there.

## AI assistance

An AI assistant (Claude, by Anthropic) was used to help write the code, the notebooks and the text of this report. I
reviewed all of it, ran every notebook and script, checked the quoted numbers against the results files, and can
explain every line.

## References

<div style="font-size:8.5pt; line-height:1.25" markdown="1">

1. NYC Taxi & Limousine Commission. TLC Trip Record Data 2024 and taxi zones. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
2. US Census Bureau. ACS 2020-2024 5-year estimates (B19013, B01003), via Census Reporter. https://censusreporter.org
3. Open-Meteo. Historical Weather API (CC BY 4.0). https://open-meteo.com
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12.
5. Kingma, D. P., Welling, M. (2014). Auto-Encoding Variational Bayes. *ICLR*; Higgins, I. et al. (2017). β-VAE. *ICLR*.
6. Gulrajani, I. et al. (2017). Improved Training of Wasserstein GANs. *NeurIPS*.
7. Naeem, M. F. et al. (2020). Reliable Fidelity and Diversity Metrics for Generative Models. *ICML*.
8. Gretton, A. et al. (2012). A Kernel Two-Sample Test. *JMLR* 13.
9. McInnes, L. et al. (2018). UMAP. arXiv:1802.03426; van der Maaten, L., Hinton, G. (2008). t-SNE. *JMLR* 9.
10. Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\**.
11. Crawford, K. (2013). The Hidden Biases in Big Data. *Harvard Business Review*, 1 April 2013.
12. Barocas, S., Hardt, M., Narayanan, A. (2023). *Fairness and Machine Learning*. MIT Press. https://fairmlbook.org
13. Regulation (EU) 2024/1689 (AI Act); Regulation (EU) 2026/1744 (Digital Omnibus on AI).
14. Law of the Republic of Kazakhstan No. 230-VIII "On Artificial Intelligence", 17 November 2025.
15. Ansari, A. F. et al. (2024). Chronos. *TMLR*; Das, A. et al. (2024). A decoder-only foundation model for time-series forecasting. *ICML*.

</div>
