# My project in 2030

Today the project is a KMeans model with three centres, served by a small FastAPI service, plus a demand forecaster
studied for fairness. By 2030 four things will change how I would build it. One will not: taxi data show trips served,
not trips needed.

**Foundation models.** Pre-trained time-series models such as Chronos (Ansari et al., 2024) and TimesFM (Das et al.,
2024) already forecast series they have never seen. For Almaty this solves the *cold start*: with no zone-level
history, a city could start with a zero-shot forecast and fine-tune it on a few months of local data. They will not
remove the main error, though. In Stage 3 the poorest income quartile is already at its noise floor (hourly WAPE 0.927
against 0.911 for a perfect forecaster), and no model predicts Poisson chance. The same holds for generative models:
our GAN produced realistic holidays, yet adding them did not help a rare-day detector (PR-AUC 0.195 ± 0.012 with
synthetic days, 0.199 without). A bigger generator trained on the same 13 rare dates cannot invent information that is
not in them.

**Regulation.** The EU AI Act (Regulation (EU) 2024/1689) sorts systems by risk. Annex III point 2 lists AI used as a
*safety component* in road-traffic management as high-risk. Our planning tool is not a safety component and it scores
zones, not people, so it would most likely be minimal-risk, until the forecast starts to dispatch cars or time traffic
lights automatically. The Digital Omnibus on AI (Regulation (EU) 2026/1744) moved the rules for such Annex III systems
to 2 December 2027, so by 2030 they will apply in full. Kazakhstan adopted Law No. 230-VIII "On Artificial
Intelligence" (signed 17 November 2025, in force 18 January 2026): the owner of a system classifies it as minimal,
medium or high risk, users may ask what data a decision was based on, and synthetic content must be labelled. For this
project: keep the model card and fairness report current, label every synthetic Stage 2 day, and be able to explain
any type the API returns.

**Edge AI.** The deployed model is tiny: a standard scaler and three centres, about 240 numbers. A prediction scales
the 48 shares and computes three 48-dimensional distances, a few hundred arithmetic operations that even a
microcontroller can do. A counter at a taxi rank or a sensor at a bus stop could build its own hourly profile,
classify it and compute its own drift statistic (Stage 4's per-zone PSI). Only the type and an alarm would leave the
device, never single trips. The price is harder updates: every device needs each new model version, so Stage 4's
versioning and rollback plan matters even more.

**Explainability.** KMeans is easy to explain: the API returns the distance to each type. The forecaster needs more.
SHAP values would show which inputs drove a forecast, but the most important explanation is *uncertainty*: a
dispatcher should see that in the quietest, poorest zones even a perfect forecaster's hourly errors add up to about
91% of the trips, and that a daily plan is far more reliable (poor-rich WAPE gap 0.068 per day instead of 0.513 per
hour). Explanations should also say what the data cannot see: app-based rides, walking and buses.

**What stays the same.** Foundation models, laws and edge devices all work on the data they are given. Street Bump
taught Boston that a quiet map can mean "no sensors" rather than "no problems". In 2030 I would still start an Almaty
version the same way: with a null model, a noise floor and a list of the districts the data cannot see.

<div style="font-size:8.5pt; line-height:1.3" markdown="1">

**References.** Ansari, A. F. et al. (2024). Chronos: Learning the Language of Time Series. *TMLR*. Das, A., Kong, W.,
Sen, R., Zhou, Y. (2024). A decoder-only foundation model for time-series forecasting. *ICML*. Regulation (EU)
2024/1689 (AI Act), Annex III. Regulation (EU) 2026/1744 (Digital Omnibus on AI), *Official Journal* L, 24 July 2026.
Law of the Republic of Kazakhstan No. 230-VIII "On Artificial Intelligence" (17 Nov. 2025), summary by EY Kazakhstan,
December 2025. Project numbers: `results/stage2.json`, `results/stage3.json`, `results/stage4.json`.

</div>
