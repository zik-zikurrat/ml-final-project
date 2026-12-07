# Case study: Boston's Street Bump and the bias of "found" data

**What happened.** Street Bump was a smartphone app built by Boston's Mayor's Office of New Urban Mechanics. A first
version came out in 2011 (MIT Technology Review, 2011) and the office ran the project until 2014 (City of Boston).
While a resident drives, the phone's accelerometer feels every jolt and the GPS records where; a bump reported by
several phones at the same place is flagged for Public Works. It found real problems: the city and the utilities fixed
1,250 sunken manhole covers (City of Boston).

**Why the data were biased.** Street Bump measured *where app users drive*, not *where the roads are bad*. In "The
Hidden Biases in Big Data" (Harvard Business Review, 1 April 2013), Kate Crawford used it as her main example of a
signal problem: smartphone ownership was lower in poorer parts of the city and among older residents, so those areas
sent fewer reports whatever the state of their streets (Crawford, 2013a, as summarised by Barocas, Hardt and
Narayanan). In 2013 only 56% of US adults owned a smartphone, and only 18% of people aged 65 and over (Pew Research
Center, 2013). If repair crews follow the reports, they go where the phones are: a quiet map means "few sensors", but
it is read as "few potholes".

**What the city did.** By Crawford's account, the office knew about the gap and worked with academics to close it
(Crawford, 2013b). One documented step helps: the app was first used by city inspectors, who drive in every
neighbourhood (Government Technology, 2012).

**The same trap in this project.** Taxi pickups are our Street Bump: they show where people *took a taxi*, not where
people *need to travel*.

- **The sensor is unevenly spread.** Manhattan has 88.0% of the 41.8 million taxi pickups of 2024, the Bronx 0.3%;
  app-based ride-hailing, common in the outer boroughs, is missing.
- **Quiet areas drop out by construction.** Stage 1 clusters only zones with at least 5,000 pickups a year. Of the 127
  dropped zones, 119 are in the outer boroughs, including all 20 Staten Island zones: grey on our map, like the
  streets that sent no bumps.
- **Errors follow the sensor.** The hourly forecast's WAPE is 0.927 in the poorest income quartile against 0.414 in
  the richest, yet even a perfect forecaster's hourly errors would add up to 91% of the trips there (noise floor
  0.911). The under-prediction follows place: outer-borough zones are under-predicted by about 18% whatever their
  income, rich Manhattan by 5.6%; as 85 of the 100 below-median-income zones are in the outer boroughs, the harm lands
  mostly on poorer areas.
- **Feedback.** Where cabs do not come, no pickup is recorded, so a dispatch system would send even fewer cabs.

**Lessons applied.** (1) Treat a missing signal as *unknown*, not *zero*: report errors with their noise floor and
flag small groups. (2) Add a source that covers every area by design: Boston had its inspectors; Almaty could use
transport-card validations, ride-hailing data or travel surveys. (3) Plan quiet zones in 3-hour or daily blocks: with
daily totals the poor-rich WAPE gap falls to 0.068 [0.030, 0.104]. (4) Monitor bias per area every week, with a person
deciding on corrections.

<div style="font-size:8.5pt; line-height:1.3" markdown="1">

**Sources checked.** Crawford, K. (2013a), "The Hidden Biases in Big Data", *Harvard Business Review*, 1 April 2013
(paywalled: I read the opening, and its Street Bump argument through Barocas, Hardt and Narayanan, *Fairness and
Machine Learning*, ch. 1, fairmlbook.org). Crawford, K. (2013b), "Think Again: Big Data", *Foreign Policy*, May 2013.
City of Boston, "Street Bump", boston.gov. Government Technology (21 Feb. 2012), "Boston Testing App for
Auto-Detecting Potholes". MIT Technology Review (13 May 2011), "Road Repair via Crowdsourcing". Pew Research Center (5
June 2013), "Smartphone Ownership 2013". Project numbers: `results/stage1.json`, `results/stage3.json`.

</div>
