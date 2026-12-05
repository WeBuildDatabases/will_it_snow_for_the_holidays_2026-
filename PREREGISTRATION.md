# Pre-registration: does training on 10M rows help where snow is rare?

Written 5 Dec 2026, before any TabPFN model is scored on the held-out test sets.
The commit hash of this file is quoted in the README. Any later change to this
file is listed under "Deviations" at the end, with a reason.

## Question

For US and Canadian weather stations, does TabPFN-4 trained on 10M station-days
predict snow on the ground 7 days ahead better than the same model trained on 100k
or 1M? Where does any gain come from? Is it a scale effect, or simply TabPFN-4
being better than a gradient-boosted tree (LightGBM, fixed and untuned) at the same size?

## Data

- **Source:** NOAA GHCN-Daily, the Parquet files in s3://noaa-ghcn-pds, downloaded 5 Dec 2026.
- **Stations:** US and Canada, any network. Rows with a non-blank quality flag are dropped.
- **Completeness filter:** some stations skip zero snow-depth reports. A station-winter is kept only if it reports snow depth (SNWD) on at least 80% of the days it reports precipitation, and on at least 30 days in total. Station-winters with no precipitation reports pass automatically. The filter looks at the whole winter, so for the live 2026 map it is applied to the station's previous winter.
- **Window and target:** each winter runs 15 Nov to 15 Mar. A target row is a station-day T in that window with SNWD reported.
- **Lead:** 7 days. Every weather feature uses only observations dated on or before T-7. Point lags are taken at exactly T-7, T-8 and T-11. The 7-day window ends at the station's latest report on or before T-7, and its age is a feature. This was chosen because GHCN publishes with a lag of 2 to 5 days, and the 2026 map is frozen on 21 Dec. `tests/test_no_leakage.py` checks it.

## Splits (by time, never random)

| Set | Rows | Use |
|---|---|---|
| Train pool: winters 2004-05 to 2022-23, seen stations | 14.93M | Training samples |
| Validation: winter 2023-24, seen stations | 768k | Development and LightGBM early stopping |
| **Test:** winter 2024-25, seen stations | 200k fixed sample of 758k | Primary evaluation |
| **Unseen:** winter 2024-25, held-out stations | 82.7k (all) | Generalisation to new locations |

Held-out stations are the 10% with `md5_number(ID) % 10 == 0`. They never appear in
training or validation, and they get no station climatology. A station's first winter
also has no climatology, so the training data includes rows like these.

## Task, features and models

- **Primary task:** classification, SNWD ≥ 25 mm at T.
- **Secondary task:** regression, SNWD in mm. TabPFN-4 uses `presets="zero_inflated"`.
- **Features (21):** latitude, longitude, elevation; day of year (sin and cos); SNWD at T-7, T-8 and T-11; over the 7 days ending at T-7, the SNWD maximum, snowfall sum, precipitation sum, mean TMAX, mean TMIN, frost-day count, and observation counts for TMIN, PRCP and SNOW; the age of that 7-day window; days since the last SNWD report; and station climatology (snow-cover rate within ±15 days of the same day of year, from the station's earlier training winters) with its row count.
- **Excluded features:** `network` (it is a proxy for the label) and `year` (out of range at test time).

| Model | Training sizes | Seeds |
|---|---|---|
| TabPFN-4 (client default, tabpfn-client 0.11.4) | 100k, 1M, 10M (3M once, as a subsampling check) | 3 at 100k, 1M and 10M |
| TabPFN-3.5 (`model_path="v3.5_default"`) | 100k, 1M | 3 at 100k, 1 at 1M |
| LightGBM (fixed, untuned parameters; early stopping on validation) | 100k, 1M, 10M, full pool (14.9M) | 3 at every size |
| Climatology baseline | — | — |
| Persistence baseline (SNWD at T-7 ≥ 25 mm; falls back to climatology when missing) | — | — |

LightGBM's early stopping uses validation labels (2023-24) that TabPFN never sees. This
gives LightGBM a small advantage, and it is disclosed here.

Training samples are nested: a seed fixes one permutation of the train pool, and
each size takes the first n rows of it, so every larger sample contains the smaller ones.

## Metrics

- **Primary:** Brier score on the test set, for classification.
- **Co-primary:** Brier score on "marginal" rows, defined from features only: 0 < SNWD at T-7 < 100 mm. These are the rows where snow cover is thin enough to come or go within a week.
- **Secondary:** log loss, ROC AUC, accuracy at 0.5. One reliability diagram, with the Brier decomposition into reliability, resolution and uncertainty. The paired difference between TabPFN-4 and LightGBM at 10M. For regression: RMSE, MAE, and MAE on days with snow.
- **Descriptive only:** Brier score on "changed" rows, where the ≥25 mm state at T differs from the state at T-7. This conditions on the label, so it is not a proper score. Rows with SNWD missing at T-7 are excluded.
- **Logged per run:** fit and predict wall-clock (measured separately, from the client side; the API hardware is remote and not disclosed), client hardware, estimated cost, and the credits actually charged.

## Slices (where does scale help?)

Each slice is reported for the test set, comparing 100k, 1M and 10M:

1. **Headline:** station snow-frequency tercile (rare, medium, common), based on each station's snow-cover rate over all its training-winter rows. Stations with no training winters are a fourth group.
2. Elevation band: <500 m, 500–1500 m, >1500 m.
3. Station density: the station's row count in the 100k sample vs the 10M sample.
4. Network: USC, US1, USS, CAN, USW, CA1. Reported because the base rate differs a lot between networks.

## Uncertainty

- 95% CIs come from a paired bootstrap with 1,000 resamples, run two ways. One resamples stations. The other resamples (ISO week × region) blocks, where region is a 5° lat/lon cell, because one winter's storms are shared across many stations.
- Differences between sizes are paired: every model is scored on the same test rows, and the bootstrap resamples the per-row difference.
- Seed-to-seed spread at 100k and 1M is reported alongside the CIs.

## How results will be read

- **Comparison:** primary Brier on the test set, between nested samples with the same seed (10M vs 100k, and 10M vs 1M), averaged over the 3 seeds.
- **"Scale helps":** Brier(10M) − Brier(100k) < 0, with a 95% CI below 0 under both bootstrap schemes. The difference must also be larger than the seed-to-seed spread at 10M.
- **"Scale helps beyond LightGBM":** TabPFN-4's Brier reduction from 100k to 10M is larger than LightGBM's over the same range, again with a CI that excludes 0.
- **Plateau:** if 1M and 10M are statistically indistinguishable, we report a plateau.
- Every result is reported, including any where LightGBM, persistence or climatology wins, and any plateau.

## Checks before the 10M run

- Prior Labs' cost estimate is identical for 1M, 3M and 10M training rows (3.24M credits at 283k evaluation rows). Before treating 10M as "10M in context", compare the actual charge and fit time at 1M and 3M, and check the docs or ask Prior Labs whether large fits are subsampled.
- If subsampling can't be ruled out, the claim becomes "10M rows submitted", not "10M rows in context". If 1M and 10M predictions are nearly identical, that is reported as a plateau or possible subsampling. Whatever is found goes in the README.

## Budget

There are 50M credits until 1 Jan 2027. A 100k run cost 189k credits for 200k validation predictions, which matched the estimate. On current estimates:

| Runs | Credits |
|---|---|
| TabPFN-4 classification (9 runs, plus 3M once) | about 23M |
| TabPFN-3.5 classification | about 4.1M |
| TabPFN-4 regression (1 seed: 100k, 1M, 10M) | about 6.8M |
| 2026 live map | about 3.3M |
| **Total** | **about 38M**, leaving about 12M for retries |

If quota runs short, cut in this order: the 3M rung, regression, the density slice,
then 10M seeds 2 and 3. Never cut the TabPFN-3.5 comparison, the baselines, or the CIs.

## Disclosures

- Before this pre-registration, the climatology, persistence and LightGBM baselines (not TabPFN) were scored once on the 2024-25 test set during pipeline debugging. Development has used the validation winter since then. Nothing was tuned on those test numbers.
- The 2026 Christmas map is a forecast frozen on 21 Dec from data published by then. It is labelled unverified, and it is not scored in the submission.

## Deviations

(none yet)
