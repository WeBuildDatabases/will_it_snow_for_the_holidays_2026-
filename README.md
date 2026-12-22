# Will It Be a White Christmas? Does more data help TabPFN-4?

Entry for Prior Labs' Advent of TabPFN-4, Door 01 ("Go Big with TabPFN-4").

**[Results page](https://webuilddatabases.github.io/will_it_snow_for_the_holidays_2026-/)** · **[Walkthrough video (about 3 minutes)](https://youtu.be/rgLN1q-yMfw)** · [15-second snow map animation](docs/white_christmas_web.mp4) · The Christmas 2026 forecast map went up on Dec 21: TabPFN-4's chance of snow on Christmas Day at 3,460 stations, from reports through Dec 18.

Will there be at least an inch (25 mm) of snow on the ground a week from now? We
predicted this for every US and Canadian weather station, using NOAA's daily station
records, and asked a simple question: does TabPFN-4 forecast better when it learns from
10 million past station-days instead of 100,000?

## What we found

**No. More past-winter examples made TabPFN-4 worse.** You might think a model would improve
as it learns from more past examples. But tested on an entire winter the models hadn't seen
before (2024–25), TabPFN-4's forecasts had about 11% more error when it learned from 10 million
past station-days than when it learned from 100,000. LightGBM, a long-established method we
compared it to, stayed the same.

**Here's why:** More *historical weather* examples made TabPFN-4 worse because every winter
is different. Snow patterns change from year to year, so millions of days from old winters
include quirks that won't happen again. This is just part of the weather-forecasting
challenge, not a problem with the tool itself. LightGBM also gets worse in the same way if it
isn't stopped early. This test doesn't say anything bad about TabPFN-4 for tasks where the
past is similar to the future.

- **It isn't luck.** We repeated the big run on a fresh random sample and got the same result. The likely range for the gap is well clear of zero.
- **It got worse everywhere:** snowy places, rarely snowy places, toss-up places (about a 50/50 chance), and stations it had never seen.
- **The older TabPFN-3.5 shows the same pattern,** and was slightly more accurate at the sizes both can handle. TabPFN-4 was much faster.
- **Our best explanation:** with millions of rows from 19 past winters, the model leans on similar-looking days from particular winters whose quirks don't repeat. LightGBM avoids this because it checks itself on a separate winter and stops learning in time.
- **What does help:** adding this winter's own reports so far. The Christmas map uses that setup.

We wrote down the tests and the bar for success before any TabPFN result on the test
winter existed (see [PREREGISTRATION.md](PREREGISTRATION.md)). Full numbers are in the
[technical appendix](#technical-appendix-for-judges).

## Will it snow where you are on Christmas? (forecast made Dec 21)

![Christmas forecast map](results/fig_forecast_map_2026.png)

- **Each dot is a weather station** that reported snow depth on December 18 (3,460 stations).
- **Blue shading** shows TabPFN-4's chance of at least 1 inch of snow on the ground on December 25, 2026. It uses station reports up to December 18, the newest day NOAA had fully posted, so it is a 7-day forecast. We made it once and won't change it.
- **Red ring:** the station already had at least 1 inch of snow on the ground on December 18.
- 44% of stations have a 50% or better chance. Data: `results/forecast_map_2026.csv`. The older history-only preview is in `results/fig_preview_map_2026.png`.

## How it works, in plain terms

**How TabPFN-4 made one real forecast.** Minneapolis–St Paul airport, forecast made on Dec 18, 2024 for Christmas Day, on a winter the model had never seen. The ground was bare; from the station's readings and 100,000 past examples TabPFN-4 said 81%. A storm dropped 5.5 inches the next day, and 3 inches were on the ground at Christmas. (The "20 most like today" panel is a simplified picture: TabPFN-4 weighs every example rather than counting neighbours.)

![How TabPFN-4 made one real forecast](results/how_it_works.png)

**What we predict.** For every weather station and every day, the model gives a chance that there will be at least 1 inch (25 mm) of snow on the ground 7 days later, such as 70%. It only sees what the station measured up to that day (snow depth, recent snowfall, rain, temperatures), plus where the station is and its usual snow rate for the time of year. A week later the station's own report gives the answer.

**How a forecast is graded.** After we know what happened, each forecast gets an error score (statisticians call this the Brier score). You take the difference between the predicted chance and what actually happened (snow counts as 1, no snow as 0), then square it. Lower scores are better, and 0 is perfect.

| Forecast | Penalty |
|---|---|
| Says 90%, snow | (0.9 − 1)² = 0.01 |
| Says 40%, no snow | (0.4 − 0)² = 0.16 |
| Says 70%, no snow | (0.7 − 0)² = 0.49 |
| **Average** | **0.22** |

Squaring the difference means that being confidently wrong is penalized the most. We average the scores over about 200,000 test forecasts. For comparison: always guessing 50% gives a score of 0.25, and just guessing each station's usual snow rate gives 0.123. TabPFN-4 scores 0.100 with 100,000 examples (about 19% less error than the simple guess), but 0.112 with 10 million (only about 9% less).

**How TabPFN-4 forecasts.** Most models, like LightGBM, are trained on your data: they study it over and over and build their own rules. TabPFN-4 skips that step. Like earlier TabPFN versions ([Hollmann et al., Nature 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)), its makers trained it once, in advance, on huge numbers of computer-generated practice tables, so it already knows how to learn from a table. To forecast, we send it two things at once: examples (past days, each with what happened a week later; these are the 100k, 1M or 10M rows) and questions (new days with no answer yet). It reads both together in one pass ([Prior Labs describes up to 10M rows of context in a single forward pass](https://www.marktechpost.com/2026/12/02/prior-labs-tabpfn-4-tabular-foundation-model-10-million-rows/)) and returns a chance of snow for each question. Nothing is stored; the examples work like notes it glances at before answering. Our best explanation for why more examples hurt: with 10M rows from 19 past winters, it leans on lookalike days from particular winters whose quirks don't repeat.

**TabPFN-4 against the usual approach, LightGBM.**

| | LightGBM | TabPFN-4 |
|---|---|---|
| What it is | A long-established standard for tables of data, and the usual yardstick | A PFN, or Prior-data Fitted Network: a neural network trained in advance on huge numbers of made-up practice tables, so it already knows how to learn from a new one |
| Method | Gradient boosting: it builds hundreds of small yes/no decision trees ("snow depth over 3 inches? below freezing?"), adding them one at a time, each fixing mistakes the earlier ones still make | A transformer, the same kind of neural network behind chatbots. It uses attention: it compares each question with the examples and gives the most similar ones the most say in its answer |
| How it uses our data | Trained from scratch on our examples, which takes minutes | Learning on the spot (in-context learning): no training. It reads the examples alongside the questions in one go, and keeps nothing afterwards |
| What stops it learning the wrong lessons | It keeps checking itself on a winter it isn't learning from, and stops adding trees when that check stops improving (early stopping) | Nothing we can adjust, so more examples from past winters can pull it toward their quirks |
| Result here | 0.095, the same from 100k to 15M examples | 0.100 with 100k, 0.112 with 10M |

In one line: TabPFN-4 has practiced learning so much that it can learn a table on the spot. That shines on small and medium tables. On this big task, where each winter behaves a little differently, the method that checks itself and stops in time did better.

**What it can't see.** The model only sees what stations have already measured: no weather forecasts, radar or storm tracks. A storm that hasn't arrived yet is invisible to it, so it can't foresee a surprise snowfall a week out; it reacts once snow is on the ground. Most of its skill comes from "snow that's there tends to stay", and most misses fall on the days snow arrives or melts. The general lesson: a model can only predict from the signals it is given, and more rows of the same signals can't add what they don't contain.

## Daily forecasts: did they come true?

From Dec 4 to Dec 21, each morning a scheduled run pulled NOAA's newest station reports (they
arrive a day or two late), and TabPFN-4 gave every reporting station a chance of snow on the
ground 7 days later. The last forecasts were made on Dec 21 (for Dec 25); since then the run
only grades them against what happened, through Jan 1. It learned from the last 3 weeks of this winter plus 100,000 example days
from past winters. When the day comes, the station's own report shows whether the guess
was right. Guesses are saved when made and never changed
(`results/scorecard/forecasts.csv`, built by `src/daily_forecast.py`).

This scorecard is a check on this entry's own TabPFN-4 forecasts. It is not the same
project as our separate Autofit "Snow Showdown" entry, which lives in its own repository
and asks a different question (does Autofit beat plain TabPFN-4 night after night?).

## Technical appendix (for judges)

**Words used below.**
- **Brier score:** the error score above, the average squared gap between forecast chance and outcome. Lower is better.
- **Seed:** one repeat run with a different random sample of examples.
- **95% CI:** confidence interval, the range the true gap very likely falls in, found by re-sampling stations or week-and-region blocks many times (a paired bootstrap).
- **Climatology:** the simple guess "this station's usual snow rate for this time of year". **Persistence:** "whatever was on the ground 7 days earlier".
- **Calibration / reliability:** whether a 70% forecast comes true about 70% of the time. **Resolution:** how well forecasts separate snowy days from bare ones.
- **Context rows / training rows:** the examples sent to TabPFN with each request.
- **Pre-registration:** writing down the tests and the success bar before seeing results.

### Headline (test winter 2024–25, pre-registered)

**On a new winter, more past-winter rows made TabPFN-4 worse, not better.**

| Model | 100k | 1M | 10M | Full pool (14.9M) |
|---|---|---|---|---|
| TabPFN-4 | **0.1000** ± 0.0011 (3 seeds) | 0.1071 ± 0.0004 (3 seeds) | 0.1117 ± 0.0008 (2 seeds) | n/a (API max 10M) |
| TabPFN-3.5 | 0.0969 ± 0.0003 (3 seeds) | 0.1059 | n/a (documented limit about 1M) | n/a |
| LightGBM (early stop on 2023–24) | 0.0949 | 0.0949 | 0.0946 | 0.0946 |
| LightGBM (early stop on 2022–23) | 0.0950 | 0.0949 | 0.0946 | 0.0946 |
| Climatology | 0.1230 | | | |
| Persistence (snow 7 days ago) | 0.1473 | | | |

All values are Brier scores (lower is better) on a fixed sample of 200k test rows.

- **TabPFN-4 at 10M vs 100k:** +0.0111 Brier averaged over 2 seeds. Seed 0: +0.0120 (95% paired bootstrap CI +0.0113 to +0.0127 by station, +0.0100 to +0.0142 by week × 5° region). Seed 1: +0.0102 (+0.0095 to +0.0108 by station, +0.0084 to +0.0119 by region). That fails the pre-registered "scale helps" rule.
- **Held-out stations:** the 729 stations never seen in training show the same pattern (0.1120 at 10M).
- **LightGBM** is flat across sizes. A 0.0003 gain at 10M is within noise when resampling by region.

![Brier vs training rows](results/tufte_scaling.png)

### TabPFN-3.5 vs TabPFN-4: what the 10× buys here

TabPFN-4's headline capability is context size: 10M rows against TabPFN-3.5's limit of
about 1M. On the same data and the same nested samples:

| Training rows | TabPFN-3.5 | TabPFN-4 | 4 minus 3.5 (95% CI, by station) |
|---|---|---|---|
| 100k (3 seeds) | 0.0969 | 0.1000 | +0.0030 (0.0028 to 0.0033) |
| 1M (seed 0) | 0.1059 | 0.1074 | +0.0014 (0.0011 to 0.0018) |
| 10M (2 seeds) | over its limit | 0.1117 | n/a |

- At the sizes both can run, TabPFN-3.5 is slightly but clearly better.
- TabPFN-4 is far faster to predict at 1M: 105 s against 36 min. The 3.5 run overlapped with another job, though, so treat the ratio as rough.
- TabPFN-4 is the only one that reaches 10M, and on this task 10M didn't help.
- Both versions lose accuracy with more past-winter rows in the same way.


#### Where it gets worse

The loss is broad. It is largest at stations with a medium snow frequency, where the
answer is least obvious, and smallest at stations where snow is rare.

![Brier at 100k, 1M and 10M by station snow frequency](results/tufte_terciles.png)

#### Why (diagnosed on the validation winter, before scoring test)

More rows from past winters let the model fit patterns specific to those winters, and
those patterns don't carry over to a new one.

- LightGBM shows the same failure when it has extra capacity. At 1M rows with early stopping removed, 90, 500 and 2,000 trees score 0.096, 0.103 and 0.110.
- LightGBM's early stopping protects it from this. TabPFN has no equivalent setting.
- The model gets sharper and over-confident as rows grow: the calibration slope falls from 0.70 to 0.55.
- Dropping the one feature that identifies the winter (`clim_n`) didn't fix it: 0.0995 at 100k and 0.1082 at 1M.

On test, the extra rows make TabPFN-4 both less calibrated and less able to separate
snowy from snow-free days. In the Brier decomposition below, lower reliability error
is better and higher resolution is better.

| Run | Reliability error | Resolution |
|---|---|---|
| TabPFN-4, 100k | 0.0035 | 0.1401 |
| TabPFN-4, 1M | 0.0053 | 0.1344 |
| TabPFN-4, 10M | 0.0074 | 0.1314 |
| LightGBM, 10M | 0.0013 | 0.1441 |

At 10M it under-forecasts snow in the low-probability bins and over-forecasts it in
the high ones.

![Reliability](results/tufte_reliability.png)

See [PREREGISTRATION.md](PREREGISTRATION.md), section D1.

### The operational forecast: current-winter context (D4)

A forecaster issuing on Dec 18 knows everything observed so far this winter. In this
setup, TabPFN-4's context is the current winter's rows up to the cutoff, plus 0,
100k or about 10M rows of history.

- **The current winter helps a little:** current winter + 100k history beats 100k history alone by 0.0028 Brier (CI 0.0014 to 0.0042, by region), on 4 of 6 issue dates.
- **Adding history on top of the current winter hurts on average:** current winter + 100k history is worse than the current winter alone by 0.0121 (CI 0.0030 to 0.0217), but helps at the Dec 18 cutoff by 0.037.
- **More history hurts here too:** current winter + 10M history is worse than current winter + 100k by 0.0133 (CI 0.0066 to 0.0213, by region), on all 3 issue dates tested (Dec 1, Dec 18, Jan 15). This is the only D4 contrast that passes the pre-registered same-sign rule.
- **The 2026 map** therefore uses current winter + 100k history, the best setting at the Dec 18 cutoff (0.1008, against 0.1140 with 10M and 0.1379 with the current winter alone).

### Post-hoc check: training only on days near Christmas (not pre-registered)

Asked on Dec 6: is the 10M loss caused by mixing November and March days into a Christmas forecast? We trained only on training-winter days from Dec 1 to Jan 10 (5.1M rows, so 10M isn't possible) and scored the 70,255 test rows in the same window (`src/window_test.py`, 2.33M credits, seed 0).

| Training rows | TabPFN-4, window only | TabPFN-4, full winter | LightGBM, window only | LightGBM, full winter |
|---|---|---|---|---|
| 100k | 0.1156 | 0.1104 | 0.1045 | 0.1031 |
| 5.1M (window) / 10M (full) | 0.1279 | 0.1206 | 0.1036 | 0.1023 |

More rows still hurt TabPFN-4: +0.0122 Brier (95% CI 0.0112 to 0.0133, by station). Narrowing to near-Christmas days made it worse at both sizes. So month mixing isn't the cause, which fits the explanation that the model learns quirks of individual past winters.

### What it cost and how long it took

TabPFN runs on Prior Labs' servers, and each run is paid for in credits. "Setup" is the
time to send the examples; "forecasting" is the time to get answers back, measured from
our side (their hardware isn't disclosed; our client was x86_64 with 4 CPUs and 16 GB RAM).

| Model and examples | Setup | Forecasting 283k days | Credits used |
|---|---|---|---|
| TabPFN-4, 100k examples | 2 s | 17 s | 0.3M |
| TabPFN-4, 1M examples | 4 s | 1 min 45 s | 3.2M |
| TabPFN-4, 10M examples (run 1) | 26 s | 52 min | 3.2M to 5.2M* |
| TabPFN-4, 10M examples (run 2, run alone) | 23 s | 52 min | 3.2M |
| TabPFN-4, this winter + 10M past examples (each of 3 runs, 44k days forecast) | 14 to 27 s | 25 to 41 min | 2.2M |
| TabPFN-3.5, 100k examples | 1 s | 1 min 49 s | about 0.3M* |
| TabPFN-3.5, 1M examples | 3 s | 36 min | 3.2M to 5.2M* |
| LightGBM on our own computer, 100k / 1M / 10M / 14.9M examples | 6 s / 14 s / 2 min / 3 min | under 1 s | free |

- Every charge matched Prior Labs' own estimate, except the starred runs.
- *Two big runs overlapped, so their bills couldn't be told apart: together they cost 8.4M credits against an estimate of 6.5M. Run alone, the second 10M run cost exactly its 3.2M estimate, so the overlap most likely caused the extra. The TabPFN-3.5 timings were also taken while another job was running. One further run was lost to a machine restart after 2.2M credits were charged.
- We can't tell whether the API samples down very large example sets, so we describe the 10M runs as "10M rows submitted". Forecasting time does grow with the number of examples.

### Honest caveats

- **Seeds:** there are two seeds at 10M and three at 1M. TabPFN-4 10M seed 1 and 1M seed 2 were added on Dec 6 after Prior Labs raised the quota (deviation D7), and are reported whatever they showed. At 100k the three seeds range over 0.0022, far smaller than the 0.011 gap.
- **Test winter:** before pre-registration, the free baselines (not TabPFN) were scored once on the test winter during debugging. This is disclosed in the pre-registration.
- **Labels:** stations that skip zero snow-depth reports inflate the snow rate. We keep station-winters that report snow depth on at least 80% of their precipitation days. The positive rate (about 40%) still varies by network.
- **Changes after pre-registration:** the current-winter arm, the `no_climn` arm and the second LightGBM were added after seeing validation results and before any test scoring. All are listed in the pre-registration's Deviations section.

## Run it

**You need:** Python 3.11 or newer, about 3 GB of free disk (the NOAA download is about
2.2 GB), and internet access. No API key is needed to reproduce every number and chart.

```bash
git clone https://github.com/WeBuildDatabases/will_it_snow_for_the_holidays_2026-.git
cd will_it_snow_for_the_holidays_2026-
pip install -r requirements.txt
make all
```

`make all` runs these steps, each of which also works on its own:

| Step | What it does | Output |
|---|---|---|
| `make data` | Downloads NOAA GHCN-Daily station records (public, no account) | `data/raw/` |
| `make features` | Builds one row per station-day, using only data from 7+ days earlier | `data/features.parquet` |
| `make test` | Checks that no feature can see the future | pytest report |
| `make baselines` | Runs the free comparisons: usual snow rate, last week's snow, LightGBM | `results/results.csv` |
| `make plots` | Scores everything, including the cached TabPFN predictions in `results/preds/`, and draws every chart | `results/*.png`, summary tables |

**Re-running TabPFN itself (optional, costs credits).** Get a key from
[Prior Labs](https://priorlabs.ai), keep it in an environment variable (never in a file),
then:

```bash
export TABPFN_ACCESS_TOKEN=your-key-here
make full      # make all, plus the base-seed TabPFN-4 and TabPFN-3.5 runs (about 25M credits)
```

`make full` reruns the base seeds of each size. The extra seeds reported above were run
with the same script and a different `--seeds` list (for example
`python src/run_experiments.py --final --results results/results_tabpfn.csv --models tabpfn4 --sizes 1000000 --seeds 2`).

**The daily forecasts** (the scorecard on the results page):

```bash
python src/daily_forecast.py --estimate   # how many credits today's run will cost
python src/daily_forecast.py --refresh    # fetch the newest NOAA data, forecast, score
```

This writes `results/scorecard/scorecard.json`. The page reads its own copy,
`site/scorecard.json`, so copy the new file there (`cp results/scorecard/scorecard.json site/`)
to see the latest forecasts. To view the page locally, run `python -m http.server -d site` and open http://localhost:8000.

**The public results page** (`docs/`, served by GitHub Pages) is a copy of `site/` from the
`results-draft` branch, where the daily run commits, built by `python src/build_public_page.py`.
It loads `scorecard.json`, `map_2026.json` and `borders.json` live from that branch, so it shows
each day's forecasts without a rebuild; the copies in `docs/` are a fallback.

- **Pre-registration:** commit `707e699`, with deviations in `34048e2`. Both were committed before any TabPFN model was scored on test.
- **Data:** NOAA GHCN-Daily on AWS Open Data (public domain). Menne et al. (2012), doi:10.1175/JTECH-D-11-00103.1.

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).
The NOAA GHCN-Daily data is public domain, and the map borders come from Natural Earth
(public domain). The results page embeds the Libre Caslon Text and Pinyon Script fonts,
which are under the SIL Open Font License 1.1.
