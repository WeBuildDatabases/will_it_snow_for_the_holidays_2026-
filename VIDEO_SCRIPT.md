# Video script: "Will it be a white Christmas?" (about 3 minutes)

Narration runs at about 150 words a minute, for about 430 words in total. Lines marked
[after 21 Dec] are filled in once the final forecast exists.

---

### 0:00–0:20 · The question
**On screen:** the preview map, full screen. Zoom slowly from the whole continent to the Great Lakes and the Rockies.

> "Will there be snow on the ground for Christmas? It depends on very local things: a mountain, a lake, a cold valley. TabPFN-4 can learn from ten million rows at once, ten times more than TabPFN-3.5. So we asked: if the model can see every weather station in the US and Canada, across nineteen winters, does it forecast snow better?"

### 0:20–0:50 · Data and setup
**On screen:** the pipeline as text boxes: NOAA GHCN-Daily → DuckDB → 16M station-days → TabPFN-4 API. Then the Setup section of the results page.

> "The data is NOAA's daily station records, public and free. DuckDB turns 68 million readings into 16 million station-days. The question for each one: will there be at least an inch of snow on the ground a week from now? We train on 2004 to 2023 and test on the 2024-25 winter, which no model sees. Ten percent of stations are held out completely. We compare 100 thousand, 1 million and 10 million training rows, all on the hosted API, timing fit and predict separately."

### 0:50–1:15 · Keeping ourselves honest
**On screen:** `tests/test_no_leakage.py` passing; the PREREGISTRATION.md commit hash; the Deviations heading.

> "Along the way we caught two problems. One feature quietly included each row's own answer, and some stations skip reporting zero snow. We fixed both, added tests that check no feature looks past the forecast cutoff, and committed our metrics and decision rules before touching the test winter. Every change after that is listed in the repo."

### 1:15–1:55 · The result
**On screen:** the scaling chart. Highlight the TabPFN-4 line rising. Then the Brier box, then the snow-frequency bar chart.

> "Here's the result. We score with the Brier score, where zero is perfect and lower is better. At 100 thousand rows TabPFN-4 scores 0.100. At a million, 0.107. At ten million, 0.112. More rows made it worse, and the confidence interval is nowhere near zero. LightGBM stays flat. Why? Extra rows from past winters let the model learn patterns that belong to those winters, and it becomes over-confident on a new one. The loss is biggest at stations where snow is a toss-up."

### 1:55–2:20 · TabPFN-3.5 vs 4
**On screen:** the 3.5 vs 4 chart with its dotted "3.5 limit" line, then the cost table.

> "Against TabPFN-3.5 on the same samples, 3.5 was slightly more accurate, but TabPFN-4 predicted twenty times faster at a million rows: 105 seconds against 36 minutes. Only version 4 can reach ten million. And one practical surprise: at ten million rows, the actual charge was about three times the cost estimate, and we hit the daily usage limit. Check real charges, not just estimates."

### 2:20–2:45 · The forecast that matters
**On screen:** the current-winter results, then the 2026 map. [after 21 Dec: swap the preview for the TabPFN-4 forecast map]

> "A real forecaster on the eighteenth of December knows this winter's weather so far. Giving the model the current winter helps. [after 21 Dec: result of the 10M history runs]. And here's our forecast for Christmas 2026, made with data through the eighteenth. [after 21 Dec: one sentence on where it says snow is likely]."

### 2:45–3:00 · Caveats and rerun
**On screen:** the terminal running `make all`; the repo URL.

> "Caveats: one test winter, one seed at ten million rows, and remote hardware we can't see. Everything reruns with one command, and the results page and repo have every number. Ten million rows is real capacity. On this problem, the winter you're in mattered more than the winters you've seen."

---

**Recording notes**
- Record the screen at 1080p and keep each visual up for at least 4 seconds.
- Keep the Brier box on screen while the numbers are read out.
- Don't show API keys or the `.env` file.
