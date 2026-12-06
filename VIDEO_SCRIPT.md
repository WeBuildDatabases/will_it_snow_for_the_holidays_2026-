# Video script: "Will it be a white Christmas?" (about 3 minutes)

Narration runs at about 150 words a minute, for about 450 words in total. Lines marked
[after Dec 21] are filled in once the final forecast exists.

---

### 0:00–0:20 · The question
**On screen:** the preview map, full screen. Zoom slowly from the whole continent to the Great Lakes and the Rockies.

> "Will there be snow on the ground for Christmas? TabPFN-4 is a new AI model for tables of data, and it can learn from ten million examples at once, ten times more than the version before. So we asked: if it sees every weather station in the US and Canada, across nineteen winters, does it forecast snow better?"

### 0:20–0:50 · Data and setup
**On screen:** the pipeline as text boxes: NOAA station records → 16 million station-days → TabPFN-4. Then the "How TabPFN-4 made one real forecast" graphic on the results page.

> "The data is the US weather agency's daily station records, public and free. The question for each: will there be at least an inch of snow on the ground a week from now? We test on the 2024–25 winter, which no model has seen. TabPFN-4 works differently from most models. Its makers trained it in advance on millions of made-up practice tables, so it already knows how to learn. We just hand it examples, past days with what happened next, along with new days to answer, and it reads them together."

### 0:50–1:10 · Keeping ourselves honest
**On screen:** `tests/test_no_leakage.py` passing; the PREREGISTRATION.md commit hash.

> "We added automatic checks that nothing peeks at the future, and wrote down our tests and what would count as success before seeing any TabPFN results on the test winter."

### 1:10–1:55 · The result
**On screen:** the "How a forecast is graded" card with its three-row example. Then the chart, highlighting the red TabPFN-4 line rising.

> "Each forecast is a chance of snow. Say 90% and it snows: a tiny penalty, 0.01. Say 70% and it doesn't: a big one, 0.49. Average that over 200 thousand forecasts and you get an error score. Lower is better. With 100 thousand examples, TabPFN-4 scores 0.100. With ten million, 0.112: about 11% more error. We repeated it on fresh random samples and got the same answer, so it isn't luck. LightGBM, the long-established method, stayed flat. Here's why: every winter is different. Millions of days from old winters include quirks that won't happen again. That's part of the weather-forecasting challenge, not a problem with the tool. LightGBM gets worse in the same way if it isn't stopped early."

### 1:55–2:15 · TabPFN-3.5 vs 4
**On screen:** the TabPFN-3.5 vs 4 table, then the cost table.

> "The older TabPFN-3.5 was a bit more accurate at the sizes both can handle, and it gets worse with more examples too. But TabPFN-4 was about twenty times faster: 105 seconds against 36 minutes."

### 2:15–2:45 · The forecast that matters
**On screen:** the daily scorecard, then the 2026 map. [after Dec 21: swap the preview for the TabPFN-4 forecast map]

> "A real forecaster on December eighteenth knows this winter's weather so far. Adding this winter's reports helped. Adding ten million rows of older winters on top made it worse again. So since December 6, the model has made a forecast for every station each morning, and checked it a week later. And here's our forecast for Christmas 2026, made with data through the eighteenth. [after Dec 21: one sentence on where it says snow is likely]."

### 2:45–3:00 · Limits and rerun
**On screen:** the terminal running `make all`; the repo URL.

> "Limits: it's one test winter, and the model sees only what stations measured, not weather forecasts, so a surprise storm is invisible to it. The lesson: more data only helps if it holds the signal you need. Here, the winter you're in mattered more than all the winters before it."

---

**Recording notes**
- Record the screen at 1080p and keep each visual up for at least 4 seconds.
- Keep the grading example on screen while the numbers are read out.
- Don't show API keys or the `.env` file.
