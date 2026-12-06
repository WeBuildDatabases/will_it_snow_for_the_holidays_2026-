# Video script: "Will it snow where you are on Christmas?" (about 3 minutes)

Narration runs at about 150 words a minute, about 440 words in total. Screen cues name
sections of the results page. Written to record on Dec 6, before the Christmas forecast
map exists.

---

### 0:00–0:20 · The question
**On screen:** the page's top section. Play the 15-second snow animation, then open "Find your area" and pick a state.

> "Will there be snow on the ground where you are on Christmas? TabPFN-4 is a new AI model for tables of data, and its big new trick is learning from ten million examples at once. So we gave it every weather station in the US and Canada, and asked: does more data make it a better snow forecaster?"

### 0:20–0:50 · How it works
**On screen:** "How TabPFN-4 made one real forecast". Move slowly left to right: the snow timeline, then panels 1, 2 and 3.

> "Here's one real forecast. Minneapolis, December 18, 2024. The ground is bare. TabPFN-4 sees only what the station measured, plus past days with what happened a week later. It wasn't trained on our data. It reads the examples on the spot, the way you'd glance at a table of past cases. Its answer: an 81% chance of snow on Christmas Day. A storm hit the next day, and there were three inches on the ground."

### 0:50–1:05 · Keeping ourselves honest
**On screen:** the gap tile ("+0.011") and the line about writing down our tests in advance.

> "Before seeing any results on our test winter, we wrote down exactly what we'd measure and what would count as success. Then we tested on a winter no model had seen."

### 1:05–1:45 · The aha moment
**On screen:** "What we found". Highlight the red TabPFN-4 line climbing, then the "Here's why" box.

> "We expected more data to help. It didn't. With ten million past days, TabPFN-4 made about 11% more error than with a hundred thousand. That was our aha moment, and it isn't about the tool. Every winter is different. Millions of days from old winters are full of quirks that won't happen again, so more of them pulls the model toward the past. The usual method, LightGBM, fails the same way unless it's stopped early. And what did help? This winter's own reports. The freshest data beat the biggest data."

### 1:45–2:20 · Where TabPFN-4 would shine
**On screen:** the "TabPFN-4 against the usual approach" table, then the "In short" line under it.

> "So where would ten million rows pay off? Problems where the past looks like the future. How strong a new material is, from its recipe: the chemistry doesn't change each year. Which parts on a factory line will fail inspection, while the process stays the same. Medical or lab tables, where a few thousand well-measured cases are all you have. TabPFN-4 is at its best on small and medium tables like these, and with steady data, more rows should finally help."

### 2:20–2:45 · Christmas 2026
**On screen:** "Daily forecasts: did they come true?", scroll the scorecard, then back up to the map.

> "And it's live. Every morning, TabPFN-4 makes a fresh forecast for every station, and a week later each station's own report says whether it was right. The first results arrive on December 11. On December 21, this map becomes our real Christmas forecast, made with data up to December 18. Until then, it shows how often each place has been white at Christmas."

### 2:45–3:00 · Limits and rerun
**On screen:** "What it can't see", then a terminal running `make all` and the repo link.

> "It's one test winter, and the model can't see weather forecasts, so a surprise storm is invisible to it. The lesson: more data only helps if it looks like what you're predicting. Everything here reruns with one command."

---

**Recording notes**
- Record at 1080p and keep each visual up for at least 4 seconds.
- Keep the chart on screen while the 11% figure is read.
- The three "shine" examples are suggestions, not things we tested. Don't put numbers on them.
- Don't show API keys or the `.env` file.
