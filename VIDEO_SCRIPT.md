# Video script (about 3 minutes), draft

**0:00–0:30. The question.**
"Will there be snow on the ground for Christmas? It depends on very local things:
elevation, lake effect, cold valleys. TabPFN-4 can learn from 10 million rows at once.
So we gave it every weather station in the US and Canada across 19 winters, and asked
whether seeing all of it makes the forecast better."
*Visual: station map, then a counter going from 100k to 10M rows.*

**0:30–1:15. Data and pipeline.**
"NOAA GHCN-Daily, public domain. DuckDB turns 68M daily readings into 16M station-days
of features, using only data from at least 7 days before the date we predict. Tests
check that nothing leaks. We committed our metrics and decision rules before scoring
the test winter."
*Visual: the Makefile, a DuckDB query, the pre-registration commit.*

**1:15–2:15. The result.**
"On the 2024-25 winter, TabPFN-4 at 100k rows scored a Brier of 0.100. At 1M it scored
0.107, and at 10M, 0.112. More rows made it worse. LightGBM stayed flat. The cause:
extra rows from past winters let the model learn patterns that belong to those winters,
and it becomes over-confident. The loss is biggest at stations where snow is a toss-up."
*Visual: fig_scaling, fig_terciles, fig_reliability.*

**2:15–2:50. The forecast that matters.**
"A real forecaster on 18 December knows this winter's data so far. Adding the current
winter helps. Here's what history at 10M adds on top, and our 2026 white-Christmas map,
frozen on 21 December."
*Visual: the current-winter results and the 2026 map. Fill in after the remaining runs.*

**2:50–3:00. Caveats.**
"One seed at 10M, a single test winter, and remote hardware. The full write-up and
`make all` are in the repo."
