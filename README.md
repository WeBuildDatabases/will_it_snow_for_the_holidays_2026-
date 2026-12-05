# Will It Be a White Christmas? TabPFN-4 at 10M rows

Entry for Prior Labs' Advent of TabPFN-4, Door 01 ("Go Big with TabPFN-4"). **Work in progress.**

Will there be at least an inch of snow on the ground a week from now? Across every
US and Canadian weather station in NOAA GHCN-Daily, we test whether training
TabPFN-4 on 10M station-days predicts this better than training on 100k or 1M, and
where the gain comes from.

- **Pre-registration:** [PREREGISTRATION.md](PREREGISTRATION.md), committed before any TabPFN model was scored on the test sets. Commit hash: _added after commit_.
- **Data:** NOAA GHCN-Daily on AWS Open Data (public domain), Parquet layout. Menne et al. (2012), doi:10.1175/JTECH-D-11-00103.1.

## Run it

```bash
pip install -r requirements.txt
make all     # data, features, leakage tests, baselines, plots (no API calls)
export TABPFN_ACCESS_TOKEN=...   # your Prior Labs key; never commit it
make full    # also re-runs the TabPFN models (uses API credits)
```
