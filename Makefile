PY ?= python3
.PHONY: all full data features test baselines tabpfn plots clean

# `make all` rebuilds data and features, runs the free baselines, and remakes the
# plots from cached TabPFN predictions in results/. `make full` also re-calls the
# Prior Labs API (needs TABPFN_ACCESS_TOKEN; costs credits).
all: data features test baselines plots
full: all tabpfn plots

data:
	$(PY) src/download.py --config config.yaml
features: data
	$(PY) src/build_features.py --config config.yaml
test:
	$(PY) -m pytest -q tests/
baselines:
	$(PY) src/run_experiments.py --final --models climatology persistence --sizes 100000
	$(PY) src/run_experiments.py --final --models lightgbm lightgbm_es2022 --sizes 100000 1000000 10000000 20000000 --seeds 0 1 2
	$(PY) src/run_experiments.py --final --models lightgbm --sizes 100000 1000000 --feature-set no_climn
	$(PY) src/current_winter.py --models lightgbm --rungs cur0 cur100k hist100k cur10M
tabpfn:
	$(PY) src/run_experiments.py --final --results results/results_tabpfn.csv --models tabpfn4 --sizes 100000 --seeds 0 1 2
	$(PY) src/run_experiments.py --final --results results/results_tabpfn.csv --models tabpfn4 --sizes 1000000 --seeds 0 1
	$(PY) src/run_experiments.py --final --results results/results_tabpfn.csv --models tabpfn4 --sizes 10000000 --seeds 0
	$(PY) src/run_experiments.py --final --results results/results_tabpfn2.csv --models tabpfn35 --sizes 100000 --seeds 0 1 2
	$(PY) src/run_experiments.py --final --results results/results_tabpfn2.csv --models tabpfn35 --sizes 1000000 --seeds 0
	$(PY) src/run_experiments.py --final --results results/results_tabpfn2.csv --models tabpfn4 --sizes 100000 1000000 --feature-set no_climn
	$(PY) src/current_winter.py --models tabpfn4 --rungs cur0 cur100k hist100k
	$(PY) src/current_winter.py --models tabpfn4 --rungs cur10M --dates 2024-12-01 2024-12-18 2025-01-15
plots:
	$(PY) src/analyze.py
	$(PY) src/analyze.py --cw
	$(PY) src/plot_versions.py
	PYTHONPATH=src $(PY) src/plot_tufte.py
	$(PY) src/plot_how_it_works.py
clean:
	rm -rf data results/dev
