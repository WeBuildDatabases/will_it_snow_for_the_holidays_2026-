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
	$(PY) src/run_experiments.py --final --models lightgbm --sizes 100000 1000000 10000000 20000000 --seeds 0 1 2
tabpfn:
	$(PY) src/run_experiments.py --final --models tabpfn4 --sizes 100000 1000000 10000000 --seeds 0 1 2
	$(PY) src/run_experiments.py --final --models tabpfn35 --sizes 100000 --seeds 0 1 2
	$(PY) src/run_experiments.py --final --models tabpfn35 --sizes 1000000 --seeds 0
plots:
	@echo "plots: coming next (src/plots.py)"
clean:
	rm -rf data results/dev
