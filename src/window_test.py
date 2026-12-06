"""Near-Christmas window test (post-hoc, requested 6 Dec 2026; not pre-registered).

Question: does more history still hurt TabPFN-4 when training rows come only from days
near the forecast date (1 Dec to 10 Jan) instead of the whole 15 Nov to 15 Mar window?

Train: training-winter rows whose target date falls in 1 Dec to 10 Jan.
Eval: the fixed 200k test sample, restricted to the same calendar window.
Sizes: 100k and the whole windowed pool (it holds fewer than 10M rows).
Also scores the existing full-window predictions on the same test rows, at no cost.

Usage: python src/window_test.py --estimate   (cost estimate only, no API fit)
       python src/window_test.py --models lightgbm tabpfn4 --sizes 100000 0
       (size 0 means the whole windowed pool)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from run_experiments import FEATURES, fit_predict, hardware, load, nested_sample  # noqa: E402

OUT = Path("results/window_test.jsonl")
PREDS = Path("results/preds_window")


def doy(sin, cos):
    return (np.arctan2(sin, cos) / (2 * np.pi) * 365.25) % 365.25


def in_window(d):
    # 1 Dec is day 335 (334.5 allows for leap years); 10 Jan is day 10.
    return (d >= 334.5) | (d <= 10.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", default=["tabpfn4"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[100000, 0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    train, evals, val = load(cfg, ["test"])
    tr_w = train[in_window(doy(train.doy_sin, train.doy_cos))].reset_index(drop=True)
    te = evals["test"]
    te_w = te[in_window(doy(te.doy_sin, te.doy_cos))].reset_index(drop=True)
    val_w = val[in_window(doy(val.doy_sin, val.doy_cos))].reset_index(drop=True)
    print(f"train pool {len(train):,} -> window {len(tr_w):,}; test {len(te):,} -> window {len(te_w):,}")

    if a.estimate:
        os.environ.setdefault("TABPFN_TOKEN", os.environ.get("TABPFN_ACCESS_TOKEN", ""))
        from tabpfn_client.cost import estimate_cost
        for n in a.sizes:
            tr = nested_sample(tr_w, n or len(tr_w), a.seed)
            c = estimate_cost(tr[FEATURES], te_w[FEATURES], model_version="v4").estimated_cost
            print(f"estimate n={len(tr):,}: {c:,.0f} credits")
        return

    PREDS.mkdir(parents=True, exist_ok=True)
    y = te_w.y_snow.to_numpy()
    for model in a.models:
        for n in a.sizes:
            tr = nested_sample(tr_w, n or len(tr_w), a.seed)
            key = f"{model}_window_{len(tr)}_{a.seed}"
            if OUT.exists() and key in {json.loads(l)["key"] for l in open(OUT)}:
                print("skip", key); continue
            print("run", key, flush=True)
            preds, info = fit_predict(model, "cls", tr, val_w, {"test": te_w}, a.seed, cfg)
            p = np.clip(preds["test"], 1e-6, 1 - 1e-6)
            pd.DataFrame({"ID": te_w.ID, "t": te_w.t, "pred": p}).to_parquet(PREDS / f"{key}.parquet")
            row = dict(key=key, model=model, train="window", n_train=len(tr), seed=a.seed,
                       n_eval=len(te_w), brier=float(np.mean((p - y) ** 2)), hardware=hardware(),
                       **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in info.items()})
            print({k: row[k] for k in ("key", "brier")}, info.get("est_cost"), flush=True)
            with open(OUT, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")

    # Existing full-window models, scored on the same windowed test rows (free).
    rows = []
    ids = te_w[["ID", "t"]].assign(y=y)
    for f in sorted(Path("results/preds").glob("cls_*_test.parquet")):
        k = f.name[4:-13]
        if not k.startswith(("tabpfn4_", "lightgbm_")) or "-" in k:
            continue
        d = pd.read_parquet(f).merge(ids, on=["ID", "t"])
        rows.append(dict(key=k, train="full window", n_eval=len(d), brier=float(np.mean((d.pred - d.y) ** 2))))
    pd.DataFrame(rows).to_csv("results/window_test_fullwindow_models.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
