"""Pre-registered deviation D4: current-winter context (the operational forecast).

For each data cutoff D in the test winter, the context is every seen-station
current-winter row with target date <= D plus n_hist history rows (the same seed-0
nested permutation as run_experiments.py). The model predicts all seen-station test
rows with T in (D, D+7]. Results go to results/current_winter.csv, predictions to
results/preds_cw/. Resumable.

  python src/current_winter.py --models lightgbm tabpfn4 --rungs cur0 cur100k hist100k
  python src/current_winter.py --models tabpfn4 --rungs cur10M --dates 2024-12-01 2024-12-18 2025-01-15
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

from run_experiments import FEATURE_SETS, append, cls_metrics, hardware

FEATS = FEATURE_SETS["no_climn"]
DATES = ["2024-12-01", "2024-12-18", "2025-01-01", "2025-01-15", "2025-02-01", "2025-02-15"]
API_MAX_ROWS = 10_000_000
OUT = Path("results/current_winter.csv")
PREDS = Path("results/preds_cw")


def rung_rows(rung: str, n_cur: int) -> tuple[bool, int]:
    """(include current winter, n_hist) for a rung name."""
    return {"cur0": (True, 0), "cur100k": (True, 100_000), "hist100k": (False, 100_000),
            "cur10M": (True, API_MAX_ROWS - n_cur)}[rung]


def fit_predict(model: str, ctx: pd.DataFrame, ev: pd.DataFrame, seed: int) -> tuple[np.ndarray, dict]:
    info: dict = {}
    if model == "lightgbm":
        import lightgbm as lgb
        est = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=127,
                                 min_child_samples=50, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=seed, verbose=-1)
        t0 = time.perf_counter(); est.fit(ctx[FEATS], ctx.y_snow); info["fit_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); p = est.predict_proba(ev[FEATS])[:, 1]; info["predict_s"] = time.perf_counter() - t0
        return p, info
    if model == "tabpfn4":
        os.environ.setdefault("TABPFN_TOKEN", os.environ.get("TABPFN_ACCESS_TOKEN", ""))
        import tabpfn_client as tc
        from tabpfn_client import TabPFNClassifier
        from tabpfn_client.cost import estimate_cost
        info["est_cost"] = float(estimate_cost(ctx[FEATS], ev[FEATS], model_version="v4").estimated_cost)
        info["usage_before"] = tc.get_api_usage()
        est = TabPFNClassifier(random_state=seed)
        t0 = time.perf_counter(); est.fit(ctx[FEATS], ctx.y_snow.to_numpy()); info["fit_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); p = est.predict_proba(ev[FEATS])[:, 1]; info["predict_s"] = time.perf_counter() - t0
        info["usage_after"] = tc.get_api_usage()
        return np.asarray(p), info
    raise ValueError(model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--rungs", nargs="+", required=True)
    ap.add_argument("--dates", nargs="+", default=DATES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    thr = cfg["task"]["snow_threshold_mm"]
    path = cfg["paths"]["features"]

    con = duckdb.connect()
    con.sql("SET memory_limit='6GB'")
    num = ", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in FEATS)
    # Same ordering and permutation as run_experiments.nested_sample, so history
    # samples are the primary analysis's nested samples restricted to FEATS.
    hist = con.sql(f"SELECT y_snow::TINYINT y_snow, {num} FROM '{path}' WHERE split='train' ORDER BY ID, t").df()
    order = np.random.default_rng(args.seed).permutation(len(hist))
    cur = con.sql(f"SELECT ID, t, y_snow::TINYINT y_snow, snwd_lag7, {num} FROM '{path}' WHERE split='test'").df()
    cur["t"] = pd.to_datetime(cur["t"])

    done = set()
    if OUT.exists():
        done = {(r["date"], r["model"], r["rung"], r["seed"]) for r in csv.DictReader(open(OUT))}
    for d in args.dates:
        D = pd.Timestamp(d)
        c_rows = cur[cur.t <= D]
        ev = cur[(cur.t > D) & (cur.t <= D + pd.Timedelta(days=7))].reset_index(drop=True)
        for rung in args.rungs:
            use_cur, n_hist = rung_rows(rung, len(c_rows))
            h = hist.iloc[order[:n_hist]]
            ctx = pd.concat([c_rows[["y_snow", *FEATS]], h]) if use_cur else h
            for model in args.models:
                key = (d, model, rung, str(args.seed))
                if key in done:
                    print("skip", key); continue
                print(f"run {d} {model} {rung}: context {len(ctx):,} (current {len(c_rows) if use_cur else 0:,}), eval {len(ev):,}", flush=True)
                p, info = fit_predict(model, ctx, ev, args.seed)
                y = ev.y_snow.to_numpy(); lag = ev.snwd_lag7.to_numpy(dtype=float)
                m = cls_metrics(y, p, lag, thr)
                lead7 = (ev.t == D + pd.Timedelta(days=7)).to_numpy()
                m7 = cls_metrics(y[lead7], p[lead7], lag[lead7], thr)
                row = {"date": d, "model": model, "rung": rung, "seed": args.seed,
                       "n_current": len(c_rows) if use_cur else 0, "n_hist": n_hist, "n_context": len(ctx),
                       "n_eval": len(ev), "hardware": hardware(), **info,
                       **{f"eval_{k}": v for k, v in m.items()}, **{f"lead7_{k}": v for k, v in m7.items()}}
                PREDS.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"ID": ev.ID, "t": ev.t, "pred": p}).to_parquet(PREDS / f"{d}_{model}_{rung}_{args.seed}.parquet")
                import run_experiments as rx
                rx.RESULTS = OUT
                append(row)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()
                       if k in ("eval_brier", "lead7_brier", "fit_s", "predict_s", "est_cost")}, flush=True)


if __name__ == "__main__":
    main()
