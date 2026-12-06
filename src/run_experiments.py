"""Training-size ladder x models. Logs metrics, wall-clock, hardware and API cost.

Resumable: a run whose (task, model, n_train, seed) already appears in
results/results.csv is skipped. Predictions are saved under results/preds/ so the
analysis (bootstrap CIs, breakdowns) never needs to call the API again.

Examples:
  python src/run_experiments.py --models climatology persistence lightgbm
  python src/run_experiments.py --models tabpfn4 --sizes 100000 --seeds 0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, roc_auc_score

FEATURES = [
    "lat", "lon", "elev", "doy_sin", "doy_cos",
    "snwd_lag7", "snwd_lag8", "snwd_lag11", "snwd_max_7d",
    "snow_7d", "prcp_7d", "tmax_7d", "tmin_7d", "frost_days_7d",
    "tmin_obs_7d", "prcp_obs_7d", "snow_obs_7d", "window_age_days", "days_since_snwd",
    "clim_rate", "clim_n",
]
# Feature-set arms. "full" is the pre-registered primary. "no_climn" drops clim_n,
# which grows by ~19 per winter and lets a model fingerprint the winter (found on
# validation; disclosed as a deviation). "no_climn_geo" also drops lat/lon/elev.
FEATURE_SETS = {
    "full": FEATURES,
    "no_climn": [f for f in FEATURES if f != "clim_n"],
    "no_climn_geo": [f for f in FEATURES if f not in ("clim_n", "lat", "lon", "elev")],
}
EVAL_SETS = ["test", "unseen"]  # final, pre-registered evaluation
DEV_SETS = ["val"]              # used during development, before pre-registration
RESULTS = Path("results/results.csv")
PREDS = Path("results/preds")


def hardware() -> str:
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        mem = float("nan")
    return f"{platform.machine()} {os.cpu_count()} CPU {mem:.0f} GB, {platform.system()}"


def load(cfg: dict, eval_sets: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    path = cfg["paths"]["features"]
    con = duckdb.connect()
    con.sql("SET memory_limit='6GB'")
    num = ", ".join(f"CAST({c} AS FLOAT) AS {c}" for c in ["snwd_t", *FEATURES])
    cols = f"ID, t, network, y_snow::TINYINT AS y_snow, {num}"
    # The train pool is large (~15M rows): load only numeric columns, as float32.
    train = con.sql(f"SELECT y_snow::TINYINT AS y_snow, winter::SMALLINT AS winter, {num} FROM '{path}' WHERE split='train' ORDER BY ID, t").df()
    val = con.sql(f"SELECT {cols} FROM '{path}' WHERE split='val'").df()
    n_test = int(cfg["splits"]["test_sample_rows"])
    evals = {}
    for s in eval_sets:
        df = con.sql(f"SELECT {cols} FROM '{path}' WHERE split='{s}' ORDER BY ID, t").df()
        if len(df) > n_test:  # fixed sample, same rows for every model
            df = df.sample(n=n_test, random_state=12345).sort_values(["ID", "t"])
        evals[s] = df.reset_index(drop=True)
    return train, evals, val


def nested_sample(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """First n rows of a seed-fixed permutation: each size contains the smaller ones."""
    order = np.random.default_rng(seed).permutation(len(train))
    return train.iloc[order[: min(n, len(train))]]


def cls_metrics(y: np.ndarray, p: np.ndarray, lag: np.ndarray, thr: float) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = {
        "brier": brier_score_loss(y, p), "logloss": log_loss(y, p, labels=[0, 1]),
        "auc": roc_auc_score(y, p), "acc": float(((p >= 0.5) == y).mean()),
    }
    # Co-primary: "marginal" rows, defined from features only (a proper subset score).
    marg = ~np.isnan(lag) & (lag > 0) & (lag < 100)
    if marg.sum() > 100:
        out["brier_marginal"] = brier_score_loss(y[marg], p[marg])
        out["n_marginal"] = int(marg.sum())
    # Descriptive only: rows whose state changed since T-7 (conditions on the label,
    # so not a proper score). Rows with missing SNWD at T-7 are excluded.
    changed = ~np.isnan(lag) & ((lag >= thr) != (y == 1))
    if changed.sum() > 100:
        out["brier_changed"] = brier_score_loss(y[changed], p[changed])
        out["n_changed"] = int(changed.sum())
    return out


def reg_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    snow = y > 0
    return {
        "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))),
        "mae": mean_absolute_error(y, yhat),
        "mae_snowdays": mean_absolute_error(y[snow], yhat[snow]) if snow.any() else np.nan,
    }


# ---------------------------------------------------------------- models
def fit_predict(model: str, task: str, tr: pd.DataFrame, val: pd.DataFrame,
                evals: dict[str, pd.DataFrame], seed: int, cfg: dict,
                feats: list[str] = FEATURES) -> tuple[dict, dict]:
    """Returns (predictions per eval set, info dict with timings/cost)."""
    thr = cfg["task"]["snow_threshold_mm"]
    y_col = "y_snow" if task == "cls" else "snwd_t"
    info: dict = {}
    X, y = tr[feats], tr[y_col].to_numpy()

    if model == "climatology":
        base = tr["y_snow"].mean()
        t0 = time.perf_counter()
        preds = {}
        for s, df in evals.items():
            p = df["clim_rate"].fillna(base).to_numpy()
            preds[s] = p if task == "cls" else np.where(p >= 0.5, tr.loc[tr.y_snow == 1, "snwd_t"].median(), 0.0)
        info.update(fit_s=0.0, predict_s=time.perf_counter() - t0)
        return preds, info

    if model == "persistence":
        base = tr["y_snow"].mean()
        t0 = time.perf_counter()
        preds = {}
        for s, df in evals.items():
            lag = df["snwd_lag7"].to_numpy(dtype=float)
            fb = df["clim_rate"].fillna(base).to_numpy()
            if task == "cls":
                preds[s] = np.where(np.isnan(lag), fb, (lag >= thr).astype(float))
            else:
                preds[s] = np.where(np.isnan(lag), 0.0, lag)
        info.update(fit_s=0.0, predict_s=time.perf_counter() - t0)
        return preds, info

    if model in ("lightgbm", "lightgbm_es2022"):
        import lightgbm as lgb
        params = dict(n_estimators=5000, learning_rate=0.05, num_leaves=127,
                      min_child_samples=50, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=os.cpu_count())
        est = lgb.LGBMClassifier(**params) if task == "cls" else lgb.LGBMRegressor(**params)
        if model == "lightgbm_es2022":
            # D5: early-stop on the last training winter (2022-23), removed from the
            # training rows, so no validation labels are used.
            es = tr["winter"] == cfg["splits"]["train_last_winter"]
            X, y, X_es, y_es = tr.loc[~es, feats], tr.loc[~es, y_col], tr.loc[es, feats], tr.loc[es, y_col]
        else:
            X_es, y_es = val[feats], val[y_col]
        t0 = time.perf_counter()
        est.fit(X, y, eval_set=[(X_es, y_es)],
                callbacks=[lgb.early_stopping(100, verbose=False)])
        info["fit_s"] = time.perf_counter() - t0
        info["best_iter"] = est.best_iteration_
        t0 = time.perf_counter()
        preds = {s: (est.predict_proba(df[feats])[:, 1] if task == "cls"
                     else np.maximum(est.predict(df[feats]), 0)) for s, df in evals.items()}
        info["predict_s"] = time.perf_counter() - t0
        return preds, info

    if model in ("tabpfn4", "tabpfn35"):
        os.environ.setdefault("TABPFN_TOKEN", os.environ.get("TABPFN_ACCESS_TOKEN", ""))
        import tabpfn_client as tc
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor
        from tabpfn_client.cost import estimate_cost

        kw = {"random_state": seed}
        if model == "tabpfn35":
            kw["model_path"] = "v3.5_default"
        if task == "reg":
            kw["presets"] = cfg["models"].get("tabpfn_reg_preset") or None
        est = TabPFNClassifier(**kw) if task == "cls" else TabPFNRegressor(**kw)
        X_eval = pd.concat([evals[s][feats] for s in evals])
        mv = "v3.5" if model == "tabpfn35" else "v4"
        info["est_cost"] = float(estimate_cost(X, X_eval, model_version=mv).estimated_cost)
        info["usage_before"] = tc.get_api_usage()
        t0 = time.perf_counter()
        est.fit(X, y)
        info["fit_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = est.predict_proba(X_eval)[:, 1] if task == "cls" else est.predict(X_eval)
        info["predict_s"] = time.perf_counter() - t0
        info["usage_after"] = tc.get_api_usage()
        preds, i = {}, 0
        for s in evals:
            preds[s] = np.asarray(out[i: i + len(evals[s])]); i += len(evals[s])
        return preds, info

    raise ValueError(model)


def done_keys() -> set:
    if not RESULTS.exists():
        return set()
    with open(RESULTS) as f:
        return {(r["task"], r["model"], r["n_train"], r["seed"]) for r in csv.DictReader(f)}


def append(row: dict) -> None:
    new = not RESULTS.exists()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if not new:
        with open(RESULTS) as f:
            existing = list(csv.DictReader(f))
    fields = list(dict.fromkeys([*(existing[0].keys() if existing else []), *row.keys()]))
    with open(RESULTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in existing:
            w.writerow(r)
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=["cls"])
    ap.add_argument("--sizes", nargs="+", type=int)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--feature-set", default="full", choices=list(FEATURE_SETS))
    ap.add_argument("--results", help="results CSV (default results/results.csv)")
    ap.add_argument("--final", action="store_true",
                    help="score the held-out test sets (only after pre-registration)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    sizes = args.sizes or cfg["ladder"]["sizes"]
    thr = cfg["task"]["snow_threshold_mm"]

    eval_sets = EVAL_SETS if args.final else DEV_SETS
    global RESULTS, PREDS
    if not args.final:
        RESULTS, PREDS = Path("results/dev/results.csv"), Path("results/dev/preds")
    if args.results:
        RESULTS = Path(args.results)
    train, evals, val = load(cfg, eval_sets)
    print(f"train pool {len(train):,}; eval " + ", ".join(f"{k} {len(v):,}" for k, v in evals.items()))
    done = done_keys()
    for task in args.tasks:
        feats = FEATURE_SETS[args.feature_set]
        for base_model in args.models:
            model = base_model if args.feature_set == "full" else f"{base_model}-{args.feature_set}"
            for n in sizes:
                if base_model == "tabpfn35" and n > cfg["models"]["tabpfn35_max_rows"]:
                    continue
                for seed in args.seeds:
                    key = (task, model, str(min(n, len(train))), str(seed))
                    if key in done:
                        print("skip", key); continue
                    tr = nested_sample(train, n, seed)
                    print(f"run {task} {model} n={len(tr):,} seed={seed}", flush=True)
                    preds, info = fit_predict(base_model, task, tr, val, evals, seed, cfg, feats)
                    row = {"task": task, "model": model, "n_train": len(tr), "seed": seed, "feature_set": args.feature_set,
                           "hardware": hardware(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           **{k: v for k, v in info.items()}}
                    PREDS.mkdir(parents=True, exist_ok=True)
                    for s, df in evals.items():
                        y = df["y_snow" if task == "cls" else "snwd_t"].to_numpy()
                        m = (cls_metrics(y, preds[s], df["snwd_lag7"].to_numpy(dtype=float), thr)
                             if task == "cls" else reg_metrics(y.astype(float), preds[s]))
                        row.update({f"{s}_{k}": v for k, v in m.items()})
                        pd.DataFrame({"ID": df["ID"], "t": df["t"], "pred": preds[s]}).to_parquet(
                            PREDS / f"{task}_{model}_{len(tr)}_{seed}_{s}.parquet")
                    append(row)
                    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in row.items() if k.startswith(("val_", "test_", "unseen_", "fit_s", "predict_s", "est_cost"))}))


if __name__ == "__main__":
    main()
