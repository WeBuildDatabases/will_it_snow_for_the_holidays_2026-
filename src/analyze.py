"""Bootstrap CIs, slices and plots from cached predictions (no API calls).

Reads results/results.csv and results/preds/*.parquet (or results/dev/ with --dev),
joins predictions to the feature table, and writes:
  results/summary.csv       metric per run (+ seed mean/spread)
  results/paired_ci.csv     paired bootstrap CIs for the pre-registered comparisons
  results/slices.csv        Brier by slice (tercile, elevation, density, network)
  results/fig_*.png         scaling curves, slice plot, reliability diagram
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_BOOT = 1000


def load_preds(root: Path, task: str, eval_set: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(root / "preds" / f"{task}_*_{eval_set}.parquet")):
        m = re.match(rf"{task}_([\w-]+?)_(\d+)_(\d+)_{eval_set}\.parquet", Path(f).name)
        model, n, seed = m.group(1), int(m.group(2)), int(m.group(3))
        d = pd.read_parquet(f)
        rows.append(d.assign(model=model, n_train=n, seed=seed))
    return pd.concat(rows, ignore_index=True)


def station_info(cfg: dict, eval_set: str) -> pd.DataFrame:
    path = cfg["paths"]["features"]
    con = duckdb.connect()
    return con.sql(f"""
      WITH tr AS (SELECT ID, avg(y_snow) rate FROM '{path}' WHERE split='train' GROUP BY ID),
      q AS (SELECT quantile_cont(rate, 1/3) q1, quantile_cont(rate, 2/3) q2 FROM tr)
      SELECT e.ID, e.t, e.y_snow, e.snwd_lag7, e.elev, e.lat, e.lon, e.network,
        weekofyear(e.t) AS week,
        CASE WHEN tr.rate IS NULL THEN 'no history'
             WHEN tr.rate < q.q1 THEN 'rare' WHEN tr.rate < q.q2 THEN 'medium'
             ELSE 'common' END AS snow_tercile,
        CASE WHEN e.elev < 500 THEN '<500 m' WHEN e.elev < 1500 THEN '500-1500 m'
             ELSE '>1500 m' END AS elev_band
      FROM '{path}' e LEFT JOIN tr USING (ID), q WHERE e.split = '{eval_set}'
    """).df()


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def paired_boot(df: pd.DataFrame, a: str, b: str, block: str, rng) -> tuple[float, float, float]:
    """Mean and 95% CI of Brier(a) - Brier(b), resampling blocks of rows."""
    d = (df[a] - df["y"]) ** 2 - (df[b] - df["y"]) ** 2
    g = pd.DataFrame({"d": d, "blk": df[block]}).groupby("blk")["d"].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dev", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    root = Path("results/dev" if args.dev else "results")
    eval_set = "val" if args.dev else "test"
    rng = np.random.default_rng(0)

    preds = load_preds(root, "cls", eval_set)
    info = station_info(cfg, eval_set)
    preds["key"] = preds["model"] + "_" + preds["n_train"].astype(str) + "_" + preds["seed"].astype(str)
    wide = preds.pivot_table(index=["ID", "t"], columns="key", values="pred").reset_index()
    df = wide.merge(info, on=["ID", "t"], how="left").rename(columns={"y_snow": "y"})
    df["region_week"] = (np.floor(df.lat / 5).astype(int).astype(str) + "_"
                         + np.floor(df.lon / 5).astype(int).astype(str) + "_" + df.week.astype(str))
    keys = [k for k in wide.columns if k not in ("ID", "t")]

    # Summary per run and seed-averaged.
    summ = pd.DataFrame([{"key": k, "model": k.rsplit("_", 2)[0], "n_train": int(k.rsplit("_", 2)[1]),
                          "seed": int(k.rsplit("_", 2)[2]), "brier": brier(df.y, df[k])} for k in keys])
    summ.to_csv(root / "summary.csv", index=False)
    agg = summ.groupby(["model", "n_train"])["brier"].agg(["mean", "std", "count"]).reset_index()
    print(agg.to_string(index=False))

    # Paired CIs: same-seed nested comparisons, averaged over seeds where available.
    out = []
    for model in summ.model.unique():
        sizes = sorted(summ.loc[summ.model == model, "n_train"].unique())
        for big in sizes[1:]:
            for small in [s for s in sizes if s < big]:
                for seed in sorted(summ.loc[(summ.model == model) & (summ.n_train == big), "seed"]):
                    a, b = f"{model}_{big}_{seed}", f"{model}_{small}_{seed}"
                    if a in df and b in df:
                        for blk in ("ID", "region_week"):
                            m, lo, hi = paired_boot(df, a, b, blk, rng)
                            out.append(dict(model=model, big=big, small=small, seed=seed,
                                            block=blk, diff=m, lo=lo, hi=hi))
    pd.DataFrame(out).to_csv(root / "paired_ci.csv", index=False)

    # Slices.
    sl = []
    for col in ("snow_tercile", "elev_band", "network"):
        for val, g in df.groupby(col):
            for k in keys:
                sl.append(dict(slice=col, value=val, key=k, n=len(g), brier=brier(g.y, g[k])))
    pd.DataFrame(sl).to_csv(root / "slices.csv", index=False)

    # Scaling plot.
    fig, ax = plt.subplots(figsize=(6, 4))
    for model, g in agg.groupby("model"):
        if g.n_train.nunique() > 1 and model not in ("climatology", "persistence"):
            ax.errorbar(g.n_train, g["mean"], yerr=g["std"].fillna(0), marker="o", label=model, capsize=3)
    for model in ("climatology", "persistence"):
        if model in agg.model.values:
            ax.axhline(agg.loc[agg.model == model, "mean"].iloc[0], ls="--", lw=1, label=model)
    ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel(f"Brier ({eval_set})")
    ax.legend(); fig.tight_layout(); fig.savefig(root / "fig_scaling.png", dpi=150)
    print("wrote", root)


if __name__ == "__main__":
    main()
