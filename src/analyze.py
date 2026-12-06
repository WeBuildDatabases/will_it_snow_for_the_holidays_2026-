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
    for model, ls in (("climatology", "--"), ("persistence", ":")):
        if model in agg.model.values:
            ax.axhline(agg.loc[agg.model == model, "mean"].iloc[0], ls=ls, lw=1, color="gray", label=model)
    ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel(f"Brier ({eval_set})")
    ax.legend(); fig.tight_layout(); fig.savefig(root / "fig_scaling.png", dpi=150)

    # Where does scale help or hurt? Brier change vs 100k by station snow tercile.
    sld = pd.DataFrame(sl)
    sld = sld[sld.slice == "snow_tercile"].copy()
    sld["model"] = sld.key.str.rsplit("_", n=2).str[0]
    sld["n_train"] = sld.key.str.rsplit("_", n=2).str[1].astype(int)
    t = sld[sld.model.isin(["tabpfn4", "lightgbm"])].groupby(["model", "value", "n_train"]).brier.mean().reset_index()
    order = ["rare", "medium", "common", "no history"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, model in zip(axes, ["tabpfn4", "lightgbm"]):
        g = t[t.model == model]
        base = g[g.n_train == 100000].set_index("value").brier
        for n in sorted(g.n_train.unique())[1:]:
            d = g[g.n_train == n].set_index("value").brier - base
            ax.bar([order.index(v) + 0.25 * (np.log10(n) - 6) for v in d.index], d.values, width=0.22,
                   label=("full pool" if n > 1e7 else f"{n/1e6:g}M") + " vs 100k")
        ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(order)
        ax.set_title(model); ax.legend(fontsize=8)
    axes[0].set_ylabel("Brier change (positive = worse)")
    fig.tight_layout(); fig.savefig(root / "fig_terciles.png", dpi=150)

    # Reliability diagram + Brier decomposition (Murphy), seed 0 runs.
    bins = np.linspace(0, 1, 11)
    dec = []
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8)
    for k in [k for k in keys if k.endswith("_0") and k.rsplit("_", 2)[0] in ("tabpfn4", "lightgbm")]:
        p, y = df[k].to_numpy(), df.y.to_numpy()
        b = np.clip(np.digitize(p, bins) - 1, 0, 9)
        g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        ybar = y.mean()
        rel = float((g.n * (g.p - g.y) ** 2).sum() / len(y))
        res = float((g.n * (g.y - ybar) ** 2).sum() / len(y))
        dec.append(dict(key=k, brier=brier(y, p), reliability=rel, resolution=res, uncertainty=ybar * (1 - ybar)))
        if k.rsplit("_", 2)[1] in ("100000", "10000000"):
            m_, n_ = k.rsplit("_", 2)[:2]
            ax.plot(g.p, g.y, marker="o", ms=3, label=f"{m_} {int(n_)/1e6:g}M")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Reliability (test)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(root / "fig_reliability.png", dpi=150)
    pd.DataFrame(dec).to_csv(root / "brier_decomposition.csv", index=False)
    print(pd.DataFrame(dec).round(4).to_string(index=False))
    print("wrote", root)



def current_winter(root: Path = Path("results"), cfg_path: str = "config.yaml") -> None:
    """D4: pooled Brier per rung/model with paired block-bootstrap CIs."""
    cfg = yaml.safe_load(open(cfg_path))
    files = glob.glob(str(root / "preds_cw" / "*.parquet"))
    if not files:
        return
    rows = []
    for f in files:
        d, model, rung, seed = Path(f).stem.split("_")
        rows.append(pd.read_parquet(f).assign(date=d, model=model, rung=rung))
    p = pd.concat(rows)
    path = cfg["paths"]["features"]
    lab = duckdb.connect().sql(f"SELECT ID, t, y_snow AS y, lat, lon FROM '{path}' WHERE split='test'").df()
    lab["t"] = pd.to_datetime(lab["t"])
    p["t"] = pd.to_datetime(p["t"])
    w = p.pivot_table(index=["date", "ID", "t"], columns=["model", "rung"], values="pred")
    w.columns = [f"{m}_{r}" for m, r in w.columns]
    w = w.reset_index().merge(lab, on=["ID", "t"])
    w["region_week"] = (np.floor(w.lat / 5).astype(int).astype(str) + "_" + np.floor(w.lon / 5).astype(int).astype(str)
                        + "_" + w.t.dt.isocalendar().week.astype(str))
    rng = np.random.default_rng(1)
    out = []
    for m in p.model.unique():
        pairs = [("cur100k", "hist100k"), ("cur100k", "cur0"), ("cur10M", "cur100k"), ("cur10M", "cur0")]
        for a, b in pairs:
            A, B = f"{m}_{a}", f"{m}_{b}"
            if A not in w or B not in w:
                continue
            sub = w.dropna(subset=[A, B])
            per_date = sub.groupby("date").apply(lambda g: brier(g.y, g[A]) - brier(g.y, g[B]), include_groups=False)
            for blk in ("ID", "region_week"):
                d, lo, hi = paired_boot(sub, A, B, blk, rng)
                out.append(dict(model=m, a=a, b=b, block=blk, n=len(sub), dates=len(per_date),
                                same_sign=bool((per_date < 0).all() or (per_date > 0).all()),
                                diff=d, lo=lo, hi=hi, per_date=per_date.round(4).to_dict()))
    pd.DataFrame(out).to_csv(root / "current_winter_ci.csv", index=False)
    print(pd.DataFrame(out)[["model", "a", "b", "block", "dates", "same_sign", "diff", "lo", "hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    import sys
    if "--cw" in sys.argv:
        current_winter()
    else:
        main()
