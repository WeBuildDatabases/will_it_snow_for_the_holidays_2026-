"""Paired bootstrap (by station) of Brier(TabPFN-4) - Brier(TabPFN-3.5) on the test set.
Writes results/v4_vs_v35_ci.csv. No API calls."""
import duckdb, numpy as np, pandas as pd
ld = lambda m, n, s: pd.read_parquet(f"results/preds/cls_{m}_{n}_{s}_test.parquet")
base = ld("tabpfn4", 100000, 0)[["ID", "t"]]
lab = duckdb.sql("SELECT ID, t, y_snow y FROM 'data/features.parquet' WHERE split='test'").df()
y = base.merge(lab, on=["ID", "t"], how="left").y.to_numpy()
rng, out = np.random.default_rng(0), []
for n, seeds in [(100000, [0, 1, 2]), (1000000, [0])]:
    d = np.mean([(ld("tabpfn4", n, s).pred.to_numpy() - y) ** 2 - (ld("tabpfn35", n, s).pred.to_numpy() - y) ** 2 for s in seeds], axis=0)
    g = pd.DataFrame({"d": d, "id": base.ID}).groupby("id").d.agg(["sum", "count"])
    S, C = g["sum"].to_numpy(), g["count"].to_numpy()
    ix = rng.integers(0, len(g), (1000, len(g)))
    b = S[ix].sum(1) / C[ix].sum(1)
    out.append(dict(n_train=n, seeds=len(seeds), diff=d.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
pd.DataFrame(out).to_csv("results/v4_vs_v35_ci.csv", index=False)
print(pd.DataFrame(out).round(4))
