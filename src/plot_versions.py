import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
s=pd.read_csv("results/summary.csv")
a=s[s.model.isin(["tabpfn35","tabpfn4"])].groupby(["model","n_train"]).brier.agg(["mean","std"]).reset_index()
fig,ax=plt.subplots(figsize=(6,4))
for m,c,l in [("tabpfn35","#2a7f62","TabPFN-3.5"),("tabpfn4","#d2332b","TabPFN-4")]:
    g=a[a.model==m]; ax.errorbar(g.n_train,g["mean"],yerr=g["std"].fillna(0),marker="o",color=c,label=l,capsize=3,lw=2)
lg=s[s.model=="lightgbm"].groupby("n_train").brier.mean()
ax.plot(lg.index,lg.values,color="gray",ls="--",marker=".",label="LightGBM")
ax.axvline(1e6,color="#999",lw=0.8,ls=":"); ax.text(1.1e6,0.1105,"TabPFN-3.5 limit\n(~1M rows)",fontsize=8,color="#666")
ax.set_xscale("log"); ax.set_xlabel("training rows"); ax.set_ylabel("Brier on test winter (lower is better)")
ax.set_title("TabPFN-3.5 vs TabPFN-4 on the same data"); ax.legend(); fig.tight_layout()
fig.savefig("results/fig_v35_vs_v4.png",dpi=150)
