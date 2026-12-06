"""Tufte-style versions of the results charts (draft, for side-by-side comparison).

Reads results/summary.csv, results/slices.csv, results/brier_decomposition.csv and
results/preds/*_test.parquet. Writes results/tufte_*.png. Uses no API credits.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import station_info

R = Path("results")
ACC, MID, DARK, LIGHT = "#b03a2e", "#8a8a8a", "#333333", "#c8c8c8"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False,
    "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 3, "ytick.major.width": 0.6,
    "axes.edgecolor": "#555", "xtick.color": "#333", "ytick.color": "#555",
    "savefig.dpi": 200, "figure.dpi": 100,
})
COLS = [100_000, 1_000_000, 10_000_000]
HEAD = ["100k examples", "1M examples", "10M examples"]
f3 = lambda v: f"{v:.4f}".lstrip("0")


def _spread(vals, gap):
    """Return label y positions pushed apart by at least gap, keeping order."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = list(vals)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            mid = (vals[a] + vals[b]) / 2
            out[a], out[b] = mid - gap / 2, mid + gap / 2
    return out


def slopegraph(ax, s, lines, ylo, yhi, label_left=True, names=True, seeds=True, fs=10):
    gap = (yhi - ylo) * 0.07
    ends, starts = [], []
    for model, name, color, lw in lines:
        m = s[(s.model == model) & s.n_train.isin(COLS)].groupby("n_train").brier.mean()
        ends.append(m.values[-1]); starts.append(m.values[0])
    ends, starts = _spread(ends, gap), _spread(starts, gap)
    for i, (model, name, color, lw) in enumerate(lines):
        g = s[(s.model == model) & s.n_train.isin(COLS)]
        m = g.groupby("n_train").brier.mean()
        xs = [COLS.index(n) for n in m.index]
        ax.plot(xs, m.values, color=color, lw=lw, zorder=2, solid_capstyle="round")
        if seeds:
            for n, gg in g.groupby("n_train"):
                x = COLS.index(n)
                one = len(gg) == 1
                ax.scatter([x] * len(gg), gg.brier, s=14, zorder=3, linewidths=0.8,
                           facecolors="white" if one else color, edgecolors=color)
        else:
            ax.scatter(xs, m.values, s=12, color=color, zorder=3)
        end = xs[-1]
        ax.text(end + 0.08, ends[i], (f"{name}  " if names else "") + f3(m.values[-1]),
                va="center", ha="left", color=color, fontsize=fs)
        if label_left:
            ax.text(-0.08, starts[i], f3(m.values[0]), va="center", ha="right", color=color, fontsize=fs)
    ax.set_xlim(-0.35, 2.35); ax.set_ylim(ylo, yhi)
    ax.set_xticks([]); ax.set_yticks([]); ax.spines["left"].set_visible(False)


def fig_scaling(s, phone=False):
    fig, ax = plt.subplots(figsize=(4.1, 4.3) if phone else (6.2, 3.7))
    slopegraph(ax, s, [("lightgbm", "LightGBM", DARK, 1.0), ("tabpfn35", "TabPFN-3.5", MID, 1.0),
                       ("tabpfn4", "TabPFN-4", ACC, 1.8)], 0.0905, 0.1145)
    for i, h in enumerate(HEAD):
        ax.text(i, 0.1145, h, ha="center", va="bottom", fontsize=10, color="#333")
    t4 = s[s.model == "tabpfn4"].groupby("n_train").brier.mean()
    ax.annotate("More examples, more error\n(lower is better)",
                xy=(1.5, (t4[1_000_000] + t4[10_000_000]) / 2), xytext=(0.15 if phone else 0.55, 0.1115),
                fontsize=9, color=ACC, style="italic", ha="left",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=ACC))
    ax.text(1.08, 0.1035, "TabPFN-3.5\nstops at 1M", fontsize=8.5, color=MID, style="italic", va="top")
    n10 = ((s.model == "tabpfn4") & (s.n_train == 10_000_000)).sum()
    if n10 == 1:
        ax.text(2, 0.1094, "1 run", fontsize=8, color=ACC, ha="center", va="top")
    note = ("Error score (Brier) on the 2024-25 winter. Each dot is\none run; lines join their averages. Off the chart: guessing\nthe usual snow rate .1230, last week's snow .1473."
            if phone else "Error score (Brier) on the 2024-25 winter. Each dot is one run; lines join their averages.\n"
            "Off the chart: guessing the usual snow rate .1230, guessing last week's snow .1473.")
    ax.text(-0.3, 0.0906 if not phone else 0.0884, note, fontsize=8, color="#666", va="bottom")
    if phone:
        ax.set_ylim(0.0880, 0.1145); ax.set_xlim(-0.45, 3.1)
    fig.tight_layout(pad=0.4); fig.savefig(R / ("tufte_scaling_phone.png" if phone else "tufte_scaling.png")); plt.close(fig)


def fig_terciles(sl, phone=False):
    sl = sl[sl.slice == "snow_tercile"].copy()
    sl["model"] = sl.key.str.rsplit("_", n=2).str[0]
    sl["n_train"] = sl.key.str.rsplit("_", n=2).str[1].astype(int)
    sl = sl[sl.model.isin(["tabpfn4", "lightgbm"]) & sl.n_train.isin(COLS)]
    order = [("rare", "snow rare"), ("medium", "snow a toss-up"), ("common", "snow common"),
             ("no history", "no snow history")]
    span = 0.034
    fig, axes = plt.subplots(2, 2, figsize=(4.2, 5.0)) if phone else plt.subplots(1, 4, figsize=(7.4, 2.9))
    axes = axes.ravel()
    for i, (ax, (v, title)) in enumerate(zip(axes, order)):
        g = sl[sl.value == v]
        gm = g.groupby(["model", "n_train"]).brier.mean()
        c = (gm.min() + gm.max()) / 2
        lo, hi = c - span * 0.42, c + span * 0.42
        pad = span * 0.08
        slopegraph(ax, g, [("lightgbm", "LightGBM", DARK, 0.9), ("tabpfn4", "TabPFN-4", ACC, 1.6)],
                   lo - pad, hi + pad * 3, label_left=True, names=False, seeds=False, fs=8)
        n = int(g.n.iloc[0])
        ax.set_title(f"{title}\n", fontsize=10, color="#222", pad=2)
        ax.text(1, hi + pad * 2.6, f"n = {n:,}", ha="center", fontsize=8, color="#777", va="top")
        t4 = g[g.model == "tabpfn4"].groupby("n_train").brier.mean()
        ax.text(1, (t4.max() + t4.min()) / 2 + pad * 1.6, f"+{t4[10_000_000] - t4[100_000]:.3f}",
                color=ACC, fontsize=8.5, style="italic", ha="center")
        ax.text(0, lo - pad * 0.9, "100k", ha="center", fontsize=7.5, color="#777")
        ax.text(2, lo - pad * 0.9, "10M", ha="center", fontsize=7.5, color="#777")
    fig.text(0.01, 0.02, "Error score (lower is better). Every panel uses the\nsame scale, so slopes compare across panels." if phone else "Error score (lower is better). Every panel uses the same scale, so slopes compare across panels.",
             fontsize=7.5, color="#777")
    y0 = axes[0].get_ylim()[0]
    axes[0].text(1, y0 + span * 0.30, "TabPFN-4", color=ACC, fontsize=9, ha="center")
    axes[0].text(1, y0 + span * 0.18, "LightGBM", color=DARK, fontsize=9, ha="center")
    fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0, 0.07 if phone else 0.05, 1, 1)); fig.savefig(R / ("tufte_terciles_phone.png" if phone else "tufte_terciles.png")); plt.close(fig)


def fig_reliability(phone=False):
    cfg = yaml.safe_load(open("config.yaml"))
    info = station_info(cfg, "test")[["ID", "t", "y_snow"]]
    bins = np.linspace(0, 1, 11)
    curves = {}
    for k in ["tabpfn4_100000_0", "lightgbm_100000_0", "tabpfn4_10000000_0", "lightgbm_10000000_0"]:
        d = pd.read_parquet(R / "preds" / f"cls_{k}_test.parquet").merge(info, on=["ID", "t"])
        b = np.clip(np.digitize(d.pred, bins) - 1, 0, 9)
        curves[k] = d.assign(b=b).groupby("b").agg(p=("pred", "mean"), y=("y_snow", "mean"), n=("y_snow", "size"))
    fig, ax = plt.subplots(figsize=(3.7, 3.9) if phone else (4.4, 4.4))
    ax.plot([0, 1], [0, 1], color="#bbb", lw=0.5, zorder=1)
    ax.text(0.8, 0.84, "perfect", rotation=45, fontsize=8, color="#999", ha="center")
    for k, c, lw in [("tabpfn4_100000_0", LIGHT, 0.8), ("lightgbm_100000_0", LIGHT, 0.8)]:
        g = curves[k]; ax.plot(g.p, g.y, color=c, lw=lw, zorder=1)
    tot = len(info)
    for k, c, name in [("lightgbm_10000000_0", DARK, "LightGBM 10M"), ("tabpfn4_10000000_0", ACC, "TabPFN-4 10M")]:
        g = curves[k]
        ax.plot(g.p, g.y, color=c, lw=1.2 if c == DARK else 1.6, zorder=2)
        ax.scatter(g.p, g.y, s=4 + 900 * g.n / g.n.sum(), color=c, zorder=3, linewidths=0, alpha=0.85)
    ax.text(0.60, 0.33, "TabPFN-4 10M", color=ACC, fontsize=9)
    ax.text(0.40, 0.58, "LightGBM 10M", color=DARK, fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_bounds(0, 1); ax.spines["left"].set_bounds(0, 1)
    ax.set_xticks([0, .5, 1], ["0", ".5", "1"]); ax.set_yticks([0, .5, 1], ["0", ".5", "1"])
    ax.tick_params(axis="x", length=3, width=0.6)
    ax.set_xlabel("forecast chance of snow", fontsize=9, color="#444")
    ax.set_ylabel("how often it snowed", fontsize=9, color="#444")
    d = pd.read_csv(R / "brier_decomposition.csv").set_index("key")
    a, b = d.loc["tabpfn4_100000_0"], d.loc["tabpfn4_10000000_0"]
    ax.text(0.02, 0.98,
            "TabPFN-4, 100k → 10M (thin grey: 100k runs)\n"
            f"miscalibration  {f3(a.reliability)} → {f3(b.reliability)}  (lower is better)\n"
            f"resolution        {f3(a.resolution)} → {f3(b.resolution)}  (higher is better)",
            fontsize=8, color="#444", va="top", family="STIXGeneral")
    ax.text(1, -0.16, "Dot area = share of forecasts in that bin.", fontsize=7.5, color="#777", ha="right",
            transform=ax.transData)
    fig.tight_layout(pad=0.4); fig.savefig(R / ("tufte_reliability_phone.png" if phone else "tufte_reliability.png")); plt.close(fig)


def main():
    s = pd.read_csv(R / "summary.csv")
    sl = pd.read_csv(R / "slices.csv")
    for phone in (False, True):
        fig_scaling(s, phone)
        fig_terciles(sl, phone)
        fig_reliability(phone)


if __name__ == "__main__":
    main()
