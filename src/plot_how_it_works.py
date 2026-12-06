"""Sketch: how TabPFN-4 made one real forecast (Minneapolis-St Paul airport, Christmas 2024).

Uses only local data: raw GHCN rows, data/features.parquet, the cached 100k history sample and
the saved TabPFN-4 100k test predictions. No API credits.
"""
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ACC, MID, DARK, LIGHT, SNOW = "#b03a2e", "#8a8a8a", "#333333", "#d6d6d6", "#2f5f8a"
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10.5, "savefig.dpi": 200})
SID, TARGET, ISSUE = "USW00014922", "2024-12-25", "2024-12-18"
OUT = Path("results")


def data():
    raw = duckdb.sql(f"""select DATE, ELEMENT, DATA_VALUE v from read_parquet('data/raw/by_year/YEAR=2024/**/*',
        hive_partitioning=true) where ID='{SID}' and DATE between '20241201' and '20241231'
        and ELEMENT in ('SNWD','SNOW')""").df().pivot(index="DATE", columns="ELEMENT", values="v")
    raw.index = pd.to_datetime(raw.index)
    q = duckdb.sql(f"select * from 'data/features.parquet' where ID='{SID}' and t='{TARGET}'").df().iloc[0]
    p = pd.read_parquet("results/preds/cls_tabpfn4_100000_0_test.parquet")
    p = float(p[(p.ID == SID) & (pd.to_datetime(p.t) == TARGET)].pred.iloc[0])
    h = pd.read_parquet("results/scorecard/cache/hist100k_seed0.parquet")
    cols = ["lat", "lon", "elev", "doy_sin", "doy_cos", "snwd_lag7", "snwd_max_7d", "snow_7d",
            "prcp_7d", "tmax_7d", "tmin_7d", "clim_rate"]
    X = h[cols].astype(float)
    z, rz = (X - X.mean()) / X.std(), (q[cols].astype(float) - X.mean()) / X.std()
    d = np.sqrt(((z.fillna(0) - rz.fillna(0)) ** 2).sum(1))
    nn = h.loc[d.nsmallest(20).index, "y_snow"].to_numpy()
    return raw, q, p, nn


def flake(ax, x, y, s, c):
    for a in (0, 60, 120):
        t = np.radians(a)
        ax.plot([x - s * np.sin(t), x + s * np.sin(t)], [y - s * np.cos(t), y + s * np.cos(t)], color=c, lw=1.3,
                solid_capstyle="round", transform=ax.transData)


def cross(ax, x, y, s, c):
    ax.plot([x - s, x + s], [y - s, y + s], color=c, lw=1.2)
    ax.plot([x - s, x + s], [y + s, y - s], color=c, lw=1.2)


def main():
    raw, q, p, nn = data()
    fig = plt.figure(figsize=(11, 6.6))
    fig.text(0.03, 0.955, "How TabPFN-4 made one real forecast", fontsize=17, weight="bold", color="#111")
    fig.text(0.03, 0.915, "Minneapolis–St Paul airport. Forecast made on 18 Dec 2024 for Christmas Day, one week ahead.",
             fontsize=11.5, color="#444")

    # Timeline: snow on the ground through December
    ax = fig.add_axes([0.05, 0.56, 0.9, 0.29])
    days = raw.index
    seen = days <= ISSUE
    ax.bar(days[seen], raw.SNWD[seen] / 10, width=0.8, color=DARK)
    ax.bar(days[~seen], raw.SNWD[~seen] / 10, width=0.8, color=LIGHT)
    iss, tgt = pd.Timestamp(ISSUE), pd.Timestamp(TARGET)
    ax.axvspan(iss + pd.Timedelta(hours=12), days.max() + pd.Timedelta(days=1), color="#f3f3f3", zorder=0)
    ax.axvline(iss, color=ACC, lw=1)
    ax.text(iss - pd.Timedelta(hours=10), 14.2, "18 Dec: forecast made.\nGround is bare.", ha="right", va="top",
            color=ACC, fontsize=10.5)
    ax.text(iss + pd.Timedelta(hours=20), 14.2, "Everything to the right is hidden from the model", va="top",
            color=MID, fontsize=10, style="italic")
    ax.text(pd.Timestamp("2024-12-20") + pd.Timedelta(days=0.6), 12.9, "19 Dec: 14 cm of new snow\n(the model couldn't see it coming)",
            fontsize=9.5, color="#555", va="top")
    ax.annotate("25 Dec, the day forecast:\n8 cm on the ground", xy=(tgt, 8.2), xytext=(pd.Timestamp("2024-12-27") + pd.Timedelta(hours=14), 7.6), va="top", fontsize=10,
                color=SNOW, weight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color=SNOW))
    ax.set_ylim(0, 15)
    ax.set_xlim(days.min() - pd.Timedelta(days=0.7), days.max() + pd.Timedelta(days=0.7))
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999")
    ax.set_yticks([0, 5, 10])
    ax.set_yticklabels(["0", "5", "10 cm"], color="#666")
    ticks = pd.to_datetime(["2024-12-01", "2024-12-08", "2024-12-15", "2024-12-18", "2024-12-25", "2024-12-31"])
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.strftime("%-d Dec") for t in ticks], color="#666")
    ax.tick_params(length=0)
    ax.text(days.min() - pd.Timedelta(days=0.7), 16.2, "Snow on the ground each day, December 2024", fontsize=10.5,
            color="#333")

    # Three steps
    tops = 0.44
    fig.text(0.05, tops, "1  What it knew on 18 Dec", fontsize=12.5, weight="bold")
    fig.text(0.37, tops, "2  What it learned from", fontsize=12.5, weight="bold")
    fig.text(0.71, tops, "3  Its answer", fontsize=12.5, weight="bold")

    rows = [("Snow on the ground", "none"), ("New snow, past week", f"{q.snow_7d / 10:.1f} cm"),
            ("Average high, past week", f"{q.tmax_7d:.0f} °C"), ("Average low, past week", f"{q.tmin_7d:.0f} °C"),
            ("Usually white at Christmas here", f"{q.clim_rate:.0%}")]
    for i, (k, v) in enumerate(rows):
        y = tops - 0.06 - i * 0.052
        fig.text(0.05, y, k, fontsize=10.5, color="#444")
        fig.text(0.31, y, v, fontsize=10.5, color="#111", ha="right", weight="bold")
        fig.add_artist(Line2D([0.05, 0.31], [y - 0.017, y - 0.017], color="#e4e4e4", lw=0.6))
    fig.text(0.05, 0.025, "These are the station's own measurements.\nNo weather forecasts, radar or storm tracks.",
             fontsize=9.5, color=MID, style="italic")

    fig.text(0.37, tops - 0.06, "100,000 past station-days, each with what\nhappened a week later. The 20 most like today:",
             fontsize=10.5, color="#444", va="top")
    gx = fig.add_axes([0.37, 0.16, 0.28, 0.13])
    gx.set_xlim(-0.6, 9.6)
    gx.set_ylim(-0.7, 1.7)
    gx.set_aspect("equal")
    gx.axis("off")
    order = np.sort(nn)[::-1]
    for i, y in enumerate(order):
        cx, cy = i % 10, 1 - i // 10
        (flake if y else cross)(gx, cx, cy, 0.34 if y else 0.24, SNOW if y else MID)
    k = int(nn.sum())
    fig.text(0.37, 0.115, f"{k} of 20 had snow a week later", fontsize=11, color=SNOW, weight="bold")
    fig.text(0.37, 0.025, "A simplified picture: TabPFN-4 weighs every example by how\nsimilar it is, in a way it learned during pre-training.",
             fontsize=9.5, color=MID, style="italic")

    fx = fig.add_axes([0.71, 0.17, 0.25, 0.08])
    fx.set_xlim(0, 1)
    fx.set_ylim(-1, 1)
    fx.axis("off")
    fx.plot([0, 1], [0, 0], color="#bbb", lw=0.8)
    for t in (0, 0.5, 1):
        fx.plot([t, t], [-0.15, 0.15], color="#bbb", lw=0.8)
        fx.text(t, -0.7, f"{t:.0%}", ha="center", fontsize=9, color="#888")
    fx.plot([q.clim_rate] * 2, [-0.35, 0.35], color=MID, lw=1)
    fx.text(q.clim_rate, 0.55, f"usual {q.clim_rate:.0%}", ha="right", fontsize=9, color=MID)
    fx.plot(p, 0, "o", color=ACC, ms=9)
    fig.text(0.71, tops - 0.075, f"{p:.0%}", fontsize=34, color=ACC, weight="bold", va="top")
    fig.text(0.80, tops - 0.09, "chance of at least\n1 inch of snow\non Christmas Day", fontsize=10.5, color="#444", va="top")
    fig.text(0.71, 0.115, "What happened: 8 cm of snow on the ground.", fontsize=11, color=SNOW, weight="bold")
    fig.text(0.71, 0.025, "The answer leans on the past examples and\ntoday's readings together. Nothing is stored.",
             fontsize=9.5, color=MID, style="italic")

    fig.savefig(OUT / "how_it_works_sketch.png", facecolor="white")
    print("p", round(p, 3), "nn", int(nn.sum()), "clim", round(q.clim_rate, 3))


if __name__ == "__main__":
    main()
