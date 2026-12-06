"""How TabPFN-4 made one real forecast (Minneapolis-St Paul airport, Christmas 2024).

Uses only local data: raw GHCN rows, data/features.parquet, the cached 100k history sample and
the saved TabPFN-4 100k test predictions. No API credits.
Writes results/how_it_works.png (laptop) and results/how_it_works_phone.png.
"""
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def blank(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def flake(ax, x, y, s, c):
    for a in (0, 60, 120):
        t = np.radians(a)
        ax.plot([x - s * np.sin(t), x + s * np.sin(t)], [y - s * np.cos(t), y + s * np.cos(t)], color=c, lw=1.3,
                solid_capstyle="round")


def cross(ax, x, y, s, c):
    ax.plot([x - s, x + s], [y - s, y + s], color=c, lw=1.2)
    ax.plot([x - s, x + s], [y + s, y - s], color=c, lw=1.2)


def timeline(ax, raw, phone):
    days = raw.index
    seen = days <= ISSUE
    ax.bar(days[seen], raw.SNWD[seen] / 25.4, width=0.8, color=DARK)
    ax.bar(days[~seen], raw.SNWD[~seen] / 25.4, width=0.8, color=LIGHT)
    iss, tgt = pd.Timestamp(ISSUE), pd.Timestamp(TARGET)
    h = pd.Timedelta(hours=1)
    ax.axvspan(iss + 12 * h, days.max() + 24 * h, color="#f3f3f3", zorder=0)
    ax.axvline(iss, color=ACC, lw=1)
    fs = 11 if phone else 10.5
    ax.text(iss - 10 * h, 6.15, "18 Dec: forecast made.\nGround is bare.", ha="right", va="top", color=ACC, fontsize=fs)
    ax.text(iss + 20 * h, 6.15, "Hidden from the model" if phone else "Everything to the right is hidden from the model",
            va="top", color=MID, fontsize=fs - 0.5, style="italic")
    ax.text(pd.Timestamp("2024-12-20") + 14 * h, 5.35,
            "19 Dec: 5.5 in\nof new snow" if phone else "19 Dec: 5.5 inches of new snow\n(the model couldn't see it coming)",
            fontsize=fs - 1, color="#555", va="top")
    ax.annotate("25 Dec:\n3 in" if phone else "25 Dec, the day forecast:\n3 inches on the ground",
                xy=(tgt, 3.2), xytext=(pd.Timestamp("2024-12-27") + (20 if phone else 14) * h, 4.0 if phone else 3.0), va="top",
                fontsize=fs - 0.5, color=SNOW, weight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color=SNOW))
    ax.set_ylim(0, 6.3)
    ax.set_xlim(days.min() - 17 * h, days.max() + 17 * h)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999")
    ax.set_yticks([0, 2, 4])
    ax.set_yticklabels(["0", "2", "4 in"], color="#666", fontsize=fs - 1)
    ticks = pd.to_datetime(["2024-12-01", "2024-12-08", "2024-12-18", "2024-12-25", "2024-12-31"] if phone else
                           ["2024-12-01", "2024-12-08", "2024-12-15", "2024-12-18", "2024-12-25", "2024-12-31"])
    ax.set_xticks(ticks)
    ax.set_xticklabels([t.strftime("%-d Dec") for t in ticks], color="#666", fontsize=fs - 1)
    ax.tick_params(length=0)
    ax.text(0, 1.08, "Snow on the ground, Dec 2024" if phone else "Snow on the ground each day at the station, December 2024", transform=ax.transAxes,
            fontsize=fs, color="#333")


def step1(ax, q, fs):
    ax.text(0, 0.97, "1  What it knew on 18 Dec", fontsize=fs + 2, weight="bold", va="top")
    rows = [("Snow on the ground", "none"), ("New snow, past week", f"{q.snow_7d / 25.4:.1f} in"),
            ("Average high, past week", f"{q.tmax_7d * 9 / 5 + 32:.0f} °F"), ("Average low, past week", f"{q.tmin_7d * 9 / 5 + 32:.0f} °F"),
            ("Usually white at Christmas here", f"{q.clim_rate:.0%}")]
    for i, (k, v) in enumerate(rows):
        y = 0.76 - i * 0.12
        ax.text(0, y, k, fontsize=fs, color="#444")
        ax.text(1, y, v, fontsize=fs, color="#111", ha="right", weight="bold")
        ax.plot([0, 1], [y - 0.04, y - 0.04], color="#e4e4e4", lw=0.6)
    ax.text(0, 0.0, "The station's own measurements.\nNo weather forecasts, radar\nor storm tracks." if fs > 11 else "The station's own measurements.\nNo weather forecasts, radar or storm tracks.",
            fontsize=fs - 1, color=MID, style="italic")


def step2(fig, rect, nn, fs):
    ax = blank(fig, rect)
    ax.text(0, 0.97, "2  What it learned from", fontsize=fs + 2, weight="bold", va="top")
    ax.text(0, 0.80, "100,000 past station-days, each with\nwhat happened a week later.\nThe 20 most like today:" if fs > 11 else
            "100,000 past station-days, each with what\nhappened a week later. The 20 most like today:",
            fontsize=fs, color="#444", va="top")
    x0, y0, w, h = rect
    gx = fig.add_axes([x0, y0 + h * (0.36 if fs > 11 else 0.30), w, h * (0.22 if fs > 11 else 0.30)])
    gx.set_xlim(-0.6, 9.6)
    gx.set_ylim(-0.7, 1.7)
    gx.set_aspect("equal")
    gx.axis("off")
    for i, y in enumerate(np.sort(nn)[::-1]):
        (flake if y else cross)(gx, i % 10, 1 - i // 10, 0.34 if y else 0.24, SNOW if y else MID)
    ax.text(0, 0.24 if fs > 11 else 0.19, f"{int(nn.sum())} of 20 had snow a week later", fontsize=fs + 0.5, color=SNOW, weight="bold")
    ax.text(0, 0.0, "A simplified picture: TabPFN-4 weighs\nevery example by how similar it is,\nin a way it learned in advance." if fs > 11 else
            "A simplified picture: TabPFN-4 weighs every example\nby how similar it is, in a way it learned in advance.",
            fontsize=fs - 1, color=MID, style="italic")


def step3(fig, rect, q, p, fs):
    ax = blank(fig, rect)
    ax.text(0, 0.97, "3  Its answer", fontsize=fs + 2, weight="bold", va="top")
    ax.text(0, 0.80, f"{p:.0%}", fontsize=34, color=ACC, weight="bold", va="top")
    ax.text(0.36, 0.78, "chance of at least\n1 inch of snow\non Christmas Day", fontsize=fs, color="#444", va="top")
    x0, y0, w, h = rect
    fx = fig.add_axes([x0, y0 + h * (0.40 if fs > 11 else 0.28), w * 0.92, h * (0.13 if fs > 11 else 0.16)])
    fx.set_xlim(0, 1)
    fx.set_ylim(-1, 1)
    fx.axis("off")
    fx.plot([0, 1], [0, 0], color="#bbb", lw=0.8)
    for t in (0, 0.5, 1):
        fx.plot([t, t], [-0.15, 0.15], color="#bbb", lw=0.8)
        fx.text(t, -0.8, f"{t:.0%}", ha="center", fontsize=fs - 1.5, color="#888")
    fx.plot([q.clim_rate] * 2, [-0.35, 0.35], color=MID, lw=1)
    fx.text(q.clim_rate - 0.02, 0.5, f"usual {q.clim_rate:.0%}", ha="right", fontsize=fs - 1.5, color=MID)
    fx.plot(p, 0, "o", color=ACC, ms=9)
    ax.text(0, 0.19 if fs <= 11 else 0.235, "What happened: 3 inches of snow\non the ground." if fs > 11 else "What happened: 3 inches on the ground.", fontsize=fs + 0.5, color=SNOW, weight="bold")
    ax.text(0, 0.0, "The answer comes from the past examples\nand today's readings together.\nNothing is stored." if fs > 11 else
            "The answer comes from the past examples and\ntoday's readings together. Nothing is stored.",
            fontsize=fs - 1, color=MID, style="italic")


def laptop(raw, q, p, nn):
    fig = plt.figure(figsize=(11, 6.4))
    timeline(fig.add_axes([0.05, 0.58, 0.9, 0.33]), raw, False)
    step1(blank(fig, [0.05, 0.03, 0.26, 0.42]), q, 10.5)
    step2(fig, [0.37, 0.03, 0.28, 0.42], nn, 10.5)
    step3(fig, [0.71, 0.03, 0.26, 0.42], q, p, 10.5)
    fig.savefig(OUT / "how_it_works.png", facecolor="white")
    plt.close(fig)


def phone(raw, q, p, nn):
    fig = plt.figure(figsize=(4.2, 13.6))
    timeline(fig.add_axes([0.15, 0.785, 0.82, 0.17]), raw, True)
    step1(blank(fig, [0.04, 0.515, 0.92, 0.215]), q, 12)
    step2(fig, [0.04, 0.265, 0.92, 0.215], nn, 12)
    step3(fig, [0.04, 0.015, 0.92, 0.215], q, p, 12)
    fig.savefig(OUT / "how_it_works_phone.png", facecolor="white")
    plt.close(fig)


def main():
    raw, q, p, nn = data()
    laptop(raw, q, p, nn)
    phone(raw, q, p, nn)
    print("p", round(p, 3), "nn", int(nn.sum()), "clim", round(q.clim_rate, 3))


if __name__ == "__main__":
    main()
