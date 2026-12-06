"""Preview 2026 white-Christmas map from station climatology (no API calls).

For each station: share of snow-depth reports >= 25 mm between 18 Dec and 1 Jan,
across winters 2004-05 to 2025-26 (at least 20 reports). This is the climatology
baseline map; the 7-day-lead TabPFN-4 forecast replaces it on 21 Dec.
Also marks stations with snow on the ground in their latest 2026 report.
"""
import duckdb
import matplotlib
import yaml
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cfg = yaml.safe_load(open("config.yaml"))
path, raw = cfg["paths"]["features"], cfg["paths"]["raw"]
con = duckdb.connect()
clim = con.sql(f"""
  SELECT ID, any_value(lat) lat, any_value(lon) lon, avg(y_snow) p, count(*) n
  FROM '{path}'
  WHERE (month(t) = 12 AND day(t) >= 18) OR (month(t) = 1 AND day(t) <= 1)
  GROUP BY ID HAVING count(*) >= 20""").df()
now = con.sql(f"""
  WITH r AS (SELECT ID, strptime(DATE,'%Y%m%d')::DATE dt, DATA_VALUE v
    FROM read_parquet('{raw}/by_year/YEAR=2026/ELEMENT=SNWD/*.parquet', hive_partitioning=false)
    WHERE Q_FLAG IS NULL AND (ID LIKE 'US%' OR ID LIKE 'CA%') AND DATE >= '20261125')
  SELECT ID, arg_max(v, dt) v, max(dt) dt FROM r GROUP BY ID""").df()
m = clim.merge(now, on="ID", how="left")
m = m[(m.lon > -170) & (m.lon < -50) & (m.lat > 24)]
m.to_csv("results/preview_map_2026.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 6.2))
sc = ax.scatter(m.lon, m.lat, c=m.p, cmap="Blues", vmin=0, vmax=1, s=6, linewidths=0)
snow = m[m.v >= 25]
ax.scatter(snow.lon, snow.lat, s=10, facecolors="none", edgecolors="#d2332b", linewidths=0.5,
           label=f"snow on the ground now ({len(snow):,} stations, latest report since 25 Nov)")
ax.set_xlim(-170, -52); ax.set_ylim(24, 72); ax.set_aspect(1.35)
ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
ax.set_title("Preview: chance of a white Christmas by station (climatology, 2004–2025)")
cb = fig.colorbar(sc, ax=ax, shrink=0.8); cb.set_label("share of 18 Dec–1 Jan reports with ≥ 25 mm snow depth")
ax.legend(loc="lower left", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("results/fig_preview_map_2026.png", dpi=150)
print(len(m), "stations;", round((m.p >= 0.5).mean(), 3), "share with >=50% odds;", len(snow), "with snow now;", now.dt.max())
