"""Build the station-day feature table in DuckDB.

One row per (station, target date T) in the winter window where snow depth (SNWD)
was reported at T. Every weather feature uses only observations dated on or before
D = T - lead_days, so a forecast issued on D could have computed it.

Outputs data/features.parquet with a `split` column:
  train  winters <= train_last_winter, seen stations
  val    val_winter, seen stations
  test   test_winter, seen stations
  unseen test_winter, held-out stations (never in train/val, no station climatology)
  live   winters after test_winter (e.g. the current one), seen stations
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import yaml


def build(cfg: dict) -> None:
    raw = cfg["paths"]["raw"]
    d = cfg["data"]
    lead = int(cfg["task"]["lead_days"])
    thr = int(cfg["task"]["snow_threshold_mm"])
    sp = cfg["splits"]
    excl = d.get("exclude_networks", [])
    ws_m, ws_d = map(int, d["window_start"].split("-"))
    we_m, we_d = map(int, d["window_end"].split("-"))
    unseen_mod = round(1 / sp["unseen_station_frac"])

    out = Path(cfg["paths"]["features"])
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.sql("SET preserve_insertion_order=false")
    t0 = time.time()

    country = " OR ".join(f"ID LIKE '{c}%'" for c in d["countries"])
    net_excl = " AND ".join(f"substr(ID,1,3) <> '{n}'" for n in excl) or "TRUE"
    # Daily values, quality-flagged rows dropped. Lag features reach back up to
    # lead+13 days before the window start, so load from 1 Oct.
    els = d["elements"]
    con.sql(f"""
    CREATE TABLE obs AS
    SELECT ID, strptime(DATE, '%Y%m%d')::DATE AS dt, ELEMENT AS el, DATA_VALUE AS v
    FROM read_parquet('{raw}/by_year/*/ELEMENT=*/*.parquet', hive_partitioning=true)
    WHERE ELEMENT IN ({",".join(f"'{e}'" for e in els)})
      AND ({country}) AND {net_excl}
      AND Q_FLAG IS NULL
      AND (month(strptime(DATE, '%Y%m%d')) IN (10, 11, 12, 1, 2, 3))
    """)
    con.sql("""
    CREATE TABLE snwd_stations AS SELECT DISTINCT ID FROM obs WHERE el = 'SNWD'
    """)
    con.sql("""
    CREATE TABLE daily AS
    SELECT ID, dt,
      max(v) FILTER (WHERE el='SNWD') AS snwd,
      max(v) FILTER (WHERE el='SNOW') AS snow,
      max(v) FILTER (WHERE el='PRCP') / 10.0 AS prcp,      -- tenths of mm -> mm
      max(v) FILTER (WHERE el='TMAX') / 10.0 AS tmax,      -- tenths of C -> C
      max(v) FILTER (WHERE el='TMIN') / 10.0 AS tmin
    FROM obs SEMI JOIN snwd_stations USING (ID)
    GROUP BY ID, dt
    """)
    con.sql("DROP TABLE obs")
    print(f"daily table: {con.sql('select count(*) from daily').fetchall()[0][0]:,} rows "
          f"({time.time()-t0:.0f}s)")

    # Station metadata (fixed-width file).
    con.sql(f"""
    CREATE TABLE stations AS
    SELECT trim(substr(line, 1, 11)) AS ID,
           CAST(trim(substr(line, 13, 8)) AS DOUBLE) AS lat,
           CAST(trim(substr(line, 22, 9)) AS DOUBLE) AS lon,
           CAST(trim(substr(line, 32, 6)) AS DOUBLE) AS elev,
           trim(substr(line, 39, 2)) AS state
    FROM read_csv('{raw}/ghcnd-stations.txt', columns={{'line':'VARCHAR'}},
                  delim='\\x01', header=false, quote='')
    """)
    con.sql("UPDATE stations SET elev = NULL WHERE elev <= -999")

    # Rolling aggregates over [D-6, D] where D = T - lead, computed on each row's own
    # date and then shifted forward by `lead` days onto the target.
    con.sql("""
    CREATE TABLE roll AS
    SELECT ID, dt,
      snwd,
      sum(snow)  OVER w7 AS snow_7d,
      sum(prcp)  OVER w7 AS prcp_7d,
      avg(tmax)  OVER w7 AS tmax_7d,
      avg(tmin)  OVER w7 AS tmin_7d,
      count(*) FILTER (WHERE tmin < 0) OVER w7 AS frost_days_7d,
      count(tmin) OVER w7 AS tmin_obs_7d,
      count(prcp) OVER w7 AS prcp_obs_7d,
      count(snow) OVER w7 AS snow_obs_7d,
      max(snwd)  OVER w7 AS snwd_max_7d,
      max(CASE WHEN snwd IS NOT NULL THEN dt END) OVER w14 AS last_snwd_dt
    FROM daily
    WINDOW w7  AS (PARTITION BY ID ORDER BY dt RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW),
           w14 AS (PARTITION BY ID ORDER BY dt RANGE BETWEEN INTERVAL 13 DAYS PRECEDING AND CURRENT ROW)
    """)

    # Target rows. Station-winters must report SNWD on at least `min_snwd_completeness`
    # of the days they report PRCP: networks that skip zero snow-depth reports (e.g.
    # CoCoRaHS, and COOP in some years) otherwise bias the label upward.
    con.sql(f"""
    CREATE TABLE tgt0 AS
    SELECT ID, dt AS t, snwd AS snwd_t, prcp,
      CASE WHEN month(dt) >= 7 THEN year(dt) ELSE year(dt) - 1 END AS winter
    FROM daily
    WHERE ((month(dt) = {ws_m} AND day(dt) >= {ws_d}) OR month(dt) > {ws_m}
           OR month(dt) < {we_m} OR (month(dt) = {we_m} AND day(dt) <= {we_d}))
    """)
    con.sql(f"""
    CREATE TABLE complete AS
    SELECT ID, winter, count(snwd_t) AS n_snwd, count(prcp) AS n_prcp
    FROM tgt0 GROUP BY ID, winter
    HAVING count(snwd_t) >= 30
       AND (count(prcp) = 0 OR count(snwd_t) FILTER (WHERE prcp IS NOT NULL)
            >= {d['min_snwd_completeness']} * count(prcp))
    """)
    con.sql(f"""
    CREATE TABLE tgt AS
    SELECT ID, t, snwd_t, winter FROM tgt0 SEMI JOIN complete USING (ID, winter)
    WHERE snwd_t IS NOT NULL AND winter >= {d['first_year']}
    """)
    print(con.sql("SELECT substr(ID,1,3) net, count(*) n FROM tgt GROUP BY net ORDER BY n DESC"))

    # Station climatology: share of snow-covered reports within +/-15 days of the
    # same day of year. For a row in winter w it uses only that station's PRIOR
    # training winters (< w, and <= train_last_winter), so train rows never see
    # their own label and every station's first winter has no climatology (NaN),
    # the same condition the unseen-station test set is in.
    con.sql(f"""
    CREATE TABLE clim_sw AS
    WITH tr AS (
      SELECT ID, winter, least(datediff('day', make_date(winter, 7, 1), t), 364) AS wd,
             (snwd_t >= {thr})::INT AS y
      FROM tgt WHERE winter <= {sp['train_last_winter']}
    ), wd AS (SELECT range AS wd FROM range(0, 365))
    SELECT tr.ID, tr.winter, wd.wd, sum(y) AS s, count(*) AS n
    FROM tr JOIN wd ON abs(tr.wd - wd.wd) <= 15
    GROUP BY tr.ID, tr.winter, wd.wd
    """)
    con.sql(f"""
    CREATE TABLE clim AS
    WITH w AS (SELECT DISTINCT winter FROM tgt)
    SELECT c.ID, w.winter, c.wd, sum(c.s) / sum(c.n) AS clim_rate, sum(c.n) AS clim_n
    FROM clim_sw c JOIN w ON c.winter < w.winter
    GROUP BY c.ID, w.winter, c.wd
    """)

    lag = lambda k: f"t - INTERVAL {k} DAYS"  # noqa: E731
    con.sql(f"""
    CREATE TABLE feat AS
    SELECT
      g.ID, g.t, g.winter,
      CASE WHEN md5_number(g.ID) % {unseen_mod} = 0 THEN 1 ELSE 0 END AS unseen_station,
      s.lat, s.lon, s.elev,
      substr(g.ID, 1, 3) AS network,
      sin(2*pi()*dayofyear(g.t)/365.25) AS doy_sin,
      cos(2*pi()*dayofyear(g.t)/365.25) AS doy_cos,
      g.winter AS year,
      r0.snwd AS snwd_lag{lead},
      r1.snwd AS snwd_lag{lead+1},
      r4.snwd AS snwd_lag{lead+4},
      ra.snwd_max_7d, ra.snow_7d, ra.prcp_7d, ra.tmax_7d, ra.tmin_7d,
      ra.frost_days_7d, ra.tmin_obs_7d, ra.prcp_obs_7d, ra.snow_obs_7d,
      date_diff('day', g.t, ra.dt) * -1 - {lead} AS window_age_days,
      date_diff('day', ra.last_snwd_dt, g.t) AS days_since_snwd,
      c.clim_rate, c.clim_n,
      g.snwd_t,
      (g.snwd_t >= {thr})::INT AS y_snow
    FROM tgt g
    JOIN stations s USING (ID)
    LEFT JOIN roll r0 ON r0.ID = g.ID AND r0.dt = {lag(lead)}
    -- Window aggregates come from the station's latest row on or before T-lead (a
    -- station with no report exactly at T-lead still gets them, a little staler).
    ASOF LEFT JOIN roll ra ON ra.ID = g.ID AND ra.dt <= {lag(lead)}
    LEFT JOIN roll r1 ON r1.ID = g.ID AND r1.dt = {lag(lead+1)}
    LEFT JOIN roll r4 ON r4.ID = g.ID AND r4.dt = {lag(lead+4)}
    LEFT JOIN clim c ON c.ID = g.ID AND c.winter = g.winter
      AND c.wd = least(datediff('day', make_date(g.winter, 7, 1), g.t), 364)
    """)
    # Held-out stations get no climatology (a new location has no history).
    con.sql("UPDATE feat SET clim_rate = NULL, clim_n = NULL WHERE unseen_station = 1")
    con.sql(f"""
    ALTER TABLE feat ADD COLUMN split VARCHAR;
    UPDATE feat SET split = CASE
      WHEN unseen_station = 1 AND winter = {sp['test_winter']} THEN 'unseen'
      WHEN unseen_station = 1 THEN NULL
      WHEN winter <= {sp['train_last_winter']} THEN 'train'
      WHEN winter = {sp['val_winter']} THEN 'val'
      WHEN winter = {sp['test_winter']} THEN 'test'
      WHEN winter > {sp['test_winter']} THEN 'live'
    END;
    DELETE FROM feat WHERE split IS NULL OR winter < {d['first_year']};
    """)
    con.sql(f"COPY (SELECT * FROM feat ORDER BY split, ID, t) TO '{out}' (FORMAT parquet)")
    print(con.sql("SELECT split, count(*) n, count(DISTINCT ID) stations, "
                  "round(avg(y_snow),3) snow_rate FROM feat GROUP BY split ORDER BY split"))
    print(f"wrote {out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    build(yaml.safe_load(open(ap.parse_args().config)))
