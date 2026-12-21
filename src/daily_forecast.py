"""Daily forecast scorecard: pull the latest NOAA data, forecast 7 days ahead, score old forecasts.

Setup chosen on 6 Dec 2026: TabPFN-4 with context = the last 21 days of this winter's
observed rows (all eligible stations) + 100k rows of history (the seed-0 nested sample of
the pre-registered training pool, winters 2004-05 to 2022-23). Question rows: every eligible
station that reported snow depth on the issue date D; target date T = D + 7.

Features are computed with the same definitions as src/build_features.py (checked by
`--selftest`, which rebuilds last winter's rows and compares them with data/features.parquet).

Outputs (append-only, guesses are never rewritten):
  results/scorecard/forecasts.csv   issue_date, target_date, ID, p, clim_rate
  results/scorecard/scorecard.json  per-station guesses and outcomes, for the page

Usage:
  python src/daily_forecast.py --refresh           # re-download this year's NOAA files
  python src/daily_forecast.py --estimate          # cost estimate, no API call
  python src/daily_forecast.py                     # forecast for the latest issue date
  python src/daily_forecast.py --score-only        # update outcomes and JSON only
  python src/daily_forecast.py --selftest
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from run_experiments import FEATURES  # noqa: E402

OUT = Path("results/scorecard")
CTX_DAYS = 21
N_HIST = 100_000
# NOAA posts each day's reports over about three days: on the first refresh a day holds roughly 40%
# of its stations, the next day about 85%. A day is used as an issue date only once it is nearly
# full, because each date is forecast once and stations that post later would never get a forecast.
MIN_STATIONS = 2000  # floor: never use a day with fewer SNWD reports than this
MIN_SHARE = 0.8      # and it needs this share of the usual daily count
BASE_DAYS = 14       # usual count = median over this many days before it


def daily_table(con, cfg, start: dt.date):
    raw, d = cfg["paths"]["raw"], cfg["data"]
    country = " OR ".join(f"ID LIKE '{c}%'" for c in d["countries"])
    els = ",".join(f"'{e}'" for e in d["elements"])
    years = sorted({start.year, dt.date.today().year, start.year + 1})
    files = [f"'{raw}/by_year/YEAR={y}/ELEMENT=*/*.parquet'" for y in years
             if Path(f"{raw}/by_year/YEAR={y}").exists()]
    con.sql(f"""
    CREATE OR REPLACE TABLE obs AS
    SELECT ID, strptime(DATE, '%Y%m%d')::DATE AS dt, ELEMENT AS el, DATA_VALUE AS v
    FROM read_parquet([{",".join(files)}], hive_partitioning=true)
    WHERE ELEMENT IN ({els}) AND ({country}) AND Q_FLAG IS NULL
      AND strptime(DATE, '%Y%m%d')::DATE >= DATE '{start}'
    """)
    con.sql("""
    CREATE OR REPLACE TABLE daily AS
    SELECT ID, dt,
      max(v) FILTER (WHERE el='SNWD') AS snwd, max(v) FILTER (WHERE el='SNOW') AS snow,
      max(v) FILTER (WHERE el='PRCP') / 10.0 AS prcp, max(v) FILTER (WHERE el='TMAX') / 10.0 AS tmax,
      max(v) FILTER (WHERE el='TMIN') / 10.0 AS tmin
    FROM obs SEMI JOIN (SELECT DISTINCT ID FROM obs WHERE el='SNWD') USING (ID)
    GROUP BY ID, dt
    """)
    con.sql("DROP TABLE obs")
    con.sql("""
    CREATE OR REPLACE TABLE roll AS
    SELECT ID, dt, snwd,
      sum(snow) OVER w7 AS snow_7d, sum(prcp) OVER w7 AS prcp_7d,
      avg(tmax) OVER w7 AS tmax_7d, avg(tmin) OVER w7 AS tmin_7d,
      count(*) FILTER (WHERE tmin < 0) OVER w7 AS frost_days_7d,
      count(tmin) OVER w7 AS tmin_obs_7d, count(prcp) OVER w7 AS prcp_obs_7d,
      count(snow) OVER w7 AS snow_obs_7d, max(snwd) OVER w7 AS snwd_max_7d,
      max(CASE WHEN snwd IS NOT NULL THEN dt END) OVER w14 AS last_snwd_dt
    FROM daily
    WINDOW w7 AS (PARTITION BY ID ORDER BY dt RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW),
           w14 AS (PARTITION BY ID ORDER BY dt RANGE BETWEEN INTERVAL 13 DAYS PRECEDING AND CURRENT ROW)
    """)
    con.sql(f"""
    CREATE OR REPLACE TABLE stations AS
    SELECT trim(substr(line, 1, 11)) AS ID, CAST(trim(substr(line, 13, 8)) AS DOUBLE) AS lat,
           CAST(trim(substr(line, 22, 9)) AS DOUBLE) AS lon, CAST(trim(substr(line, 32, 6)) AS DOUBLE) AS elev,
           trim(substr(line, 39, 2)) AS state, trim(substr(line, 42, 30)) AS name
    FROM read_csv('{raw}/ghcnd-stations.txt', columns={{'line':'VARCHAR'}}, delim='\\x01', header=false, quote='')
    """)
    con.sql("UPDATE stations SET elev = NULL WHERE elev <= -999")


CACHE = OUT / "cache"


def climatology(con, cfg):
    """Same as build_features: share of snow-covered reports within +/-15 days of the day of
    the winter, over each station's training winters. Built from the train split, and cached
    (Nov-Mar days only) so a fresh machine doesn't need data/features.parquet."""
    cache = CACHE / "clim.parquet"
    if cache.exists():
        con.sql(f"CREATE OR REPLACE TABLE clim AS SELECT * FROM '{cache}'")
        return
    thr = int(cfg["task"]["snow_threshold_mm"])
    con.sql(f"""
    CREATE OR REPLACE TABLE clim AS
    WITH tr AS (
      SELECT ID, least(datediff('day', make_date(winter, 7, 1), t), 364) AS wd, (snwd_t >= {thr})::INT AS y
      FROM '{cfg["paths"]["features"]}' WHERE split = 'train'
    ), wd AS (SELECT range AS wd FROM range(0, 365))
    SELECT tr.ID, wd.wd, sum(y) / count(*) AS clim_rate, count(*) AS clim_n
    FROM tr JOIN wd ON abs(tr.wd - wd.wd) <= 15 GROUP BY tr.ID, wd.wd
    """)
    CACHE.mkdir(parents=True, exist_ok=True)
    con.sql(f"COPY (SELECT * FROM clim WHERE wd BETWEEN 130 AND 260) TO '{cache}' (FORMAT parquet, COMPRESSION zstd)")


def features(con, cfg, targets: str) -> pd.DataFrame:
    """targets: SQL with columns ID, t (target date), snwd_t (NULL when unknown yet)."""
    lead, thr = int(cfg["task"]["lead_days"]), int(cfg["task"]["snow_threshold_mm"])
    unseen_mod = round(1 / cfg["splits"]["unseen_station_frac"])
    lag = lambda k: f"g.t - INTERVAL {k} DAYS"  # noqa: E731
    return con.sql(f"""
    WITH g AS ({targets})
    SELECT g.ID, g.t, s.lat, s.lon, s.elev, s.name, s.state, substr(g.ID, 1, 3) AS network,
      CASE WHEN md5_number(g.ID) % {unseen_mod} = 0 THEN 1 ELSE 0 END AS unseen_station,
      sin(2*pi()*dayofyear(g.t)/365.25) AS doy_sin, cos(2*pi()*dayofyear(g.t)/365.25) AS doy_cos,
      r0.snwd AS snwd_lag{lead}, r1.snwd AS snwd_lag{lead+1}, r4.snwd AS snwd_lag{lead+4},
      ra.snwd_max_7d, ra.snow_7d, ra.prcp_7d, ra.tmax_7d, ra.tmin_7d,
      ra.frost_days_7d, ra.tmin_obs_7d, ra.prcp_obs_7d, ra.snow_obs_7d,
      date_diff('day', g.t, ra.dt) * -1 - {lead} AS window_age_days,
      date_diff('day', ra.last_snwd_dt, g.t) AS days_since_snwd,
      CASE WHEN md5_number(g.ID) % {unseen_mod} = 0 THEN NULL ELSE c.clim_rate END AS clim_rate,
      CASE WHEN md5_number(g.ID) % {unseen_mod} = 0 THEN NULL ELSE c.clim_n END AS clim_n,
      g.snwd_t, CASE WHEN g.snwd_t IS NULL THEN NULL ELSE (g.snwd_t >= {thr})::INT END AS y_snow
    FROM g JOIN stations s USING (ID)
    LEFT JOIN roll r0 ON r0.ID = g.ID AND r0.dt = {lag(lead)}
    ASOF LEFT JOIN roll ra ON ra.ID = g.ID AND ra.dt <= {lag(lead)}
    LEFT JOIN roll r1 ON r1.ID = g.ID AND r1.dt = {lag(lead+1)}
    LEFT JOIN roll r4 ON r4.ID = g.ID AND r4.dt = {lag(lead+4)}
    LEFT JOIN clim c ON c.ID = g.ID
      AND c.wd = least(datediff('day', make_date(CASE WHEN month(g.t) >= 7 THEN year(g.t) ELSE year(g.t)-1 END, 7, 1), g.t), 364)
    """).df()


def eligible(con, cfg, winter_start: dt.date, upto: dt.date):
    """Stations whose winter so far passes the build_features completeness rule (SNWD on
    >= 80% of PRCP days), with at least 7 SNWD reports."""
    q = cfg["data"]["min_snwd_completeness"]
    con.sql(f"""
    CREATE OR REPLACE TABLE elig AS
    SELECT ID FROM daily WHERE dt BETWEEN DATE '{winter_start}' AND DATE '{upto}'
    GROUP BY ID
    HAVING count(snwd) >= 7 AND (count(prcp) = 0 OR count(snwd) FILTER (WHERE prcp IS NOT NULL) >= {q} * count(prcp))
    """)


def pick_issue_date(counts):
    """Newest fully posted day. counts: (date, SNWD reports) pairs, newest first."""
    for i, (d_, n) in enumerate(counts):
        earlier = sorted(c for _, c in counts[i + 1:i + 1 + BASE_DAYS])
        usual = earlier[len(earlier) // 2] if earlier else 0
        if n >= max(MIN_STATIONS, MIN_SHARE * usual):
            return d_
    return counts[-1][0]


def latest_issue_date(con) -> dt.date:
    rows = con.sql(f"SELECT dt, count(snwd) n FROM daily GROUP BY dt ORDER BY dt DESC LIMIT {10 + BASE_DAYS}").fetchall()
    return pick_issue_date(rows)


def history(cfg) -> pd.DataFrame:
    cache = CACHE / "hist100k_seed0.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from run_experiments import load, nested_sample
    train, _, _ = load(cfg, [])
    h = nested_sample(train, N_HIST, 0)[["y_snow", *FEATURES]].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    h.to_parquet(cache, compression="zstd")
    return h


def winter_start_for(d: dt.date) -> dt.date:
    y = d.year if d.month >= 7 else d.year - 1
    return dt.date(y, 11, 15)


def run(cfg, args):
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.sql("SET memory_limit='6GB'")
    today = dt.date.today()
    ws = winter_start_for(today)
    daily_table(con, cfg, ws - dt.timedelta(days=40))
    climatology(con, cfg)
    latest = latest_issue_date(con) if not args.issue_date else dt.date.fromisoformat(args.issue_date)
    fc_path = OUT / "forecasts.csv"
    done = set(pd.read_csv(fc_path).issue_date) if fc_path.exists() else set()
    # Catch up on any issue dates missed since the last run (each date is forecast once).
    dates = [latest]
    if done and not args.issue_date:
        last = max(dt.date.fromisoformat(x) for x in done)
        dates = [last + dt.timedelta(days=k) for k in range(1, (latest - last).days + 1)] or [latest]
    for D in dates:
        forecast_one(con, cfg, args, ws, D, done, fc_path)
        if args.estimate:
            return
    score(con, cfg, latest)


def forecast_one(con, cfg, args, ws, D, done, fc_path):
    lead = int(cfg["task"]["lead_days"])
    print(f"issue date D = {D}, target T = {D + dt.timedelta(days=lead)}")
    eligible(con, cfg, ws, D)
    if not args.score_only and str(D) not in done:
        ctx_lo = max(ws, D - dt.timedelta(days=CTX_DAYS - 1))
        cur = features(con, cfg, f"""SELECT ID, dt AS t, snwd AS snwd_t FROM daily SEMI JOIN elig USING (ID)
            WHERE snwd IS NOT NULL AND dt BETWEEN DATE '{ctx_lo}' AND DATE '{D}'""")
        T = D + dt.timedelta(days=lead)
        q = features(con, cfg, f"""SELECT ID, DATE '{T}' AS t, NULL::DOUBLE AS snwd_t FROM daily SEMI JOIN elig USING (ID)
            WHERE dt = DATE '{D}' AND snwd IS NOT NULL""")
        hist = history(cfg)
        X = pd.concat([cur[FEATURES], hist[FEATURES]]).astype("float32")
        y = np.concatenate([cur.y_snow.to_numpy(), hist.y_snow.to_numpy()]).astype(int)
        print(f"context {len(X):,} rows ({len(cur):,} this winter + {len(hist):,} history); questions {len(q):,}")
        os.environ.setdefault("TABPFN_TOKEN", os.environ.get("TABPFN_ACCESS_TOKEN", ""))
        from tabpfn_client.cost import estimate_cost
        est = float(estimate_cost(X, q[FEATURES].astype("float32"), model_version="v4").estimated_cost)
        print(f"estimated cost {est:,.0f} credits")
        if args.estimate:
            return
        if est > args.max_cost:
            sys.exit(f"estimate {est:,.0f} is above --max-cost {args.max_cost:,.0f}; not running")
        import tabpfn_client as tc
        from tabpfn_client import TabPFNClassifier
        before = tc.get_api_usage()
        m = TabPFNClassifier(random_state=0)
        m.fit(X, y)
        p = m.predict_proba(q[FEATURES].astype("float32"))[:, 1]
        after = tc.get_api_usage()
        out = pd.DataFrame({"issue_date": str(D), "target_date": str(T), "ID": q.ID,
                            "p": np.round(p, 4), "clim_rate": q.clim_rate.round(4)})
        out.to_csv(fc_path, mode="a", header=not fc_path.exists(), index=False)
        with open(OUT / "runs.jsonl", "a") as f:
            f.write(json.dumps(dict(issue_date=str(D), n_context=len(X), n_current=len(cur), n_questions=len(q),
                                    est_cost=est, usage_before=str(before), usage_after=str(after))) + "\n")
        print(f"wrote {len(out):,} forecasts for {T}")
    elif str(D) in done:
        print(f"forecasts for issue date {D} already exist")


def score(con, cfg, D: dt.date):
    fc_path = OUT / "forecasts.csv"
    if not fc_path.exists():
        return
    thr = int(cfg["task"]["snow_threshold_mm"])
    fc = pd.read_csv(fc_path)
    con.register("fc", fc)
    df = con.sql(f"""
    SELECT f.*, s.name, s.state, s.lat, s.lon, s.elev, d.snwd,
      CASE WHEN d.snwd IS NULL THEN NULL ELSE (d.snwd >= {thr})::INT END AS y
    FROM fc f JOIN stations s USING (ID)
    LEFT JOIN daily d ON d.ID = f.ID AND d.dt = CAST(f.target_date AS DATE)
    """).df()
    df["due"] = pd.to_datetime(df.target_date).dt.date <= D
    scored = df[df.due & df.y.notna()]
    summ = {}
    if len(scored):
        b = float(((scored.p - scored.y) ** 2).mean())
        cl = scored.dropna(subset=["clim_rate"])
        summ = dict(n=int(len(scored)), right=int(((scored.p >= .5) == (scored.y == 1)).sum()), brier=round(b, 4),
                    brier_model_on_clim_rows=round(float(((cl.p - cl.y) ** 2).mean()), 4) if len(cl) else None,
                    brier_clim=round(float(((cl.clim_rate - cl.y) ** 2).mean()), 4) if len(cl) else None,
                    n_clim=int(len(cl)))
    st = {}
    rnd = lambda v: None if pd.isna(v) else round(float(v), 3)
    for sid, g in df.groupby("ID"):
        g = g.sort_values("target_date")  # oldest first, so the last entry is the latest guess
        r = g.iloc[-1]
        # f rows: [target_date, p, outcome or None, usual rate for that date]
        st[sid] = dict(n=r["name"].title(), r=r.state, la=round(r.lat, 3), lo=round(r.lon, 3),
                       e=None if pd.isna(r.elev) else int(r.elev),
                       c=rnd(r.clim_rate),
                       f=[[t, round(float(p), 3), (None if (pd.isna(y) or not due) else int(y)), rnd(c)]
                          for t, p, y, due, c in zip(g.target_date, g.p, g.y, g.due, g.clim_rate)])
    js = dict(updated=str(dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes")), data_through=str(D),
              first_issue=str(fc.issue_date.min()), summary=summ, stations=st)
    (OUT / "scorecard.json").write_text(json.dumps(js, separators=(",", ":")))
    print("scorecard:", summ, f"{len(st):,} stations")


def refresh(cfg):
    raw = Path(cfg["paths"]["raw"])
    y = dt.date.today().year
    for yr in sorted({y, (dt.date.today() - dt.timedelta(days=40)).year}):
        shutil.rmtree(raw / "by_year" / f"YEAR={yr}", ignore_errors=True)
        subprocess.run([sys.executable, "src/download.py", "--first-year", str(yr), "--last-year", str(yr)], check=True)
    (raw / "ghcnd-stations.txt").unlink(missing_ok=True)
    subprocess.run([sys.executable, "src/download.py", "--first-year", str(y), "--last-year", str(y)], check=True)


def selftest(cfg):
    """Rebuild last winter's (2025-26) observed rows for two dates and compare with features.parquet."""
    con = duckdb.connect()
    daily_table(con, cfg, dt.date(2025, 10, 1))
    climatology(con, cfg)
    ref = con.sql(f"SELECT * FROM '{cfg['paths']['features']}' WHERE split='live' AND t IN (DATE '2025-12-18', DATE '2026-01-20')").df()
    con.register("ref", ref)
    mine = features(con, cfg, "SELECT ID, t, snwd_t FROM ref")
    m = ref.merge(mine, on=["ID", "t"], suffixes=("_ref", "_new"))
    bad = []
    for f in FEATURES:
        a, b = m[f + "_ref"].astype(float), m[f + "_new"].astype(float)
        ok = np.isclose(a, b, equal_nan=True, rtol=1e-4, atol=1e-4)
        if not ok.all():
            bad.append((f, int((~ok).sum())))
    print(f"compared {len(m):,} rows: " + ("all features match" if not bad else f"mismatches {bad}"))
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--issue-date")
    ap.add_argument("--max-cost", type=float, default=400_000)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.selftest:
        sys.exit(0 if selftest(cfg) else 1)
    if a.refresh:
        refresh(cfg)
    run(cfg, a)


if __name__ == "__main__":
    main()
