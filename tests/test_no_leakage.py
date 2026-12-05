"""Checks that no feature uses data from after the lead cutoff (T - lead_days).

Run after `make features`:  python -m pytest tests/
Uses a sample of feature rows and recomputes the lagged values from raw GHCN.
"""
from pathlib import Path

import duckdb
import pytest
import yaml

CFG = yaml.safe_load(open("config.yaml"))
FEAT = CFG["paths"]["features"]
RAW = CFG["paths"]["raw"]
LEAD = CFG["task"]["lead_days"]

pytestmark = pytest.mark.skipif(not Path(FEAT).exists(), reason="features not built")


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect()
    c.sql(f"""CREATE TABLE s AS SELECT * FROM '{FEAT}'
              WHERE split IN ('train','test') USING SAMPLE 20000 ROWS (reservoir, 7)""")
    c.sql(f"""CREATE TABLE raw AS
      SELECT ID, strptime(DATE,'%Y%m%d')::DATE dt, DATA_VALUE v
      FROM read_parquet('{RAW}/by_year/*/ELEMENT=SNWD/*.parquet', hive_partitioning=false)
      WHERE Q_FLAG IS NULL AND ID IN (SELECT DISTINCT ID FROM s)""")
    return c


def test_point_lags_match_raw(con):
    for k in (LEAD, LEAD + 1, LEAD + 4):
        bad = con.sql(f"""SELECT count(*) FROM s LEFT JOIN raw r
            ON r.ID = s.ID AND r.dt = s.t - INTERVAL {k} DAYS
            WHERE s.snwd_lag{k} IS DISTINCT FROM r.v""").fetchall()[0][0]
        assert bad == 0, f"snwd_lag{k} differs from raw SNWD at T-{k} in {bad} rows"


def test_window_features_end_at_cutoff(con):
    # snwd_max_7d is the max over the 7 days ending window_age_days before T-lead.
    assert con.sql("SELECT min(window_age_days) FROM s").fetchall()[0][0] >= 0
    bad = con.sql(f"""SELECT count(*) FROM s, LATERAL (
        SELECT max(v) m FROM raw r WHERE r.ID = s.ID
          AND r.dt BETWEEN s.t - INTERVAL (s.window_age_days + {LEAD + 6}) DAYS
                       AND s.t - INTERVAL (s.window_age_days + {LEAD}) DAYS) x
        WHERE s.snwd_max_7d IS DISTINCT FROM x.m""").fetchall()[0][0]
    assert bad == 0
    assert con.sql("SELECT min(days_since_snwd) FROM s").fetchall()[0][0] >= LEAD


def test_climatology_uses_prior_winters_only(con):
    # A station's first winter in the data must have no climatology.
    bad = con.sql(f"""WITH first AS (
        SELECT ID, min(winter) w FROM '{FEAT}' GROUP BY ID)
        SELECT count(*) FROM s JOIN first USING (ID)
        WHERE s.winter = first.w AND s.clim_rate IS NOT NULL""").fetchall()[0][0]
    assert bad == 0


def test_unseen_stations_never_in_train():
    c = duckdb.connect()
    n = c.sql(f"""SELECT count(*) FROM (SELECT DISTINCT ID FROM '{FEAT}' WHERE split='unseen')
        u JOIN (SELECT DISTINCT ID FROM '{FEAT}' WHERE split IN ('train','val')) t USING (ID)
        """).fetchall()[0][0]
    assert n == 0
    assert c.sql(f"SELECT count(clim_rate) FROM '{FEAT}' WHERE split='unseen'").fetchall()[0][0] == 0
