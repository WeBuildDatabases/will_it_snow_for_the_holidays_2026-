"""The issue date must be a fully posted day, not the newest day NOAA has started to post."""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from daily_forecast import pick_issue_date  # noqa: E402

# US+CA snow-depth reports per day as NOAA had them on Dec 12, 2026 (Dec 10 down to Nov 26).
DEC12 = [2008, 4192, 4534, 4954, 5082, 4859, 4895, 4975, 4889, 5000, 5350, 5141, 4989, 4831, 4726]


def days(counts, newest=dt.date(2026, 12, 10)):
    return [(newest - dt.timedelta(days=k), n) for k, n in enumerate(counts)]


def test_skips_a_half_posted_day():
    # Dec 10 had 2,008 reports (over the old 2,000 floor) but was only about 40% posted.
    assert pick_issue_date(days(DEC12)) == dt.date(2026, 12, 9)


def test_uses_newest_day_when_it_is_full():
    assert pick_issue_date(days([4900] + DEC12[1:])) == dt.date(2026, 12, 10)


def test_skips_two_thin_days():
    assert pick_issue_date(days([900, 2100] + DEC12[2:])) == dt.date(2026, 12, 8)


def test_floor_still_applies_with_little_history():
    assert pick_issue_date(days([1500, 2500])) == dt.date(2026, 12, 9)
    assert pick_issue_date(days([2500])) == dt.date(2026, 12, 10)
