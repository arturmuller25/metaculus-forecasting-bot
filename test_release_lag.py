"""
The replay's price_history must not show FRED values before they were
published (timetravel_agent.released_by, the release_lag guard).

FRED dates an observation by its reference period: September's value of a
monthly series is dated 2026-09-01 although it came out on October 29, so a
replay as of October 20 used to see it (audit of 2026-12-03, DESCARTES.md
par. 5). The guard is on by default in every replay.

Offline: the series are built here and fred_series is stubbed, no network.

    python test_release_lag.py
"""
from __future__ import annotations

import inspect
import os
import sys
from datetime import date, datetime, timedelta, timezone

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.pop("MARKET_CACHE_DIR", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import market_baseline as mb  # noqa: E402
import timetravel_agent as tt  # noqa: E402

failures = 0


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


def month_start(d: date, k: int) -> date:
    m = d.month - 1 + k
    return date(d.year + m // 12, m % 12 + 1, 1)


def series(first: date, last: date, step) -> list[mb.Bar]:
    out, d, v = [], first, 100.0
    while d <= last:
        out.append(mb.Bar(d, v, v))
        d, v = step(d), v + 1
    return out


SERIES = {
    # Monthly, dated the 1st, through September 2026.
    "MONTHLY": series(date(2024, 1, 1), date(2026, 9, 1), lambda d: month_start(d, 1)),
    # Weekly, dated Saturday (week ending), through 2026-10-17.
    "WEEKLY": series(date(2025, 1, 4), date(2026, 10, 17), lambda d: d + timedelta(days=7)),
    # Quarterly, dated the first day of the quarter, through 2026Q3.
    "QUARTERLY": series(date(2020, 1, 1), date(2026, 7, 1), lambda d: month_start(d, 3)),
    # Business-daily, through 2026-10-19.
    "DAILY": [b for b in series(date(2026, 1, 1), date(2026, 10, 19), lambda d: d + timedelta(days=1))
              if b.day.weekday() < 5],
}
mb.fred_series = lambda series_id: SERIES[series_id]


def last_day(symbol: str, as_of: datetime, **kw) -> str:
    rows = [ln for ln in tt.price_history(symbol, "fred", 400, as_of, **kw).splitlines() if ln[:2] == "20"]
    return rows[-1].split(",")[0] if rows else "none"


oct20 = datetime(2026, 10, 20, 15, tzinfo=timezone.utc)
nov02 = datetime(2026, 11, 2, 15, tzinfo=timezone.utc)

# The case of the audit: on October 20 September's monthly value is not out.
text = tt.price_history("MONTHLY", "fred", 60, oct20)
check("monthly on 10-20: no September value", "2026-09-01" in text, False)
check("monthly on 10-20: last is August", last_day("MONTHLY", oct20), "2026-08-01")
check("monthly on 10-31: still August", last_day("MONTHLY", datetime(2026, 10, 31, 23, tzinfo=timezone.utc)),
      "2026-08-01")
check("monthly on 11-02: September out", last_day("MONTHLY", nov02), "2026-09-01")
check("monthly on 10-20: the tool says values are held back", "release" in text.lower(), True)

check("weekly on 10-20: last is 10-03", last_day("WEEKLY", oct20), "2026-10-03")
check("quarterly on 10-20: last is Q2", last_day("QUARTERLY", oct20), "2026-04-01")
check("quarterly on 11-02: Q3 out", last_day("QUARTERLY", nov02), "2026-07-01")
check("daily on 10-20: up to yesterday", last_day("DAILY", oct20), "2026-10-19")

check("guard is on by default (price_history)",
      inspect.signature(tt.price_history).parameters["release_lag"].default, True)
check("guard is on by default (TimeTravelAgent)",
      inspect.signature(tt.TimeTravelAgent.__init__).parameters["release_lag"].default, True)
check("off on request shows September", last_day("MONTHLY", oct20, release_lag=False), "2026-09-01")

print("all passed" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
