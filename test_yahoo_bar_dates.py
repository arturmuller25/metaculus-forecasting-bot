"""
Dates of Yahoo daily bars (market_baseline.yahoo_bars).

Yahoo stamps a futures or currency daily bar at midnight of the exchange's
zone (CL=F and GC=F at 00:00 New York, BRL=X at 00:00 London), and the chart's
meta gives only the zone's offset at download time (gmtoffset). Shifting every
bar by that one offset put the summer bars of a series downloaded in winter
at 23:00 of the day before, so they were dated one trading day early and a
backtest at day D saw day D's close (audit of 2026-12-03, DESCARTES.md par. 5,
DEIXAMOS_PASSAR.md C7). Stocks and indices are stamped at the session open
(09:30 New York, 10:00 Sao Paulo), where an hour of DST does not change the
date, so their dates must stay as they were.

Offline: the chart JSON is built here in Yahoo's format, no network.

    python test_yahoo_bar_dates.py
"""
from __future__ import annotations

import os
import sys
from datetime import date, datetime, timezone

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


def ts(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


# Per symbol: the zone Yahoo names, its offset on the download day, and the
# bar stamps (UTC) with the trading day each one belongs to. The stamps follow
# the cached charts of 2026-12-01 (BZ=F at 04:00/05:00 UTC, KRW=X at
# 23:00/00:00 UTC, DAL at 13:30/14:30 UTC).
CASES = {
    # Downloaded in winter (EST, -5 h); summer bars stamped 00:00 EDT = 04:00 UTC.
    "CL=F": ("America/New_York", -18000, [
        ("2026-10-15T04:00", date(2026, 10, 15)),
        ("2026-10-16T04:00", date(2026, 10, 16)),
        ("2026-12-01T05:00", date(2026, 12, 1)),
    ]),
    "GC=F": ("America/New_York", -18000, [
        ("2026-07-01T04:00", date(2026, 7, 1)),
        ("2026-11-30T05:00", date(2026, 11, 30)),
    ]),
    # Downloaded in winter (GMT, offset 0); summer bars stamped 00:00 BST = 23:00 UTC the day before.
    "BRL=X": ("Europe/London", 0, [
        ("2026-10-14T23:00", date(2026, 10, 15)),
        ("2026-10-15T23:00", date(2026, 10, 16)),
        ("2026-12-01T00:00", date(2026, 12, 1)),
    ]),
    # Downloaded in summer (BST, +1 h); a winter bar at 00:00 GMT must stay on its day.
    "EURUSD=X": ("Europe/London", 3600, [
        ("2026-02-02T00:00", date(2026, 2, 2)),
        ("2026-07-01T23:00", date(2026, 7, 2)),
    ]),
    # Stocks and indices: stamped at the open, dates must not move.
    "^GSPC": ("America/New_York", -18000, [
        ("2026-10-15T13:30", date(2026, 10, 15)),
        ("2026-12-01T14:30", date(2026, 12, 1)),
    ]),
    "PETR4.SA": ("America/Sao_Paulo", -10800, [
        ("2026-10-15T13:00", date(2026, 10, 15)),
        ("2026-12-01T13:00", date(2026, 12, 1)),
    ]),
    # Crypto trades around the clock in UTC.
    "BTC-USD": ("UTC", 0, [
        ("2026-10-15T00:00", date(2026, 10, 15)),
    ]),
}


def chart(zone: str | None, offset: int, stamps: list[str]) -> dict:
    meta = {"gmtoffset": offset, "dataGranularity": "1d"}
    if zone:
        meta["exchangeTimezoneName"] = zone
    n = len(stamps)
    return {"chart": {"result": [{
        "meta": meta,
        "timestamp": [ts(s) for s in stamps],
        "indicators": {"quote": [{"high": [100.0 + i for i in range(n)], "close": [99.0 + i for i in range(n)]}]},
    }]}}


CHARTS: dict[str, dict] = {}


def fake_chart(symbol: str, years: int) -> dict:
    return CHARTS[symbol]


mb._yahoo_chart = fake_chart

for symbol, (zone, offset, rows) in CASES.items():
    CHARTS[symbol] = chart(zone, offset, [s for s, _ in rows])
    mb._CACHE.clear()
    got = [b.day for b in mb.yahoo_bars(symbol)]
    check(f"{symbol} bar dates", got, [d for _, d in rows])

# A chart without the zone's name (older cache files): the offset alone must
# still give the trading day.
CHARTS["CL=F nozone"] = chart(None, -18000, [s for s, _ in CASES["CL=F"][2]])
mb._CACHE.clear()
check("CL=F without zone name", [b.day for b in mb.yahoo_bars("CL=F nozone")], [d for _, d in CASES["CL=F"][2]])
CHARTS["BRL=X nozone"] = chart(None, 0, [s for s, _ in CASES["BRL=X"][2]])
mb._CACHE.clear()
check("BRL=X without zone name", [b.day for b in mb.yahoo_bars("BRL=X nozone")], [d for _, d in CASES["BRL=X"][2]])

# Callers read the same bars: bars_for (Market Pulse baseline, market_query)
# and the replay's price_history, which must not show the as-of day's close.
mb._CACHE.clear()
check("bars_for CL=F", [b.day for b in mb.bars_for("yahoo", "CL=F")], [d for _, d in CASES["CL=F"][2]])
check("_upto CL=F at 10-15", [b.day for b in mb._upto(mb.yahoo_bars("CL=F"), date(2026, 10, 15))],
      [date(2026, 10, 15)])
text = tt.price_history("CL=F", "yahoo", 60, datetime(2026, 10, 16, 12, tzinfo=timezone.utc))
# With the bug the last line was the 10-16 close (99+1) labelled 10-15.
check("price_history CL=F on 10-16, last line", text.splitlines()[-1], "2026-10-15,99,100")

print("all passed" if not failures else f"{failures} FAILED")
sys.exit(1 if failures else 0)
