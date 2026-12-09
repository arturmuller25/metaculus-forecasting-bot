"""
market_baseline.EARNINGS_WIDTH: a relative-return window that holds a
results release of either stock (known reaction day, MARKET_EARNINGS_DAYS,
or last year's day 52 weeks on) is widened 1.25 times around its median;
other windows keep their width. Offline: synthetic bars, the same ones for a
pair in the table (NVDA, AAPL) and a pair out of it.

    uv run python test_market_earnings_width.py
"""

import os
import sys
from datetime import date, timedelta

import numpy as np

import market_baseline as mb


def bars(seed, n=1500):
    rng = np.random.default_rng(seed)
    level = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    day, out = date(2021, 1, 4), []
    while len(out) < n:
        if day.weekday() < 5:
            v = float(level[len(out)])
            out.append(mb.Bar(day=day, high=v * 1.01, close=v))
        day += timedelta(days=1)
    return out


SYNTH = {0: bars(0), 1: bars(1)}
SEED = {"NVDA": 0, "XA": 0, "AAPL": 1, "XB": 1}
mb.bars_for = lambda source, symbol: SYNTH[SEED[symbol]]
LAST = SYNTH[0][-1].day


def baseline(a, b, start):
    spec = mb.Spec(kind="relative_return", series=[("yahoo", a, "log"), ("yahoo", b, "log")], start=start,
                   end=start + timedelta(days=13), names=[a, b])
    return mb.compute(spec, LAST)


def main():
    failures = 0

    def check(label, ok):
        nonlocal failures
        print(("ok   " if ok else "FAIL ") + label)
        failures += not ok

    start = LAST + timedelta(days=3)
    saved = dict(mb.EARNINGS_DAYS)
    os.environ.pop("MARKET_EARNINGS_DAYS", None)
    mb.EARNINGS_DAYS.clear()
    mb.EARNINGS_DAYS["NVDA"] = (start + timedelta(days=4),)
    try:
        wide, plain = baseline("NVDA", "AAPL", start), baseline("XA", "XB", start)
        check("both computed", wide is not None and plain is not None)
        check("same median", abs(wide.percentiles[50] - plain.percentiles[50]) < 1e-9)
        ratio = (wide.percentiles[90] - wide.percentiles[10]) / (plain.percentiles[90] - plain.percentiles[10])
        check(f"P10 to P90 range 1.25 times ({ratio:.6f})", abs(ratio - 1.25) < 1e-9)
        check("the note names the release", "results release inside the window (NVDA on" in wide.vol_note)
        check("no note without a release", "results release" not in plain.vol_note)

        # A known day of this quarter outside the window: no widening, and no estimate.
        mb.EARNINGS_DAYS["NVDA"] = (start + timedelta(days=30), start + timedelta(days=4) - timedelta(weeks=52))
        check("known day outside the window wins over the estimate",
              mb.earnings_in_window("NVDA", start, start + timedelta(days=13)) is None)
        # No day known for this quarter: last year's day 52 weeks on.
        mb.EARNINGS_DAYS["NVDA"] = (start + timedelta(days=4) - timedelta(weeks=52),)
        check("estimate from last year's day",
              mb.earnings_in_window("NVDA", start, start + timedelta(days=13)) == start + timedelta(days=4))
        # A day given through the environment.
        mb.EARNINGS_DAYS.clear()
        check("nothing known, nothing widened", baseline("NVDA", "AAPL", start).vol_note == plain.vol_note)
        os.environ["MARKET_EARNINGS_DAYS"] = f"AAPL:{(start + timedelta(days=6)).isoformat()}, junk, MSFT:not-a-date"
        check("day from MARKET_EARNINGS_DAYS widens", "AAPL on" in baseline("NVDA", "AAPL", start).vol_note)
    finally:
        os.environ.pop("MARKET_EARNINGS_DAYS", None)
        mb.EARNINGS_DAYS.clear()
        mb.EARNINGS_DAYS.update(saved)
    check("the table holds the three stocks", set(mb.EARNINGS_DAYS) == {"NVDA", "AAPL", "MSFT"})
    print(f"\n{'All checks passed' if not failures else f'{failures} checks FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
