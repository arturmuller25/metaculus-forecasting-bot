"""
market_baseline.LEVEL_WIDTH: no series is stretched now (the 10-year yield's
0.9 left on 2026-12-30), and a factor set there still stretches the
level-at-end baseline of that symbol alone, around its median. Offline: the
same synthetic bars stand in for ^TNX and for the HY spread.

    uv run python test_market_level_width.py
"""

import sys
from datetime import date, timedelta

import numpy as np

import market_baseline as mb


def bars(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    level = 4.0 + np.cumsum(rng.normal(0, 0.05, n))
    day, out = date(2020, 1, 2), []
    while len(out) < n:
        if day.weekday() < 5:
            v = float(level[len(out)])
            out.append(mb.Bar(day=day, high=v + 0.02, close=v))
        day += timedelta(days=1)
    return out


SYNTH = bars()
mb.bars_for = lambda source, symbol: SYNTH


def baseline(symbol, source):
    last = SYNTH[-1].day
    start = last + timedelta(days=3)
    spec = mb.Spec(kind="level_end", series=[(source, symbol, "diff")], start=start, end=start + timedelta(days=11),
                   names=["series"])
    return mb.compute(spec, last)


def main():
    failures = 0

    def check(label, ok):
        nonlocal failures
        print(("ok   " if ok else "FAIL ") + label)
        failures += not ok

    check("no series is stretched", mb.LEVEL_WIDTH == {})
    tnx, hy = baseline("^TNX", "yahoo"), baseline("BAMLH0A0HYM2", "fred")
    check("both computed", tnx is not None and hy is not None)
    check("the 10-year yield keeps its own width", tnx.percentiles == hy.percentiles)

    mb.LEVEL_WIDTH["^TNX"] = 0.9
    try:
        tnx, hy = baseline("^TNX", "yahoo"), baseline("BAMLH0A0HYM2", "fred")
    finally:
        del mb.LEVEL_WIDTH["^TNX"]
    check("a factor keeps the median", abs(tnx.percentiles[50] - hy.percentiles[50]) < 1e-9)
    for lo, hi in ((10, 90), (1, 99), (25, 75) if 25 in tnx.percentiles else (20, 80)):
        ratio = (tnx.percentiles[hi] - tnx.percentiles[lo]) / (hy.percentiles[hi] - hy.percentiles[lo])
        check(f"a factor of 0.9 makes the P{lo} to P{hi} range 0.9 times the other's ({ratio:.6f})", abs(ratio - 0.9) < 1e-9)
    print(f"\n{'All checks passed' if not failures else f'{failures} checks FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
