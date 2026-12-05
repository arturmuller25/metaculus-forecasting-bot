"""
Regression test for the market baseline blend (bot._blend_market_baseline).

On 2026-11-30 the Yahoo series for NVDA carried a -14% and a +31% day in a
row (2026-11-20 and 2026-11-23). The EWMA volatility of the daily return gap
jumped, the baseline of the two Market Pulse questions "How much will
Nvidia's stock price returns exceed Apple's / Microsoft's" put its P99 at 90
and 81 percentage points on a question bounded at -15 and 15, and the
library refused that distribution. The refusal was raised outside the
baseline's try, so both questions failed on every run instead of publishing
the members' forecast.

No network: the baseline is a stand-in.

    .venv\\Scripts\\python.exe test_market_blend.py
"""

import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from forecasting_tools import NumericQuestion, Percentile  # noqa: E402

import bot as bot_module  # noqa: E402
from numeric_cdf import SmoothDistribution  # noqa: E402

LEVELS = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)


def question() -> NumericQuestion:
    now = datetime.now(timezone.utc)
    return NumericQuestion(
        question_text="How much will Nvidia's stock price returns exceed Apple's in these biweekly periods "
                      "of Q4 2026? (Nov 30 - Dec 11)",
        page_url="https://www.metaculus.com/questions/46012/",
        id_of_post=46012,
        id_of_question=46012,
        upper_bound=15.0,
        lower_bound=-15.0,
        open_upper_bound=True,
        open_lower_bound=True,
        close_time=now + timedelta(days=1),
    )


def members_forecast(q):
    values = (-9, -6, -4.5, -3, -2, -1, 0, 1, 2, 3, 4.5, 6, 9)
    return SmoothDistribution.build(
        [Percentile(percentile=p / 100, value=float(v)) for p, v in zip(LEVELS, values)], q, method="pchip",
        widen=1.0)


def baseline(values):
    return SimpleNamespace(percentiles=dict(zip(LEVELS, values)))


async def blend(q, forecast, base):
    bot_module.market_baseline_of = lambda _question: base
    me = SimpleNamespace(_cdf_method="pchip")
    return await bot_module.ForecasterBot._blend_market_baseline(me, q, forecast)


async def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    os.environ.pop("MARKET_BASELINE_WEIGHT", None)
    q = question()
    forecast = members_forecast(q)

    # 1. The case of 2026-11-30: a baseline whose tails reach far past the
    # bounds. Until 2026-12-05 the library refused it and the members' forecast
    # stood; numeric_cdf.within_library_reach now pulls the far tails in, so it
    # blends (issue #5).
    wide = baseline((-51.74, -34.47, -25.7, -16.51, -9.17, -3.83, 1.67, 7.45, 13.82, 20.51, 32.38, 46.59, 90.79))
    got, note = await blend(q, forecast, wide)
    assert got is not forecast and note.startswith("Published as a mixture"), "a wide baseline must blend"
    print("ok baseline with tails far past the bounds: blended")

    # 1b. A baseline the library still refuses (no percentile within the bounds
    # plus 25%): the members' forecast is published unchanged, with no note,
    # and nothing is raised.
    off = baseline((30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 200))
    got, note = await blend(q, forecast, off)
    assert got is forecast, "a baseline the library refuses must leave the members' forecast in place"
    assert note == "", f"no blend note without a blend: {note!r}"
    print("ok baseline the library refuses: the members' forecast stands")

    # 2. A sane baseline still blends, as before.
    sane = baseline((-8, -5.5, -4, -2.5, -1.5, -0.7, 0, 0.7, 1.5, 2.5, 4, 5.5, 8))
    got, note = await blend(q, forecast, sane)
    assert got is not forecast and note.startswith("Published as a mixture"), "a sane baseline must still blend"
    print("ok sane baseline: blended as before")

    # 3. No baseline: unchanged, as before.
    got, note = await blend(q, forecast, None)
    assert got is forecast and note == ""
    print("ok no baseline: unchanged")
    print("all passed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(main())
