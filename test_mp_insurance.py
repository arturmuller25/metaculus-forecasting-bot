"""
Market Pulse insurance against a stale forecast, the baseline-only opening
and the NYSE holidays in the trading-day count (main._due_reason,
main._plan_due, bot._research_and_make_predictions, market_baseline).
On 2026-11-08 the final refresh failed for lack of credit and a forecast a
week old stood at the spot. Everything here runs offline: the models, the
market data and the clock are stubbed.
    python test_mp_insurance.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import date, datetime, timedelta, timezone

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecasting_tools import NumericQuestion  # noqa: E402

import bot as bot_module  # noqa: E402
import main  # noqa: E402
import market_baseline as mb  # noqa: E402

failures = 0


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


NVDA_AAPL = "How much will Nvidia's stock price returns exceed Apple's in these biweekly periods of Q4 2026? (Dec 7 - Dec 18)"
HY = ("What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread for these biweekly"
      " periods of Q4 2026? (Dec 7 - Dec 18 (wider range))")


class Q:
    """The few attributes _due_reason reads from a library question."""

    def __init__(self, text=NVDA_AAPL, close=utc(2026, 12, 7, 4), last=None, spot=None, qid=1):
        self.question_text = text
        self.close_time = close
        self.id_of_question = qid
        self.page_url = f"https://www.metaculus.com/questions/{qid}/"
        self.api_json = {"question": {"spot_scoring_time": spot.isoformat() if spot else None}}
        self._last = last

    @property
    def timestamp_of_my_last_forecast(self):
        return self._last


def reason(q, now, closed=None, spot=True):
    return main._due_reason(q, spot=spot, now=now, latest_close=lambda: closed)


def clear_env() -> None:
    for name in ("MP_BASELINE_INSURANCE", "MP_OPEN_BASELINE_ONLY", "MARKET_BASELINE_WEIGHT", "MARKET_BASELINE_ALONE",
                 "NUMERIC_STEPS"):
        os.environ.pop(name, None)


def test_calendar() -> None:
    print("1. NYSE holidays by rule")
    check("1. 2026", [d.isoformat() for d in mb.nyse_holidays(2026)], [
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
        "2026-09-07", "2026-11-26", "2026-12-25"])
    # 2022: New Year on a Saturday is not moved to Dec 31; Christmas on a
    # Sunday moves to Monday. 2027: Juneteenth and Christmas on Saturdays.
    check("1. 2022 has no Dec 31 2021 and closes Dec 26", (date(2021, 12, 31) in mb.nyse_holidays(2021),
          date(2022, 12, 26) in mb.nyse_holidays(2022), len(mb.nyse_holidays(2022))), (False, True, 9))
    check("1. 2027 Juneteenth and Christmas on the Friday before", (date(2027, 6, 18) in mb.nyse_holidays(2027),
          date(2027, 12, 24) in mb.nyse_holidays(2027)), (True, True))
    check("1. Good Friday 2025 and 2024", (date(2025, 4, 18) in mb.nyse_holidays(2025),
          date(2024, 3, 29) in mb.nyse_holidays(2024)), (True, True))

    print("\n2. window lengths (the analysis of 2026-12-03 counted 10, 10 and 11)")
    window = lambda a, b: mb._trading_days(a - timedelta(days=1), b)  # noqa: E731 - as compute counts it
    check("2. Nov 23 - Dec 4 (Thanksgiving)", window(date(2026, 11, 23), date(2026, 12, 4)), 9)
    check("2. Dec 21 - Jan 1 (Christmas, New Year)", window(date(2026, 12, 21), date(2027, 1, 1)), 8)
    check("2. Dec 18 - Jan 1 (gold)", window(date(2026, 12, 18), date(2027, 1, 1)), 9)
    check("2. Dec 7 - Dec 18 (no holiday)", window(date(2026, 12, 7), date(2026, 12, 18)), 10)
    check("2. empty span", mb._trading_days(date(2026, 12, 4), date(2026, 12, 4)), 0)

    print("\n3. close moment: 17:00 New York in UTC")
    check("3. winter Friday", mb.close_moment(date(2026, 12, 4)).isoformat(), "2026-12-04T22:00:00+00:00")
    check("3. summer Friday", mb.close_moment(date(2026, 7, 10)).isoformat(), "2026-07-10T21:00:00+00:00")
    check("3. DST starts on the second Sunday of March", (mb.close_moment(date(2026, 3, 6)).hour,
          mb.close_moment(date(2026, 3, 9)).hour), (22, 21))
    check("3. DST ends on the first Sunday of November", (mb.close_moment(date(2026, 10, 30)).hour,
          mb.close_moment(date(2026, 11, 2)).hour), (21, 22))


def test_latest_close() -> None:
    print("\n4. latest close of a question's series")
    real = mb.bars_for
    days = {
        "NVDA": [date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3)],
        "AAPL": [date(2026, 12, 1), date(2026, 12, 2)],
        "BAMLH0A0HYM2": [date(2026, 11, 30), date(2026, 12, 1)],
    }
    mb.bars_for = lambda source, symbol: [mb.Bar(d, 1.0, 1.0) for d in days[symbol]]
    try:
        q = Q()
        # Dec 3 is in progress at 15:00 UTC, and Apple has no Dec 3 bar yet.
        check("4. the day both series have closed", mb.latest_close(q, utc(2026, 12, 3, 15)), utc(2026, 12, 2, 22))
        days["AAPL"].append(date(2026, 12, 3))
        check("4. a bar of the session in progress does not count", mb.latest_close(q, utc(2026, 12, 3, 15)),
              utc(2026, 12, 2, 22))
        check("4. after 17:00 New York it does", mb.latest_close(q, utc(2026, 12, 3, 22, 5)), utc(2026, 12, 3, 22))
        check("4. HY from FRED", mb.latest_close(Q(text=HY), utc(2026, 12, 3, 9)), utc(2026, 12, 1, 22))
        check("4. not a market series", mb.latest_close(Q(text="Will it rain in Paris? (Dec 7 - Dec 18)"),
              utc(2026, 12, 3)), None)
    finally:
        mb.bars_for = real


def test_due() -> None:
    clear_env()
    friday_close = utc(2026, 12, 4, 22)
    thursday_close = utc(2026, 12, 3, 22)

    print("\n5. opening")
    check("5. new, covered, far from the spot: baseline alone", reason(Q(), utc(2026, 11, 30, 17, 5)), "open_baseline")
    check("5. new, not a market series: models", reason(Q(text="Will it rain? (Dec 7 - Dec 18)"),
          utc(2026, 11, 30, 17, 5)), "new")
    check("5. new inside the final span: models (it is the scored one)", reason(Q(), utc(2026, 12, 6, 20)), "new")
    os.environ["MP_OPEN_BASELINE_ONLY"] = "0"
    check("5. MP_OPEN_BASELINE_ONLY=0: models", reason(Q(), utc(2026, 11, 30, 17, 5)), "new")
    clear_env()

    print("\n6. insurance")
    opened = utc(2026, 11, 30, 17, 10)
    check("6. a close after our forecast: baseline alone", reason(Q(last=opened), utc(2026, 12, 4, 22, 20),
          friday_close), "insurance")
    check("6. same close, after the insurance went out: nothing (no repeat)",
          reason(Q(last=utc(2026, 12, 4, 22, 20)), utc(2026, 12, 4, 22, 40), friday_close), None)
    check("6. our forecast is newer than the close: nothing", reason(Q(last=utc(2026, 12, 4, 23)),
          utc(2026, 12, 5, 10), friday_close), None)
    check("6. no close read: nothing", reason(Q(last=opened), utc(2026, 12, 4, 22, 20), None), None)
    check("6. not a market series: never", reason(Q(text="Will it rain? (Dec 7 - Dec 18)", last=opened),
          utc(2026, 12, 4, 22, 20), friday_close), None)
    os.environ["MP_BASELINE_INSURANCE"] = "0"
    check("6. MP_BASELINE_INSURANCE=0: nothing", reason(Q(last=opened), utc(2026, 12, 4, 22, 20), friday_close), None)
    clear_env()
    os.environ["MARKET_BASELINE_WEIGHT"] = "0"
    check("6. MARKET_BASELINE_WEIGHT=0 turns both off", (reason(Q(last=opened), utc(2026, 12, 4, 22, 20), friday_close),
          reason(Q(), utc(2026, 11, 30, 17, 5))), (None, "new"))
    clear_env()

    def boom():
        raise AssertionError("the close must not be read when the final is due")

    print("\n7. the final refresh with the models")
    final_at = utc(2026, 12, 6, 16, 7)
    check("7. last forecast before the final span: final, not insurance",
          main._due_reason(Q(last=utc(2026, 12, 4, 22, 20)), spot=True, now=final_at, latest_close=boom), "final")
    # An insurance 13 h before the spot must not hold the final back until
    # the last hour, as the old rule (age over 12 h) would.
    check("7. insurance 13 h before the spot, final span opens: final",
          reason(Q(last=utc(2026, 12, 6, 15)), utc(2026, 12, 6, 16, 1), friday_close), "final")
    check("7. after the final, no new close: nothing",
          reason(Q(last=utc(2026, 12, 6, 16, 10)), utc(2026, 12, 6, 23), friday_close), None)
    check("7. the final failed (nothing published): tried again",
          reason(Q(last=utc(2026, 12, 4, 22, 20)), utc(2026, 12, 6, 16, 27), friday_close), "final")
    check("7. after the spot: nothing at all", (reason(Q(last=opened), utc(2026, 12, 7, 4, 1), friday_close),
          reason(Q(), utc(2026, 12, 7, 4, 1))), (None, None))

    print("\n8. a spot before the close (HY 47055: spot Fri 12-04 13:00 UTC, close Mon 12-07 04:00 UTC)")
    hy = lambda last: Q(text=HY, last=last, spot=utc(2026, 12, 4, 13), qid=47055)  # noqa: E731
    check("8. final span measured from the spot", reason(hy(utc(2026, 11, 30, 16, 5)), utc(2026, 12, 4, 1, 7), None),
          "final")
    check("8. before that span, a newer close: insurance",
          reason(hy(utc(2026, 11, 30, 16, 5)), utc(2026, 12, 3, 12), utc(2026, 12, 1, 22)), "insurance")
    check("8. a close inside the span after the final: insurance",
          reason(hy(utc(2026, 12, 4, 1, 7)), utc(2026, 12, 4, 9), thursday_close + timedelta(hours=4)), "insurance")
    check("8. after the spot, though the question is still open: nothing",
          reason(hy(utc(2026, 11, 30, 16, 5)), utc(2026, 12, 5, 1), thursday_close), None)
    check("8. a close later than the spot never triggers",
          reason(hy(utc(2026, 11, 30, 16, 5)), utc(2026, 12, 3, 12), utc(2026, 12, 4, 22)), None)

    print("\n9. other modes keep their rule")
    q = Q(last=utc(2026, 12, 1), close=utc(2026, 12, 30))
    check("9. animal_futures, a young forecast: nothing", reason(q, utc(2026, 12, 3), friday_close, spot=False), None)
    check("9. animal_futures, older than REFRESH_DAYS: refresh",
          reason(q, utc(2026, 12, 16), friday_close, spot=False), "refresh")
    check("9. animal_futures, new", reason(Q(close=utc(2026, 12, 30)), utc(2026, 12, 3), spot=False), "new")
    check("9. _due as before", main._due(Q(close=utc(2026, 12, 30))), True)


def test_plan() -> None:
    clear_env()
    print("\n10. the plan of a run")
    now = utc(2026, 12, 4, 22, 20)
    real = main._latest_close
    main._latest_close = lambda q, at: utc(2026, 12, 4, 22)
    try:
        qs = [Q(last=utc(2026, 11, 30, 17), qid=i, close=utc(2026, 12, 7, 4)) for i in range(1, 11)]
        qs.append(Q(text="Will it rain? (Dec 7 - Dec 18)", qid=50, close=utc(2026, 12, 21, 4)))
        qs.append(Q(text="Will it rain? (Dec 7 - Dec 18)", qid=51, close=utc(2026, 12, 14, 4)))
        due, alone = main._plan_due(qs, spot=True, cap=1, now=now)
        check("10. models capped, soonest first", [q.id_of_question for q in due][:1], [51])
        check("10. every insurance taken past the cap", sorted(alone), list(range(1, 11)))
        check("10. reasons", set(alone.values()), {"insurance"})
        check("10. total", len(due), 11)
    finally:
        main._latest_close = real

    print("\n10b. a series that cannot be read is skipped for the rest of the run")
    reads = []
    real_bars = mb.bars_for

    def bars(source, symbol):
        reads.append(symbol)
        if symbol == "NVDA":
            raise RuntimeError("Yahoo chart failed for NVDA: HTTP Error 429")
        return [mb.Bar(date(2026, 12, 3), 1.0, 1.0)]

    mb.bars_for = bars
    main._UNREADABLE.clear()
    try:
        last = utc(2026, 11, 30, 17)
        nvda_msft = NVDA_AAPL.replace("Apple's", "Microsoft's")
        gold = ("How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods of"
                " Q4 2026? (Dec 7 - Dec 18)")
        got = [main._due_reason(Q(text=t, last=last, qid=i), spot=True, now=now)
               for i, t in enumerate((NVDA_AAPL, nvda_msft, gold))]
        check("10b. Nvidia questions skipped, gold insured", got, [None, None, "insurance"])
        check("10b. Nvidia read once, Apple and Microsoft not marked", (reads.count("NVDA"),
              sorted(main._UNREADABLE)), (1, [("yahoo", "NVDA")]))
    finally:
        mb.bars_for = real_bars
        main._UNREADABLE.clear()


class FakeBaseline:
    percentiles = {1: -14.0, 5: -9.0, 10: -7.0, 25: -3.5, 50: 0.5, 75: 4.0, 90: 8.0, 95: 10.5, 99: 14.0}

    def render(self) -> str:
        return "Statistical baseline block"


def numeric() -> NumericQuestion:
    return NumericQuestion(
        question_text=NVDA_AAPL, id_of_post=46012, id_of_question=46228,
        page_url="https://www.metaculus.com/questions/46012/",
        upper_bound=15.0, lower_bound=-15.0, open_upper_bound=True, open_lower_bound=True,
        unit_of_measure="percentage points",
    )


def bare_bot(reason_of_question: str | None):
    """The bot's question path with nothing built that would call a model or the network."""
    b = bot_module.ForecasterBot.__new__(bot_module.ForecasterBot)
    b._cdf_method = "pchip"
    b._cdf_widen = 1.0
    b._numeric_pool_passes = 1
    b.predictions_per_research_report = 1
    b.baseline_only = {46228: reason_of_question} if reason_of_question else {}
    b.calls = []

    async def research(question):
        b.calls.append("research")
        return "research"

    async def models(*args, **kwargs):
        b.calls.append("models")
        raise RuntimeError("a model was asked")

    b.run_research = research
    b._ask_models = models
    return b


async def test_bot() -> None:
    clear_env()
    print("\n11. the bot publishes the baseline alone, with no research and no model")
    bot_module.market_baseline_of = lambda q: FakeBaseline()
    for why, first in (("insurance", "Published as the statistical baseline from market data alone, refreshed"),
                       ("open_baseline", "Opening forecast: the statistical baseline")):
        b = bare_bot(why)
        got = await b._research_and_make_predictions(numeric())
        prediction = got.predictions[0]
        check(f"11. {why}: median from the baseline", round(bot_module._quantile(prediction.prediction_value, 0.5), 1), 0.5)
        check(f"11. {why}: nothing else called", b.calls, [])
        check(f"11. {why}: comment", prediction.reasoning.startswith(first) and "Statistical baseline block"
              in prediction.reasoning, True)

    print("\n12. the baseline is not usable")
    bot_module.market_baseline_of = lambda q: None
    b = bare_bot("insurance")
    try:
        await b._research_and_make_predictions(numeric())
        outcome = "published"
    except RuntimeError as exc:
        outcome = str(exc)
    check("12. insurance publishes nothing and asks no model",
          (outcome.startswith("market baseline not usable for the insurance forecast"), b.calls), (True, []))

    parent = bot_module.ForecastBot._research_and_make_predictions

    async def library_path(self, question):
        self.calls.append("library")
        return "library"

    bot_module.ForecastBot._research_and_make_predictions = library_path
    try:
        b = bare_bot("open_baseline")
        check("12. an opening goes to the models", (await b._research_and_make_predictions(numeric()), b.calls),
              ("library", ["library"]))
        bot_module.market_baseline_of = lambda q: FakeBaseline()
        b = bare_bot(None)
        check("12. an unmarked question takes the library's path",
              (await b._research_and_make_predictions(numeric()), b.calls), ("library", ["library"]))
    finally:
        bot_module.ForecastBot._research_and_make_predictions = parent

    print("\n13. MARKET_BASELINE_ALONE=0 turns off only the fallback")
    os.environ["MARKET_BASELINE_ALONE"] = "0"
    b = bare_bot("insurance")
    got = await b._research_and_make_predictions(numeric())
    check("13. insurance still published", len(got.predictions), 1)
    check("13. fallback off", await b._market_baseline_alone(numeric()), None)
    clear_env()


if __name__ == "__main__":
    test_calendar()
    test_latest_close()
    test_due()
    test_plan()
    asyncio.run(test_bot())
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
