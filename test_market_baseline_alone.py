"""
The market baseline alone when every model fails (bot._market_baseline_alone).

On 2026-11-08 the Anthropic credit was gone and the last refresh before
Market Pulse's Nov 9 - Nov 20 window failed on every question, so forecasts
made a week earlier stood at the spot time. These checks run offline: the
models and the market data are stubbed.

    python test_market_baseline_alone.py
"""
from __future__ import annotations

import asyncio
import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecasting_tools import NumericQuestion  # noqa: E402

import bot as bot_module  # noqa: E402

failures = 0


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


class FakeBaseline:
    percentiles = {1: -14.0, 5: -9.0, 10: -7.0, 25: -3.5, 50: 0.5, 75: 4.0, 90: 8.0, 95: 10.5, 99: 14.0}

    def render(self) -> str:
        return "Statistical baseline block"


def question() -> NumericQuestion:
    return NumericQuestion(
        question_text="How much will Nvidia's return exceed Apple's in these biweekly periods of Q4 2026? (Dec 7 - Dec 18)",
        id_of_post=46012, id_of_question=99901, page_url="https://www.metaculus.com/questions/46012/",
        upper_bound=15.0, lower_bound=-15.0, open_upper_bound=True, open_lower_bound=True,
        unit_of_measure="percentage points",
    )


def bare_bot():
    """The bot's numeric path with nothing built that would call a model or the network."""
    b = bot_module.ForecasterBot.__new__(bot_module.ForecasterBot)
    b._cdf_method = "pchip"
    b._cdf_widen = 1.0
    b._numeric_pool_passes = 1

    async def no_model(*args, **kwargs):
        raise RuntimeError(bot_module.ALL_MODELS_FAILED)

    b._ask_models = no_model
    return b


async def main() -> None:
    for name in ("MARKET_BASELINE_ALONE", "MARKET_BASELINE_WEIGHT", "NUMERIC_STEPS"):
        os.environ.pop(name, None)

    print("1. every model failed on a market-series question: the baseline alone is published")
    bot_module.market_baseline_of = lambda q: FakeBaseline()
    got = await bare_bot()._run_forecast_on_numeric(question(), "research")
    median = bot_module._quantile(got.prediction_value, 0.5)
    check("1. median from the baseline", round(median, 1), 0.5)
    check("1. comment says so and carries the baseline", got.reasoning.startswith("Published as the statistical baseline")
          and "Statistical baseline block" in got.reasoning, True)

    print("\n2. no baseline for the question: the failure stands")
    bot_module.market_baseline_of = lambda q: None
    try:
        await bare_bot()._run_forecast_on_numeric(question(), "research")
        outcome = "published"
    except RuntimeError as exc:
        outcome = str(exc)
    check("2. raised as before", outcome, "every forecasting model failed on this question")

    print("\n3. the baseline itself fails: the failure stands")

    def broken(q):
        raise ValueError("volatility blew up")

    bot_module.market_baseline_of = broken
    try:
        await bare_bot()._run_forecast_on_numeric(question(), "research")
        outcome = "published"
    except RuntimeError as exc:
        outcome = str(exc)
    check("3. raised as before", outcome, bot_module.ALL_MODELS_FAILED)

    print("\n3b. another error from the models is not caught")

    async def other(*args, **kwargs):
        raise RuntimeError("overloaded_error")

    bot_module.market_baseline_of = lambda q: FakeBaseline()
    b = bare_bot()
    b._ask_models = other
    try:
        await b._run_forecast_on_numeric(question(), "research")
        outcome = "published"
    except RuntimeError as exc:
        outcome = str(exc)
    check("3b. raised as it came", outcome, "overloaded_error")

    print("\n4. MARKET_BASELINE_ALONE=0 and MARKET_BASELINE_WEIGHT=0 turn it off")
    bot_module.market_baseline_of = lambda q: FakeBaseline()
    for env in ({"MARKET_BASELINE_ALONE": "0"}, {"MARKET_BASELINE_WEIGHT": "0"}):
        os.environ.update(env)
        try:
            await bare_bot()._run_forecast_on_numeric(question(), "research")
            outcome = "published"
        except RuntimeError as exc:
            outcome = str(exc)
        check(f"4. {env}", outcome, bot_module.ALL_MODELS_FAILED)
        for name in env:
            os.environ.pop(name)

    print("\n5. a baseline far wider than the bounds (Nvidia after the 11-20/11-23 swing) is still published")
    # The library refuses any declared percentile more than twice the bound
    # range past a bound (forecasting-tools 0.3.1, _check_too_far_from_bounds):
    # here 15 + 2 x 30 = 75, and the baseline's P99 was +85 on 2026-12-05.
    bot_module.market_baseline_of = lambda q: WideBaseline()
    try:
        got = await bare_bot()._run_forecast_on_numeric(question(), "research")
        outcome = "published"
    except RuntimeError as exc:
        got, outcome = None, str(exc)
    check("5. published", outcome, "published")
    if got is not None:
        cdf = got.prediction_value.get_cdf()
        check("5. median kept", round(bot_module._quantile(got.prediction_value, 0.5), 1), 0.5)
        above = 1 - cdf[-1].percentile
        below = cdf[0].percentile
        # P90 is +25 and P10 is -22, both past the bounds: more than 10% out on each side.
        check("5. mass above the upper bound kept", 0.10 < above < 0.20, True)
        check("5. mass below the lower bound kept", 0.10 < below < 0.20, True)

    print("\n6. the same wide baseline in the mixture with the models")
    member = bot_module.SmoothDistribution.build(
        [bot_module.Percentile(percentile=p / 100, value=v) for p, v in FakeBaseline.percentiles.items()],
        question(), method="pchip", widen=1.0,
    )
    _, note = await bare_bot()._blend_market_baseline(question(), member)
    check("6. mixed", note.startswith("Published as a mixture"), True)

    print("\n7. a model's answer with its body past the bounds is still refused (unit slips)")
    # Post 45517: bounds 0.095 to 0.805, an answer whose upper percentiles, from
    # the 60th on, came in percent (2.5 to 14). Pulling them in would publish it.

    def built(answer, **changes):
        q = question()
        for name, value in changes.items():
            setattr(q, name, value)
        try:
            return bot_module.SmoothDistribution.build(
                [bot_module.Percentile(percentile=p / 100, value=v) for p, v in answer.items()], q, method="pchip", widen=1.0)
        except Exception as exc:  # noqa: BLE001
            return type(exc).__name__

    slip = {1: -10.0, 10: -6.0, 40: -1.0, 50: 0.5, 60: 80.0, 90: 95.0, 99: 120.0}
    check("7. the 60th percentile out of reach: refused", built(slip), "ValidationError")
    check("7. everything in other units: refused", built({p: v + 200 for p, v in slip.items()}), "ValidationError")

    print("\n8. a wide answer with only its outer tail far out is kept, mass and body unchanged")
    # Post 47325: medians near 8 on bounds 0.95 to 10.05, P90 to P99 of 30 to 130.
    wide = {1: -10.0, 10: -6.0, 20: -4.0, 50: 0.5, 80: 14.0, 90: 80.0, 99: 200.0}
    got = built(wide)
    check("8. built", isinstance(got, bot_module.SmoothDistribution), True)
    if isinstance(got, bot_module.SmoothDistribution):
        check("8. median kept", round(bot_module._quantile(got, 0.5), 1), 0.5)
        check("8. mass past the upper bound kept", 0.15 < 1 - got.get_cdf()[-1].percentile < 0.20, True)
    check("8. the same past a closed bound: refused", built(wide, open_upper_bound=False), "ValidationError")


class WideBaseline(FakeBaseline):
    percentiles = {1: -48.0, 5: -31.0, 10: -22.0, 25: -9.5, 50: 0.5, 75: 11.0, 90: 25.0, 95: 37.0, 99: 85.0}


if __name__ == "__main__":
    asyncio.run(main())
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
