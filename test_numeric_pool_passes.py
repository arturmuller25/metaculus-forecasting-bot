"""
Tests NUMERIC_POOL_PASSES (bot.py, numeric_cdf.PooledDistribution) without
network or model calls. The cases are the members' recorded percentiles on
the 78 numeric and discrete questions of the 2026-11-24 review of the pool
(test_numeric_pool_passes.json): 35 live questions of rounds 3 and 4 and of
the Fall tournament, with the members of the run that published and the CDF
Metaculus holds, and 43 replayed questions of MiniBench rounds 1 and 2. Each
case also holds the review's pools of Sonnet 5.5 and the agent and the
scores the review recorded for them.

    uv run python test_numeric_pool_passes.py

The bot's own path is run: _run_forecast_on_numeric with the models'
answers stubbed (the parse step and the CDF construction are the bot's),
then ForecastBot's aggregation of the samples and the library's
publish_report_to_metaculus with a client that keeps the CDF instead of
sending it.

(a) Default (unset, empty or "2"): the CDF sent equals, float for float, the
    one published on the 35 live questions and, on every pool, the library's
    two passes after the members' mean (what forecast_replay.published_cdf
    rebuilds); the scores equal the ones the review recorded for two passes.
(b) NUMERIC_POOL_PASSES=1: the CDF sent equals, float for float, the review's
    one-pass construction (revisao_b2_recalc.py, pool_cdf with
    passes_after_mean=1), and its scores equal the review's p11_1pass.
(c) Every CDF sent, in both modes and on extra synthetic questions (a
    discrete question with 251 outcomes, open bounds on a log axis, three
    members, the market-baseline blend), passes the library's validation:
    the question's size, rising by at least 5e-05 at every step, 0 and 1 at
    closed bounds, at least 0.001 outside an open bound, no bucket above the
    cap. A single answer gives the same CDF in both modes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
import types

import dotenv

dotenv.load_dotenv = lambda *a, **k: False  # nothing from a .env file enters this process

# The production defaults of every setting the numeric path reads.
for name in ("NUMERIC_POOL_PASSES", "NUMERIC_CDF", "NUMERIC_WIDEN", "NUMERIC_STEPS", "MARKET_BASELINE_WEIGHT"):
    os.environ.pop(name, None)
# today's path (forecast_replay.published_cdf) builds at the width of before
# 2026-12-09; production's 1.05 since then is read through the shadow
# board's titular chain (widen_1.05), so the passes are checked at 1.15.
os.environ["NUMERIC_WIDEN"] = "1.15"

import numpy as np  # noqa: E402
from forecasting_tools import (  # noqa: E402
    DataOrganizer,
    DiscreteQuestion,
    NumericDistribution,
    NumericQuestion,
    NumericReport,
    Percentile,
)
from forecasting_tools.data_models.numeric_report import NumericDefaults  # noqa: E402

import bot as bot_module  # noqa: E402
from numeric_cdf import PooledDistribution, SmoothDistribution, is_count_question  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# The recorded cases (question texts, member percentiles and outcomes) are
# tournament data and stay out of this public repository: the test reads them
# from V2_FIXTURE, or from a file of that name next to it, and runs only the
# synthetic checks when neither exists.
FIXTURE = os.getenv("V2_FIXTURE") or os.path.join(HERE, "test_numeric_pool_passes.json")


# ---------------------------------------------------------------------------
# The bot's path, with the models and Metaculus stubbed
# ---------------------------------------------------------------------------


class KeepingClient:
    """Stands in for MetaculusClient: keeps what would be posted."""

    def __init__(self) -> None:
        self.cdfs: list[list[float]] = []

    def post_numeric_question_prediction(self, question_id, cdf) -> None:
        self.cdfs.append(list(cdf))

    def post_question_comment(self, post_id, text) -> None:
        pass


def make_bot(passes: str | None) -> bot_module.ForecasterBot:
    if passes is None:
        os.environ.pop("NUMERIC_POOL_PASSES", None)
    else:
        os.environ["NUMERIC_POOL_PASSES"] = passes
    try:
        return bot_module.ForecasterBot(metaculus_client=KeepingClient())
    finally:
        os.environ.pop("NUMERIC_POOL_PASSES", None)


def _no_market_baseline(question):
    # None of the 78 is a market-series question (review, point 3), so
    # production's detector returns None on them too; stubbed so no market
    # data is ever downloaded here.
    return None


bot_module.market_baseline_of = _no_market_baseline


async def bot_sends(bot: bot_module.ForecasterBot, question, members: list) -> list[float]:
    """The CDF the bot would send on `question` when the members answer `members`."""
    answers = {f"member {k}": [Percentile(percentile=float(p), value=float(v)) for p, v in m]
               for k, m in enumerate(members)}

    async def structure_output(text, output_type, **kwargs):
        # The parse step reads "Percentile N:" lines with code first; these
        # texts have none, so it asks the parser model, which is this stub.
        return answers[text]

    async def ask_models(question, prompt, parse, research):
        return [(token, await parse(token), token) for token in answers]

    bot_module.structure_output = structure_output
    bot._ask_models = ask_models
    bot.get_llm = lambda *args, **kwargs: None
    reasoned = await bot._run_forecast_on_numeric(question, "")
    # What ForecastBot._run_individual_question does next with one sample.
    aggregated = await bot._aggregate_predictions([reasoned.prediction_value], question)
    report_type = DataOrganizer.get_report_type_for_question_type(type(question))
    report = report_type(question=question, prediction=aggregated, explanation="# Test", price_estimate=0.0,
                         minutes_taken=0.0, errors=[])
    client = KeepingClient()
    await report.publish_report_to_metaculus(metaculus_client=client)
    assert len(client.cdfs) == 1
    return client.cdfs[0]


# ---------------------------------------------------------------------------
# References written apart from the bot
# ---------------------------------------------------------------------------


def build_member(pts, q, integer: bool) -> SmoothDistribution:
    return SmoothDistribution.build([Percentile(percentile=float(p), value=float(v)) for p, v in pts], q,
                                    method="pchip", widen=1.15, integer=integer)


async def today_cdf(members: list, q, integer: bool) -> list[float]:
    """The library's path of today's code, as forecast_replay.published_cdf rebuilds it."""
    dists = [build_member(m, q, integer) for m in members]
    combined = await NumericReport.aggregate_predictions(dists, q) if len(dists) > 1 else dists[0]
    top = await NumericReport.aggregate_predictions([combined], q)
    return [p.percentile for p in top.get_cdf()]


# From revisao_b2_recalc.py (the 2026-11-24 review), as written there.


def review_member_heights(pts, q, integer: bool):
    d = SmoothDistribution.build([Percentile(percentile=float(p), value=float(v)) for p, v in pts], q,
                                 method="pchip", widen=1.15, integer=integer)
    return np.array([p.percentile for p in d.get_cdf()]), [p.value for p in d.get_cdf()]


def review_lib_pass(heights: np.ndarray, xs: list, q) -> np.ndarray:
    nd = NumericDistribution.from_question([Percentile(value=x, percentile=float(h)) for x, h in zip(xs, heights)], q)
    return np.array([p.percentile for p in nd.get_cdf()])


def review_pool_cdf(members: list, q, integer: bool, passes_after_mean: int) -> np.ndarray:
    hs, xs = zip(*[review_member_heights(m, q, integer) for m in members])
    for x in xs[1:]:
        assert list(x) == list(xs[0])
    w = np.ones(len(hs))
    h = (w[:, None] * np.array(hs)).sum(axis=0) / w.sum()
    for _ in range(passes_after_mean):
        h = review_lib_pass(h, list(xs[0]), q)
    return h


def review_location(q, v: float) -> float:
    lo, hi, zp = q.lower_bound, q.upper_bound, q.zero_point
    if zp is None:
        return (v - lo) / (hi - lo)
    r = (hi - zp) / (lo - zp)
    return math.log((v - lo) * (r - 1) / (hi - lo) + 1) / math.log(r)


def review_bucket(q, outcome, size: int) -> int:
    n = size - 1
    if outcome == "below_lower_bound":
        return 0
    if outcome == "above_upper_bound":
        return n + 1
    loc = review_location(q, float(outcome))
    if loc <= 0:
        return 0 if loc < 0 else 1
    if loc > 1:
        return n + 1
    return int(math.ceil(loc * n - 1e-9))


def review_score(cdf, q, outcome) -> float:
    cdf = np.asarray(cdf, float)
    pmf = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
    return 50 * math.log(pmf[review_bucket(q, outcome, len(cdf))])


# ---------------------------------------------------------------------------
# Validity of a CDF sent to Metaculus
# ---------------------------------------------------------------------------


def check_valid(cdf: list[float], q, label: str) -> None:
    c = np.asarray(cdf, float)
    assert len(c) == q.cdf_size, f"{label}: {len(c)} points for a question of {q.cdf_size}"
    assert np.all(np.isfinite(c)) and c.min() >= 0 and c.max() <= 1, f"{label}: values outside 0 to 1"
    steps = np.diff(c)
    # The floor of the library's _check_percentile_spacing.
    assert steps.min() >= 5e-05, f"{label}: a step of {steps.min():.3g}, below 5e-05"
    cap = NumericDefaults.get_max_pmf_value(len(c), include_wiggle_room=False)
    assert steps.max() <= cap, f"{label}: a bucket of {steps.max():.4f}, above the cap {cap:.4f}"
    if q.open_lower_bound:
        assert c[0] >= 0.001 - 1e-9, f"{label}: {c[0]} below an open lower bound"
    else:
        assert c[0] == 0.0, f"{label}: {c[0]} below a closed lower bound"
    if q.open_upper_bound:
        assert c[-1] <= 0.999 + 1e-9, f"{label}: {1 - c[-1]} above an open upper bound"
    else:
        assert c[-1] == 1.0, f"{label}: {1 - c[-1]} above a closed upper bound"
    # The library's own validation of a full CDF on the question's grid
    # (spacing, distance from the bounds, bucket cap).
    xs = grid_values(q)
    NumericDistribution.from_question([Percentile(value=x, percentile=float(h)) for x, h in zip(xs, c)], q)


def grid_values(q) -> list[float]:
    """The values at the points of the question's CDF grid, by the library's own mapping."""
    lo, hi = q.lower_bound, q.upper_bound
    probe = NumericDistribution.from_question(
        [Percentile(value=lo + 0.4 * (hi - lo), percentile=0.4), Percentile(value=lo + 0.6 * (hi - lo), percentile=0.6)],
        q,
    )
    size = q.cdf_size
    return [probe._cdf_location_to_nominal_location(i / (size - 1)) for i in range(size)]


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def question_of(case: dict):
    cls = DiscreteQuestion if case["type"] == "discrete" else NumericQuestion
    return cls(**case["question"])


def max_gap(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


async def test_env_reading() -> None:
    for raw, want in ((None, 2), ("", 2), (" ", 2), ("2", 2), ("1", 1), (" 1 ", 1), ("3", 2), ("one", 2)):
        got = make_bot(raw)._numeric_pool_passes
        assert got == want, f"NUMERIC_POOL_PASSES={raw!r}: {got} passes, expected {want}"
    print("env: unset, empty and 2 give 2 passes; 1 gives 1; anything else gives 2 with a warning")


async def test_recorded(cases: list) -> None:
    bot2, bot2_empty, bot1 = make_bot(None), make_bot(""), make_bot("1")
    n_pub = n_pools = 0
    gaps_1v2 = []
    worst_review_score = 0.0
    for case in cases:
        q = question_of(case)
        label = f"{case['set']} {case['round']} {case['post_id']}"
        integer = case["type"] == "numeric" and is_count_question(q)
        assert integer == case["integer"], f"{label}: count question {integer}, the review had {case['integer']}"

        # (a) the published CDF, from the members of the run that published it
        if "published" in case:
            members = case["published"]["members"]
            sent = await bot_sends(bot2, q, members)
            assert sent == case["published"]["cdf"], (
                f"{label}: default differs from the published CDF by {max_gap(sent, case['published']['cdf']):.3g}"
            )
            assert sent == await bot_sends(bot2_empty, q, members), f"{label}: an empty variable changed the CDF"
            assert sent == await today_cdf(members, q, integer), f"{label}: default differs from today's path"
            check_valid(sent, q, f"{label} published, default")
            sent1 = await bot_sends(bot1, q, members)
            check_valid(sent1, q, f"{label} published, 1 pass")
            n_pub += 1

        # (a) and (b) on the review's pools of Sonnet 5.5 and the agent
        scores2, scores1 = [], []
        for pair in case["pairs"]:
            sent2 = await bot_sends(bot2, q, pair)
            sent1 = await bot_sends(bot1, q, pair)
            ref2 = review_pool_cdf(pair, q, integer, passes_after_mean=2).tolist()
            ref1 = review_pool_cdf(pair, q, integer, passes_after_mean=1).tolist()
            assert sent2 == await today_cdf(pair, q, integer), f"{label}: default differs from today's path"
            assert sent2 == ref2, f"{label}: default differs from the review's 2 passes by {max_gap(sent2, ref2):.3g}"
            assert sent1 == ref1, f"{label}: 1 pass differs from the review's 1 pass by {max_gap(sent1, ref1):.3g}"
            check_valid(sent2, q, f"{label} pool, default")
            check_valid(sent1, q, f"{label} pool, 1 pass")
            gaps_1v2.append(max_gap(sent1, sent2))
            scores2.append(review_score(sent2, q, case["outcome"]))
            scores1.append(review_score(sent1, q, case["outcome"]))
            n_pools += 1
        review = case["review"]
        for got, want in zip(scores2, review["p11_runs"]):
            worst_review_score = max(worst_review_score, abs(got - want))
        worst_review_score = max(worst_review_score, abs(float(np.mean(scores2)) - review["p11"]))
        worst_review_score = max(worst_review_score, abs(float(np.mean(scores1)) - review["p11_1pass"]))
        case["_d"] = float(np.mean(scores1)) - float(np.mean(scores2))
    assert worst_review_score <= 1e-9, f"scores differ from the review's by {worst_review_score:.3g}"
    d = np.array([c["_d"] for c in cases])
    print(f"(a) default equals the published CDF on {n_pub} of {n_pub} live questions, float for float,")
    print(f"    and today's path on all {n_pools} pools; empty variable same as unset")
    print(f"(b) 1 pass equals the review's one-pass construction on all {n_pools} pools of the {len(cases)} questions,")
    print(f"    float for float; scores equal the review's p11 and p11_1pass (largest gap {worst_review_score:.1g})")
    print(f"    1 pass minus 2 passes: {d.mean():+.2f} per question, {int((d > 0).sum())} better, {int((d < 0).sum())} worse;"
          f" largest CDF gap between the two {max(gaps_1v2):.4f}")
    print(f"(c) all {2 * n_pools + 2 * n_pub} CDFs sent are valid")


async def test_synthetic() -> None:
    """Shapes the 78 do not hold: many outcomes, open bounds on a log axis, three members."""
    bot2, bot1 = make_bot(None), make_bot("1")
    wide_discrete = DiscreteQuestion(
        question_text="How many items will be counted?", id_of_post=1, id_of_question=1,
        lower_bound=-0.5, upper_bound=250.5, open_lower_bound=False, open_upper_bound=False, cdf_size=252,
    )
    log_open = NumericQuestion(
        question_text="What will the index be?", id_of_post=2, id_of_question=2, lower_bound=1.0,
        upper_bound=10000.0, zero_point=0.0, open_lower_bound=True, open_upper_bound=True,
    )
    lower_open = NumericQuestion(
        question_text="What will the rate be?", id_of_post=3, id_of_question=3, lower_bound=0.0,
        upper_bound=10.0, open_lower_bound=True, open_upper_bound=False,
    )
    levels = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

    def spread(center: float, width: float) -> list:
        return [[p, center + width * (p - 0.5)] for p in levels]

    shapes = [
        ("251 outcomes, narrow", wide_discrete, [spread(20, 6), spread(24, 8)]),
        ("251 outcomes, three members", wide_discrete, [spread(20, 6), spread(24, 8), spread(30, 12)]),
        ("log axis, open bounds", log_open, [[[p, 50 * 3 ** (p - 0.5)] for p in levels],
                                             [[p, 80 * 4 ** (p - 0.5)] for p in levels]]),
        ("open lower bound", lower_open, [spread(2, 3), spread(3, 2)]),
    ]
    for label, q, members in shapes:
        sent2 = await bot_sends(bot2, q, members)
        sent1 = await bot_sends(bot1, q, members)
        assert sent2 == await today_cdf(members, q, False), f"{label}: default differs from today's path"
        # One library pass after the members' pointwise median, the library's pooling rule.
        dists = [build_member(m, q, False) for m in members]
        heights = np.median(np.array([[p.percentile for p in d.get_cdf()] for d in dists]), axis=0)
        xs = [p.value for p in dists[0].get_cdf()]
        assert sent1 == review_lib_pass(heights, xs, q).tolist(), f"{label}: 1 pass is not one pass after the median"
        check_valid(sent2, q, f"{label}, default")
        check_valid(sent1, q, f"{label}, 1 pass")
    # A market-series question: the pool is mixed with the statistical
    # baseline (bot._blend_market_baseline), which reads the pool's CDF.
    baseline = types.SimpleNamespace(percentiles={1: 0.5, 5: 1.0, 10: 1.5, 25: 2.0, 50: 2.5, 75: 3.0, 90: 4.0,
                                                  95: 4.5, 99: 6.0})
    bot_module.market_baseline_of = lambda question: baseline
    try:
        members = [spread(2, 3), spread(3, 2)]
        blended2 = await bot_sends(bot2, lower_open, members)
        blended1 = await bot_sends(bot1, lower_open, members)
    finally:
        bot_module.market_baseline_of = _no_market_baseline
    assert blended2 != await bot_sends(bot2, lower_open, members), "the baseline was not mixed in"
    check_valid(blended2, lower_open, "market blend, default")
    check_valid(blended1, lower_open, "market blend, 1 pass")
    # A single answer meets one pass in both modes.
    for label, q, members in shapes:
        alone = [members[0]]
        assert await bot_sends(bot1, q, alone) == await bot_sends(bot2, q, alone), f"{label}: a single answer changed"
    # The wrapper only takes a pooled grid.
    try:
        PooledDistribution.of(build_member(spread(3, 2), lower_open, False)).get_cdf()
    except ValueError:
        pass
    else:
        raise AssertionError("PooledDistribution accepted a distribution that is not a full grid")
    print(f"synthetic: {len(shapes)} shapes valid in both modes, 1 pass = one pass after the median;"
          " the market blend valid in both modes; a single answer is the same in both modes")


async def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    await test_env_reading()
    if os.path.exists(FIXTURE):
        with open(FIXTURE, encoding="utf-8") as fh:
            cases = json.load(fh)["cases"]
        assert len(cases) == 78 and sum(1 for c in cases if "published" in c) == 35
        await test_recorded(cases)
    else:
        print(f"recorded cases skipped: no fixture at {FIXTURE} (set V2_FIXTURE)")
    await test_synthetic()
    print("all passed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(main())
