"""
Forecasting bot for the Metaculus FutureEval tournaments.

Built on `ForecastBot` from forecasting-tools. For each question the parent
class runs `run_research`, then the forecast method for the question type,
aggregates, and publishes when publish_reports_to_metaculus is True.

This subclass adds research from several providers, a cross-family model
ensemble for every question type, per-model forecast records, and optional
Platt calibration. The forecast prompts follow the official Metaculus
template closely.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import numpy as np
from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

import anthropic_credit
import claude_search
import evidence_packet
import gap_fill
import implied_vol
import market_query
import supervisor as supervisor_module
from calibration import apply_platt
from series_cards import with_card
from market_baseline import baseline_for_question as market_baseline_of
from market_baseline import block_for_question as market_block
from numeric_cdf import PooledDistribution, SmoothDistribution, is_count_question
from resolution_fetch import fetch_resolution_sources

logger = logging.getLogger(__name__)


# The error when no member (nor the reserve) answered a question.
ALL_MODELS_FAILED = "every forecasting model failed on this question"
# The record name of the agent's second run (AGENT_TWICE): "<agent>#2".
TWICE_SUFFIX = "#2"


# The base-rate lines of the binary prompt. The old one states a single rate
# and tells the model it is overconfident; the counted one asks for the
# reference class as "N of D" and, where nothing can be counted, gives the
# rates of our own resolved binaries in these tournaments (163 questions of
# R1 to R5 and the Fall, data/resultados_2026-12-03/releituras/RESULTADO.md
# item 7: 36% Yes overall, "by date X" 38%, a number past a threshold 44%).
# The Good Judgment Project's rates (by date 18%) do not hold here: on our
# questions they would push the agent further toward No where it already
# sits below the rate (mean 0.33 against 0.40 Yes). The leaders count the
# base rate first (data/resultados_2026-12-02/lideres/raciocinio/PADROES.md,
# pattern 2), and our published binaries were timid (calibration slope
# 1.30), so the counted lines drop the "overconfident" warning.
BASE_RATE_OLD = """\
You also remember that most things that have never
happened before do not happen in the next few months. Historically,
forecasters like you have been overconfident, and only about 35% of
Metaculus binary questions resolve Yes."""
BASE_RATE_COUNTED = """\
You also remember that most things that have never
happened before do not happen in the next few months. Count the base rate
instead of assuming one: name the reference class and write it as "N of D"
from past cases you can list or find. Where you cannot count, start from
how questions like this one have resolved in these tournaments: about 36%
of binary questions resolved Yes, "will X happen by <date>" questions about
38%, and questions on a number crossing a threshold about 44%. Then move
from that base rate as far as the specific evidence for this question
warrants, in either direction."""


def binary_base_rate_arm(post_id: int | None) -> str:
    """
    "counted" or "old": which base-rate lines a binary question's prompt
    carries. BINARY_BASE_RATE_AB=1 (the default) splits questions by the
    parity of the post id, odd ones counted, so the tournament itself
    measures the change on comparable questions at no extra cost (read it
    with this same function); "all" gives every question the counted lines,
    0 none.
    """
    mode = (os.getenv("BINARY_BASE_RATE_AB") or "1").strip().lower()
    if mode == "all":
        return "counted"
    if mode == "0" or post_id is None:
        return "old"
    return "counted" if post_id % 2 else "old"


def prompt_v3_arm(post_id: int | None) -> str:
    """
    "v3" or "old": whether a question's prompt carries the v3 lines (2026-12-09,
    resultados_2026-12-09/PLANO.md item 4): the map of primary-record APIs and
    the exact series on every type, the betting market as the start on sports
    results (item 14: our Fall sports questions lost 6.5 per question to the
    median bot), the deadline check on binaries (+0.83
    [-0.00; +1.65] on 67 binaries with Sonnet, resultados_2026-11-24/binarias),
    and building a numeric outcome from its parts with explicit tails (the
    leaders' pattern, resultados_2026-12-09/lideres). PROMPT_V3_AB=1 (the
    default) gives it to posts whose id has its second bit set, (id // 2) % 2,
    independent of the parity the other two A/Bs use, so each of their arms
    holds both v3 arms; "all" gives every question the lines, 0 none.
    """
    mode = (os.getenv("PROMPT_V3_AB") or "1").strip().lower()
    if mode == "all":
        return "v3"
    if mode == "0" or post_id is None:
        return "old"
    return "v3" if (post_id // 2) % 2 else "old"


_V3_RECORDS = """Primary records settle questions faster than news. Where the question resolves on one, query it directly:
- SEC filings: https://data.sec.gov/submissions/CIK##########.json (the 10-digit CIK) and https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json; full-text search at https://efts.sec.gov/LATEST/search-index?q=... with both startdt and enddt (one date alone is ignored). The SEC refuses requests without a descriptive User-Agent.
- Economic series: https://fred.stlouisfed.org/graph/fredgraph.csv?id=SERIES, and the first release on ALFRED (https://alfred.stlouisfed.org) when the series is revised.
- US federal rules and notices: https://www.federalregister.gov/api/v1/documents.json
- US court dockets: https://www.courtlistener.com/api/rest/v4/
- US Treasury data: https://api.fiscaldata.treasury.gov
Name the exact series and variant the question resolves on (total or component, seasonally adjusted or not, first release or revised) and the ones it could be confused with. If the source publishes its own forecast or first release, read it.
A live list (current advisories, open cases, active notices) shows only what is still active: rebuild its history from archived snapshots (https://web.archive.org) or the source's feed before you compute a rate from it.
For a sports result (a match, fight, race or season outcome), start from the betting market: the odds of two or more bookmakers or an exchange, with the bookmaker margin removed, mapped onto the question's exact options. Move away from them only for a reason the market cannot know yet, and say which."""

_V3_DEADLINE = """Deadline check. Before the final probability, write three short lines:
1. Path to Yes: the concrete steps that still have to happen inside the window, who must take them, and whether any of them is already scheduled.
2. Time: count the calendar days and the working days left for those steps and say how long steps of this kind usually take. Announced dates of this kind often slip.
3. Base rate: how often events like this one happened in comparable windows.
If no step toward Yes is scheduled inside the window and the base rate is low, the probability belongs in single digits, not between 15% and 30%. A number near the middle needs evidence on both sides, not a lack of information. The same holds mirrored when Yes is what happens if nothing changes."""

_V3_PARTS = """Build the number from its parts when it is a sum, difference or ratio (guidance plus the usual beat, months already published plus the months left, a count to date plus the expected additions): give each part its source and its own 10th to 90th percentile range, combine them, and set your range from that combination rather than from a feel for the total. Then name the one or two surprises that would take the outcome beyond your 5th or 95th percentile and the chance you give each, and make your tails carry that chance."""

_V3_COUNTS = """If the options are counts or dates, build the probabilities instead of judging them:
1. Write what is already fixed: the count so far, or the steps already completed, with source and date.
2. List the remaining opportunities by name and date (races, sessions, launches, votes, scheduled steps) and how many are left. Include likely ones that are not yet dated, and say how often undated items of this kind happened in past windows.
3. Give each opportunity its chance of changing the count, taken from how often comparable opportunities did in recent history, written as "N of D". For a date option, use the reported schedule and how often schedules of this kind held; the absence of a step that normally comes just before the date is not by itself evidence of delay.
4. Combine these into a probability for each option (a short calculation is enough). The option that holds if nothing changes gets at least the chance that none of the remaining opportunities changes the outcome.
5. A market price is a check, not the answer: note its date and liquidity, and do not carry over a stale or thin quote."""

_FINAL_ANSWER = "\n\nThe last thing you write"


def with_v3(prompt: str, post_id: int | None, *blocks: str) -> str:
    """The prompt with the v3 blocks put just before its final-answer line, on the v3 arm; unchanged on the old one."""
    if prompt_v3_arm(post_id) != "v3" or _FINAL_ANSWER not in prompt:
        return prompt
    return prompt.replace(_FINAL_ANSWER, "\n\n" + "\n\n".join(blocks) + _FINAL_ANSWER, 1)


_RESOLUTION_CHECK = """Resolution mechanics. Before you settle on a number, read how the question resolves and check four things:
1. The newest data at the source itself: open the resolution source and list its latest releases or files. A new release is often published, or reachable by changing the date in its URL or file name, before any page links to it or the news reports it. Use the newest one you can reach, with its date.
2. Data already published: when the outcome adds up a period that has started (a month, a quarter, a count to date), compute from the part already published plus an estimate of the part left, not from a feel for the total.
3. What happens if nothing changes: if the source may not publish again before the resolution date, or the asset may stop trading (suspension, delisting, holiday), the question resolves on the last value. Estimate that chance from the source's own publishing record (how many of its recent updates came on time) and give it to the current value.
4. The exact snapshot: the time, timezone, version and units of the value the question reads."""


def with_resolution_check(prompt: str) -> str:
    """
    The prompt with the resolution-mechanics lines put just before its
    final-answer line, on every question and every A/B arm (2026-12-17,
    resultados_2026-12-17: the leaders' and Metaculus's agents' largest wins
    over us came from the source's newest file before it was linked, the
    period already published, and the value holding when the source does not
    update or the stock is suspended). Common to all arms, it leaves the
    prompt A/Bs comparable. RESOLUTION_CHECK=0 turns it off.
    """
    if (os.getenv("RESOLUTION_CHECK") or "1").strip() == "0" or _FINAL_ANSWER not in prompt:
        return prompt
    return prompt.replace(_FINAL_ANSWER, "\n\n" + _RESOLUTION_CHECK + _FINAL_ANSWER, 1)


def numeric_band_arm(post_id: int | None) -> str:
    """
    "band" or "old": whether a numeric question's prompt asks for the spread
    of the series' past changes over the same horizon and sets the 10-90
    range from it (idea 6 of the open-code review: leaders' ranges are 0.53
    to 0.60 of ours with the same centre; Pirohuni measured a sigma of about
    0.045 against 0.175 to 0.34 in his ensemble). NUMERIC_BAND_AB=1 (the
    default) gives it to odd post ids, so the tournament measures it on
    comparable questions (read it with this same function); "all" gives
    every question the band lines, 0 none.
    """
    mode = (os.getenv("NUMERIC_BAND_AB") or "1").strip().lower()
    if mode == "all":
        return "band"
    if mode == "0" or post_id is None:
        return "old"
    return "band" if post_id % 2 else "old"


_NUMERIC_WIDTH_OLD = """
            You remind yourself that good forecasters are humble and set wide 90/10
            confidence intervals to account for unknown unknowns.
"""

_NUMERIC_WIDTH_BAND = """
            (g) The spread history gives: if the value is a series whose past values
            you have (in the research, the briefing or a data file), how far it has
            moved in the past over a period as long as the time left, for example the
            10th and 90th percentiles of its past changes over that many days or
            releases, and the same calendar window in earlier years. Compute it in
            code when you can, and say how many past periods it rests on.

            Set your 10th to 90th percentile range from that spread when you have it,
            and make it wider only for a reason you can name (a scheduled release or
            decision, a change of regime, a revision of the series). Without such a
            history, set wide 90/10 intervals to account for unknown unknowns.
"""


def _env_float(name: str, default: float) -> float:
    """Reads a float from the environment, treating empty or blank values as unset."""
    raw = (os.getenv(name) or "").strip()
    return float(raw) if raw else default


def _trimmed_mean(values: list[float]) -> float:
    """
    Ensemble consensus that discards the extremes, protecting against one
    outlying model:
      1-2 values -> mean
      3-4 values -> median
      5 or more  -> drop the lowest and highest, mean of the rest
    """
    vs = sorted(values)
    n = len(vs)
    if n <= 2:
        return sum(vs) / n
    if n <= 4:
        mid = n // 2
        return vs[mid] if n % 2 else (vs[mid - 1] + vs[mid]) / 2
    middle = vs[1:-1]
    return sum(middle) / len(middle)


def _logodds_mean(values: list[float]) -> float:
    """
    Mean in log-odds (the geometric mean of the odds), each value clipped to
    1%..99% first. When members agree on the side it lands a little further
    from 50% than the plain mean. Replays of MiniBench round 1 (seats_replay.py)
    scored it 0.3 to 0.6 points per binary question above the plain mean,
    better on 24 or 25 of 29 questions; round 2, with GPT-6.1 Sol and Sonnet
    5.5, +0.4 (90% CI +0.07 to +0.79), better on 28 of 35. Default since
    2026-10-19.
    """
    clipped = [min(0.99, max(0.01, v)) for v in values]
    z = sum(math.log(v / (1 - v)) for v in clipped) / len(clipped)
    return 1 / (1 + math.exp(-z))


# Every model's forecast, one JSON object per line, for scoring once questions
# resolve (analyze_results.py). The GitHub workflow uploads it as an artifact.
FORECAST_LOG = os.path.join("logs", "forecasts.jsonl")


def _serialize(prediction: Any) -> Any:
    if isinstance(prediction, float):
        return round(prediction, 4)
    if isinstance(prediction, PredictedOptionList):
        return {o.option_name: round(o.probability, 4) for o in prediction.predicted_options}
    if isinstance(prediction, NumericDistribution):
        return [[round(p.percentile, 4), p.value] for p in prediction.declared_percentiles]
    if isinstance(prediction, list):
        return prediction
    return str(prediction)


def _record(question: MetaculusQuestion, model: str, role: str, prediction: Any, extra: dict | None = None) -> None:
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "post_id": question.id_of_post,
        "question_id": question.id_of_question,
        "url": question.page_url,
        "type": type(question).__name__,
        "model": model,
        "role": role,
        "forecast": _serialize(prediction),
    }
    # A numeric answer's floor (_usable_floor), which every rebuild of the
    # published forecast applies (live_score.load_records).
    if getattr(prediction, "floor", None) is not None:
        row["floor"] = prediction.floor
    if extra:
        row.update(extra)
    try:
        os.makedirs(os.path.dirname(FORECAST_LOG), exist_ok=True)
        with open(FORECAST_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning(f"Could not write {FORECAST_LOG}: {exc}")


# The names of the two agent forms, on the Anthropic API and on Claude Code.
# Both are told to begin their answer with "Resolution source: <name and
# URL> (opened: yes)" or "(opened: no, <reason>)" (agent_forecaster._SYSTEM,
# cc_forecaster._SYSTEM_AGENT).
_AGENT_NAMES = ("agent/", "claudecode-agent/")
_OPENED = re.compile(r"\(\s*opened\s*:\s*(yes|no)\b", re.IGNORECASE)


def _source_opened(text: str) -> bool | None:
    """What the first line of an agent's answer says of the resolution source: True for "(opened: yes)", False for "(opened: no ...)", None otherwise."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    m = _OPENED.search(first)
    return None if m is None else m.group(1).lower() == "yes"


def _agent_fields(name: str, role: str, text: str) -> dict | None:
    """
    The field only an agent member's record has: whether its answer says it
    opened the resolution source (`source_opened`), so the forecasts made
    with the source read can be scored apart.
    """
    if role != "member" or not name.startswith(_AGENT_NAMES):
        return None
    return {"source_opened": _source_opened(text)}


def _publishes_alone(name: str) -> bool:
    """
    Whether the forecaster that answered in the agent's seat is one AGENT_ALONE
    publishes alone: an agent (on the API, or its Claude Code stand-in in the
    agent form) on an Opus model. The evidence was the Opus agent; a Sonnet
    agent, or a stand-in that only reads the briefing, keeps the pool.
    """
    return name.startswith(_AGENT_NAMES) and "opus" in name.lower()


_FLOOR_LINE = re.compile(r"^[ \t>*_-]*Floor[ \t*_]*:[ \t*_]*\$?([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE | re.MULTILINE)


def _read_floor(text: str) -> float | None:
    """The last "Floor: XX" line of a numeric answer (a cumulative count's latest official figure), or None."""
    found = _FLOOR_LINE.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def _usable_floor(floor: float | None, percentiles: list) -> float | None:
    """
    The stated floor when the answer's own percentiles agree with it: at or
    below the lowest one. A floor above it is a contradiction or a unit slip
    (the parser model may have converted the percentiles but not the floor),
    so none is applied. The mass a floor removes is then only what the 15%
    widening and the interpolation's tail put under the answer's lowest
    percentile: on 22 past cumulative counts, +2.02 per count and never a
    cost (resultados_2026-12-03/releituras/RESULTADO.md, section 8).
    """
    if floor is None or not percentiles:
        return None
    lowest = min(float(p.value) for p in percentiles)
    return floor if floor <= lowest else None


_PROBABILITY_LINE = re.compile(
    r"^[ \t>*_-]*Probability[ \t*_]*:[ \t*_]*(\d{1,3}(?:\.\d+)?)[ \t]*%", re.IGNORECASE | re.MULTILINE
)


# Asked when the parser model on OpenAI fails (ForecasterBot._structure).
PARSER_FALLBACK = "openrouter/anthropic/claude-haiku-5.5"


def _read_probability(text: str) -> float | None:
    """The last "Probability: ZZ%" line of a binary answer as a fraction, or None when there is none from 0 to 100."""
    found = _PROBABILITY_LINE.findall(text)
    if not found:
        return None
    value = float(found[-1])
    return value / 100 if 0 <= value <= 100 else None


def _align_options(parsed: PredictedOptionList, options: list[str]) -> PredictedOptionList | None:
    """
    Maps a parsed answer onto the question's exact option names, in order, so
    answers from different models can be averaged. Falls back to position when
    the names do not match but the count does. Returns None when neither works.
    """
    by_name = {o.option_name.strip().lower(): o.probability for o in parsed.predicted_options}
    probs = [by_name.get(name.strip().lower()) for name in options]
    if any(p is None for p in probs):
        if len(parsed.predicted_options) != len(options):
            return None
        logger.warning("Option names did not match the question; using their order")
        probs = [o.probability for o in parsed.predicted_options]
    total = sum(probs)
    if total <= 0:
        return None
    if abs(total - 1) > 0.02:
        logger.warning(f"Option probabilities summed to {total:.2f} before normalizing; check the parse")
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=p / total)
            for name, p in zip(options, probs)
        ]
    )


def _norm_option(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _parse_option_lines(text: str, options: list[str]) -> PredictedOptionList | None:
    """
    Reads the final "Option: NN%" lines with code, as a fallback when the
    parser model fails. With many options (a Formula One championship had
    about 20) the parser model failed on both members and the question went
    unanswered. Lines are read from the end, so the final answer block wins;
    every option must be found, or None is returned.
    """
    wanted = {_norm_option(o): o for o in options}
    found: dict[str, float] = {}
    for line in reversed(text.splitlines()):
        left, sep, right = line.rpartition(":")
        value = re.match(r"^\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%?\**\s*$", right) if sep else None
        if not value:
            continue
        # The name as written, then without a list bullet or number, then
        # without an "Option A:" prefix: an option can itself start with a
        # number ("1. FC Union Berlin vs. ...").
        stripped = re.sub(r"^\s*[-*\d.)]+\s*", "", left)
        candidates = (left, stripped, re.sub(r"^\s*option[_ ]?[a-z0-9]?\s*[:.)-]\s*", "", stripped, flags=re.IGNORECASE))
        option = next((wanted[n] for n in (_norm_option(c.strip("`\"' *")) for c in candidates) if n in wanted), None)
        if option is not None and option not in found:
            found[option] = float(value.group(1))
        if len(found) == len(options):
            break
    if len(found) != len(options):
        # Models often copy the prompt's placeholders, "Option_A: 0.07", one
        # letter per option in the question's order.
        lettered: dict[int, float] = {}
        for line in reversed(text.splitlines()):
            m = re.match(r"^\s*\**option[_ ]([A-Z])\**\s*[:=]\s*\**\s*([0-9]+(?:\.[0-9]+)?)\s*%?", line, re.IGNORECASE)
            if m:
                lettered.setdefault(ord(m.group(1).upper()) - ord("A"), float(m.group(2)))
        if sorted(lettered) != list(range(len(options))):
            return None
        found = {options[i]: v for i, v in lettered.items()}
    values = [found[o] for o in options]
    if max(values) > 1.0:
        values = [v / 100 for v in values]
    values = [max(v, 0.001) for v in values]
    total = sum(values)
    return PredictedOptionList(
        predicted_options=[PredictedOption(option_name=o, probability=v / total) for o, v in zip(options, values)]
    )


_PERCENTILE_LINE = re.compile(
    r"^\s*[-*]*\s*\**\s*Percentile\s*(\d{1,2})\s*\**\s*[:=]\s*\**\s*"
    r"([-+−]?)\s*\$?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)(.*)$",
    re.IGNORECASE,
)
# A scale word after the number ("1.2 million", "3bn") needs the parser
# model's unit conversion, so the code reader leaves that answer to it.
_SCALE_WORD = re.compile(r"(?i)^(thousand|million|billion|trillion|k|m|mn|mm|b|bn|t|tn)\b")


def _parse_percentile_lines(text: str) -> list[Percentile] | None:
    """
    Reads the final "Percentile N: X" block with code. The parser model can
    take its numbers from a table earlier in the answer: in a replay where the
    prompt asked for an explicit model of the distribution, it failed on 2 of
    3 answers whose final block was correct. The block is read from the end
    of the text; it must hold the six or the thirteen levels the prompts have
    asked for, plain numbers that never fall as the level rises (ties occur
    on count questions and SmoothDistribution handles them), or None is
    returned and the parser model reads the answer.
    """
    lines = text.splitlines()
    end = next((i for i in range(len(lines) - 1, -1, -1) if _PERCENTILE_LINE.match(lines[i])), None)
    if end is None:
        return None
    found: dict[int, float] = {}
    for line in reversed(lines[: end + 1]):
        m = _PERCENTILE_LINE.match(line)
        if not m:
            if line.strip() in ("", '"', "```", "'"):
                continue
            break
        level, sign, digits, rest = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        if level in found:
            break
        # "1,234.5" is a thousands separator; "34,9" is a decimal comma, left to the parser model.
        if "," in digits and not re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", digits):
            return None
        if _SCALE_WORD.match(rest.strip(" *%")):
            return None
        value = float(digits.replace(",", ""))
        found[level] = -value if sign in ("-", "−") else value
    levels = sorted(found)
    if levels not in ([1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99], [10, 20, 40, 60, 80, 90]):
        return None
    values = [found[k] for k in levels]
    if any(b < a for a, b in zip(values, values[1:])) or values[0] == values[-1]:
        return None
    return [Percentile(percentile=k / 100, value=found[k]) for k in levels]


# Seconds for one question's AskNews searches (two calls and the library's 12 s
# pause take about 15). Its client has no timeout of its own.
ASKNEWS_LIMIT_S = 120


async def _asknews_latest(searcher: Any, query: str) -> str:
    """AskNews latest-news search only (1 call), formatted like AskNewsSearcher's full search."""
    from asknews_sdk import AsyncAskNewsSDK

    async with AsyncAskNewsSDK(
        client_id=searcher.client_id,
        client_secret=searcher.client_secret,
        api_key=searcher.api_key,
        scopes={"news"},
    ) as ask:
        response = await ask.news.search_news(
            query=query,
            n_articles=6,
            return_type="both",
            strategy="latest news",
            try_cache="1h",
        )
    articles = response.as_dicts
    header = "Here are the relevant news articles:\n\n"
    return header + (searcher._format_articles(articles) if articles else "No articles were found.\n\n")


def _fmt_num(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"


def _quantile(dist: NumericDistribution, q: float) -> float:
    """Value at cumulative probability q, interpolated from the declared percentiles."""
    pts = sorted((p.percentile, p.value) for p in dist.declared_percentiles)
    for (p0, v0), (p1, v1) in zip(pts, pts[1:]):
        if p0 <= q <= p1:
            return v0 if p1 == p0 else v0 + (v1 - v0) * (q - p0) / (p1 - p0)
    return pts[0][1] if q < pts[0][0] else pts[-1][1]


def _short(prediction: Any) -> str:
    """A forecast in a few words, for the supervisor's message."""
    if isinstance(prediction, float):
        return f"{prediction:.1%}"
    if isinstance(prediction, PredictedOptionList):
        return ", ".join(f"{o.option_name} {o.probability:.0%}" for o in prediction.predicted_options)
    if isinstance(prediction, NumericDistribution):
        return " | ".join(f"P{q} {_fmt_num(_quantile(prediction, q / 100))}" for q in (5, 10, 25, 50, 75, 90, 95))
    return str(prediction)


def _in_share(question: MetaculusQuestion, share: float) -> bool:
    """Whether a question falls in a fixed sample of about `share` of all questions, chosen by its post id."""
    if share >= 1:
        return True
    return ((question.id_of_post or 0) * 2654435761) % 1000 < share * 1000


class ForecasterBot(ForecastBot):
    # One question at a time. Rate limits, not CPU, are the bottleneck.
    _max_concurrent_questions = 1
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)

    # How many samples the parser uses to validate each structured extraction.
    _structure_output_validation_samples = 2

    def __init__(
        self,
        *args,
        ensemble: list[GeneralLlm] | None = None,
        shadows: list[tuple[str, GeneralLlm]] | None = None,
        cc_shadows: list[tuple[str, Any]] | None = None,
        reserve: tuple[str, GeneralLlm] | None = None,
        agent_seat: Any = None,
        agent_alone: bool = False,
        agent_partner: Any = None,
        packet_llm: GeneralLlm | None = None,
        market_llm: GeneralLlm | None = None,
        gap_agent: Any = None,
        supervisor: Any = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # Deferred panel experiments, recorded as shadows after the run's
        # forecasts are published (run_deferred_shadows): the gap-fill pass
        # (gap_fill.py) with the members answering again on its findings,
        # and the supervisor (supervisor.py) over every analysis. None = off.
        self._gap_agent = gap_agent
        self._supervisor = supervisor
        self._panels: list[tuple] = []

        # Evidence packet (evidence_packet.py): one call that sorts, dates and
        # grades the research before the forecasters read it. None = off.
        self._packet_llm = packet_llm
        # Reads single-series market questions for market_query.py. None = off.
        self._market_llm = market_llm
        # How binary members are combined: "logodds" (default) or "mean".
        self._binary_pool = os.getenv("BINARY_POOL", "logodds").strip().lower() or "logodds"

        # Shadow models answer every question alongside the ensemble but are
        # only recorded to FORECAST_LOG, never aggregated or published. They
        # let a candidate configuration be scored on live questions.
        self._shadows = list(shadows or [])
        # Slow shadows (an llm with deferred = True, such as the agentic
        # forecaster) wait here and run after the run's forecasts are
        # published (run_deferred_shadows), so they never delay a question.
        self._deferred_shadows: list[tuple] = []
        # Shadows on the Claude Code CLI (cc_forecaster.py, the bot maker's
        # Claude subscription) wait in their own queue and run last, all at
        # once (run_claude_code_shadows).
        self._cc_shadows = list(cc_shadows or [])
        self._cc_queue: list[tuple] = []
        # The research behind each queued question's prompt, by question id,
        # for the shadows named "<spec>+<variant>" (prompt_variants.py).
        self._cc_research: dict[Any, str] = {}
        if self._cc_shadows:
            logger.info(f"Claude Code shadows (recorded only, run last): {', '.join(n for n, _ in self._cc_shadows)}")
        # Failed or unparsable answers per model in this run, reported by main.py.
        self.model_failures: dict[str, int] = {}
        # Question id -> reason ("insurance", "open_baseline"), set by main.py
        # on Market Pulse: those get the market baseline alone, with no
        # research and no model (_research_and_make_predictions).
        self.baseline_only: dict[Any, str] = {}
        if self._shadows:
            logger.info(f"Shadow models (recorded only): {', '.join(n for n, _ in self._shadows)}")

        # Platt calibration coefficients; identity by default. _env_float
        # because GitHub Actions passes unset repository variables as empty
        # strings, and float("") would crash before the first question.
        self._cal_a = _env_float("CALIBRATION_A", 1.0)
        self._cal_b = _env_float("CALIBRATION_B", 0.0)
        if (self._cal_a, self._cal_b) != (1.0, 0.0):
            logger.info(f"Calibration on: A={self._cal_a}, B={self._cal_b}")

        # How a model's percentiles become the numeric CDF (numeric_cdf.py).
        # Replayed on the 24 numeric and discrete questions of MiniBench round
        # 1 (numeric_replay.py), PCHIP with the percentiles stretched 15% from
        # the median scored +5.74 peer points per question over the library's
        # linear interpolation (90% CI +0.10 to +11.86), in line with a public
        # replay on 97 questions (+4.92). NUMERIC_CDF=linear and
        # NUMERIC_WIDEN=1 restore the library's construction. The 15% came
        # from the sample that chose it; outside it the pool lost -1.25 per
        # question with it [-2.34; -0.06], n=147 (resultados_2026-12-09
        # /revisao), and on the shadow board of 2026-12-09 widening 5% beat
        # 15% by +0.88 [-0.54; +2.13] on 31 numeric questions from 11-15 on
        # (P 0.60, largest win 8% of the gain): promoted to 1.05.
        self._cdf_method = (os.getenv("NUMERIC_CDF") or "").strip() or "pchip"
        if self._cdf_method not in ("pchip", "pchip-body", "linear"):
            logger.warning(f"Unknown NUMERIC_CDF {self._cdf_method!r}; using pchip")
            self._cdf_method = "pchip"
        self._cdf_widen = _env_float("NUMERIC_WIDEN", 1.05)
        logger.info(f"Numeric CDF: {self._cdf_method}, widen {self._cdf_widen}")

        # Passes of the library's standardization over the pooled numeric
        # CDF. Each member's CDF comes out of SmoothDistribution already
        # standardized; the library then standardizes the members' pointwise
        # median twice, when ForecastBot aggregates the samples and again
        # when the report is published, while a single answer meets only the
        # second. Each pass mixes in about 1% of a uniform CDF again. On the
        # 78 numeric and discrete questions of the 2026-11-24 review (35 live,
        # 43 replayed), the pool of Sonnet 5.5 and the agent scored +0.25 per
        # question with one pass instead of two (95% CI +0.18 to +0.32; 70
        # better, 8 worse). NUMERIC_POOL_PASSES=1 keeps only the pass at
        # publishing (numeric_cdf.PooledDistribution); 2, the default, is
        # the library's path.
        passes = (os.getenv("NUMERIC_POOL_PASSES") or "").strip() or "2"
        if passes not in ("1", "2"):
            logger.warning(f"Unknown NUMERIC_POOL_PASSES {passes!r}; using 2")
            passes = "2"
        self._numeric_pool_passes = int(passes)
        if self._numeric_pool_passes != 2:
            logger.info(f"Numeric pool: {self._numeric_pool_passes} standardization pass")

        # Models from different families answering the same question. An
        # empty list falls back to the single default model.
        self._ensemble = list(ensemble or [])
        if self._ensemble:
            names = ", ".join(getattr(llm, "record_name", llm.model) for llm in self._ensemble)
            logger.info(f"Ensemble of {len(self._ensemble)} models: {names}")
        # A forecaster asked alongside the members on every question and kept
        # out of the pool unless fewer than two members answer (the agent
        # needs the Anthropic credit and can time out). Its answer is always
        # recorded as a shadow, so the pool with and without it can be scored.
        self._reserve = reserve
        if reserve is not None:
            logger.info(f"Reserve forecaster (pooled only when a member is missing): {reserve[0]}")
        # The agent's seat among the members (main.py) and AGENT_ALONE: when
        # the agent that answers a question is Opus, its forecast is published
        # alone, and the other members' answers are recorded as "benched"
        # (_ask_models).
        self._agent_seat = agent_seat
        self._agent_alone = agent_alone and agent_seat is not None
        if self._agent_alone:
            logger.info("Agent alone (AGENT_ALONE=1): an Opus agent that answers is published alone; "
                        "the other members are asked and recorded as benched, never pooled")
        # AGENT_TWICE=1 (with AGENT_ALONE): on numeric and discrete questions a
        # second independent run of the agent, its CDF combined with the first
        # by the members' rule (for two, their average: a mixture, whose log
        # score is never below the mean of the two runs' scores). Measured on
        # 39 numerics: two runs pooled minus one +1.27 [+0.40; +2.1] per
        # question, again +1.29 on 9 Fall ones (resultados_2026-12-09/PLANO.md).
        self._agent_twice = self._agent_alone and os.getenv("AGENT_TWICE", "0").strip() == "1"
        if self._agent_twice:
            logger.info("Agent twice (AGENT_TWICE=1): numeric and discrete questions get a second agent run, "
                        f"recorded as <agent>{TWICE_SUFFIX} and combined with the first")

        # AGENT_PARTNER_SPEC (with AGENT_ALONE): an agent of another model
        # family asked on the Fall tournament's questions and pooled with the Opus one as an
        # equal (gpt_agent.py has the evidence). It takes the place of the
        # second Opus run, which is then recorded as a shadow and pooled only
        # when the partner fails; when the Opus agent fails, the partner is
        # published by itself.
        self._agent_partner = agent_partner if self._agent_alone else None
        if self._agent_partner is not None:
            logger.info(f"Agent partner: {self._agent_partner.record_name} is pooled with the agent")

        # Research providers used in addition to the primary research model,
        # detected from the keys present or forced with RESEARCH_PROVIDERS.
        # "anthropic-search" is Claude's web search through OpenRouter, a
        # different engine from the primary GPT search.
        override = os.getenv("RESEARCH_PROVIDERS", "").strip()
        if override:
            wanted = [p.strip().lower() for p in override.split(",") if p.strip()]
        else:
            wanted = ["asknews", "exa", "perplexity", "anthropic-search"]
        # keep only providers that have credentials
        self._research_providers = [p for p in wanted if self._provider_ready(p)]
        if self._research_providers:
            logger.info(f"Extra research providers: {', '.join(self._research_providers)}")

    @staticmethod
    def _provider_ready(name: str) -> bool:
        if name == "asknews":
            # AskNewsSearcher accepts OAuth (client id + secret) or an API key.
            return bool(
                (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
                or os.getenv("ASKNEWS_API_KEY")
            )
        if name == "exa":
            return bool(os.getenv("EXA_API_KEY"))
        if name == "perplexity":
            return bool(os.getenv("PERPLEXITY_API_KEY"))
        if name == "anthropic-search":
            return bool(os.getenv("OPENROUTER_API_KEY"))
        return False

    async def _provider(self, name: str, question: MetaculusQuestion, prompt: str) -> str:
        """Runs one additional research provider and returns its text."""
        if name == "asknews":
            from forecasting_tools import AskNewsSearcher

            searcher = AskNewsSearcher()
            # Call budget: the sponsored plan allows 1,000 calls a month and the
            # full search costs 6 (latest news 1, the 160-day archive 5), which
            # the Fall plus MiniBench volume would exceed. MiniBench questions
            # resolve within days, so they get the latest news only; the
            # seasonal tournament keeps both searches.
            if any("minibench" in slug for slug in question.tournament_slugs or []):
                return await asyncio.wait_for(_asknews_latest(searcher, question.question_text), ASKNEWS_LIMIT_S)
            # The _async variant: get_formatted_news is synchronous and returns
            # a str, so awaiting it fails (silently, since provider errors are
            # caught in run_research).
            return await asyncio.wait_for(searcher.get_formatted_news_async(question.question_text), ASKNEWS_LIMIT_S)
        if name == "exa":
            from forecasting_tools import SmartSearcher

            return await SmartSearcher(
                model="openrouter/openai/gpt-5.6-sol", num_searches_to_run=2, num_sites_per_search=8
            ).invoke(prompt)
        if name == "perplexity":
            return await GeneralLlm(model="perplexity/sonar-pro", temperature=0.1).invoke(prompt)
        if name == "anthropic-search":
            # Low reasoning on purpose. Measured 2026-09-22 on Sonnet 4.6:
            # without the parameter a call cost $0.75 in tokens (mean of 3)
            # against $0.14 with "low", because reasoning makes Claude pull
            # about 4x less search content; one call went past 200k input
            # tokens and was billed at the long-context rate. "low" yielded
            # ~60% of the text for a fifth of the price.
            # Through the Anthropic API first (claude_search.py, the bot
            # maker's own credit): the OpenRouter route cost about $0.25 of
            # the tournament key per question. DIRECT_ANTHROPIC=0 skips it.
            direct = bool(os.getenv("ANTHROPIC_API_KEY", "").strip()) and os.getenv("DIRECT_ANTHROPIC", "").strip() != "0"
            if direct:
                try:
                    return await claude_search.research(prompt)
                except claude_search.SearchTimeout:
                    raise  # the time is spent: no second search on OpenRouter
                except Exception as exc:  # noqa: BLE001 - fall back to OpenRouter below
                    if os.getenv("ANTHROPIC_FALLBACK", "").strip() == "0":
                        raise
                    logger.warning(f"Direct Claude search failed ({type(exc).__name__}: {exc}); using OpenRouter")
            return await GeneralLlm(
                model="openrouter/anthropic/claude-sonnet-5:online",
                temperature=0.1, timeout=180, reasoning_effort="low",
            ).invoke(prompt)
        return ""

    # ------------------------------------------------------------------
    # RESEARCH
    # ------------------------------------------------------------------

    _META_RE = re.compile(
        r"community (?:prediction|forecast)[^?]{0,80}?(higher|lower|above|below|greater|less)"
        r"[^?]{0,40}?(\d+(?:\.\d+)?)\s*%",
        re.IGNORECASE,
    )

    def _meta_question_block(self, question: MetaculusQuestion) -> str:
        """
        Extra research instruction for MiniBench meta-questions ("will the
        community prediction be above X% on date D for question Q?").

        Web search tends to hallucinate the current community value, and the
        whole forecast inherits that wrong anchor. Reading it from the API
        would be better, but a bot token cannot see the community prediction
        on questions it has not forecast (tested 2026-09-19), so the research
        is told to read the exact page or report the value as unknown.
        """
        text = question.question_text or ""
        m = self._META_RE.search(text)
        if not m:
            return ""
        direction, threshold = m.group(1), m.group(2)
        return clean_indents(
            f"""
            (j) THIS IS A META-QUESTION about another Metaculus question's
                community prediction, with threshold {threshold}% ({direction}).
                Your single most important job is the CURRENT value of that
                community prediction. Open the referenced Metaculus question
                page itself and read the number shown there. Report it as
                "Community prediction now: N% (seen on <date/time>)". Do NOT
                infer it from news articles or from memory. If you cannot open
                the page, write "Community prediction now: UNKNOWN" and say so.
                A wrong anchor here is worse than no anchor: the forecaster
                will reason about drift from whatever number you give.
            """
        )

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            # MiniBench questions are written and resolved by an LLM that applies
            # the criteria and the named source literally.
            literal_note = (
                " This question is written and resolved by an automated system"
                " that applies the criteria and the named source literally, so"
                " report what the source shows in its own terms and units, and"
                " flag anything a literal reading could resolve differently."
                if any("minibench" in slug for slug in question.tournament_slugs or [])
                else ""
            )
            prompt = clean_indents(
                f"""
                You are a research assistant to a superforecaster. You do NOT
                produce forecasts yourself. You produce the evidence the
                forecaster needs.

                Question:
                {question.question_text}

                Resolution criteria:
                {question.resolution_criteria}

                {question.fine_print}

                Today is {datetime.now().strftime("%Y-%m-%d")}.

                Write a concise but dense rundown covering:
                (a) The status quo: what is true right now, with dates and numbers.
                (b) The most recent relevant news, newest first, each with its date.
                (c) The base rate: how often has this kind of event happened in
                    comparable past cases? Name the reference class you used.
                (d) Scheduled events before resolution that could change the outcome.
                (e) What informed observers, experts or markets currently expect.
                (f) Prediction markets: search Polymarket, Kalshi, Manifold and
                    Metaculus for this exact question or its closest match. If
                    you find one, quote the current price, the market, and the
                    date you saw it, and compare its resolution rules with this
                    question's: a broader or differently measured contract is a
                    ceiling, a floor or a direction, not an anchor. This is one
                    input, not the answer.
                (g) The resolution source: find the exact source the resolution
                    criteria or fine print name (a page, dataset, table, index or
                    official body). Open it and report its name and URL, the latest
                    value or status that matters for this question with its date,
                    and, if the question has a threshold, how far that value is
                    from it. Say whether you opened it: "Resolution source opened:
                    yes", or "Resolution source opened: no" with the reason. Do not
                    substitute a news report for the source when the source itself
                    is reachable.{literal_note}
                (h) What changed since the question was written: list the dated
                    facts the question text and background rely on (a schedule,
                    a count, a value, an "as of" date) and search for anything
                    newer about each one (postponed, rescheduled, cancelled,
                    withdrawn, continued, and the same words in the local
                    language). If a recent, specific report contradicts the
                    official source, say which item changed and what you found;
                    never explain a contradiction away without searching.
                (i) Scheduled events (hearings, court sessions, debates, votes,
                    launches, deal closings, data releases): find the primary
                    document that fixes the date (the docket or court calendar,
                    the official agenda, the filing such as the merger
                    agreement on SEC EDGAR, the publisher's release calendar)
                    and report the date of the most recent primary
                    confirmation and any preparatory step already taken.
                    Check the year of every dated document you use; one from
                    another year is not evidence about this one.
                {self._meta_question_block(question)}
                State plainly where evidence is missing or contradictory. Never
                pad. If the question would resolve today on current information,
                say which way and why. Every number you report must come with
                its source and date; a number you cannot source is a guess, and
                you must label it as one.
                """
            )

            # The primary research model and every extra provider run in
            # parallel; each result becomes a labeled source block. A provider
            # that fails or has no key is simply left out.
            async def primary() -> str:
                r = self.get_llm("researcher")
                if isinstance(r, GeneralLlm):
                    # A researcher on the Anthropic API (the Claude-only
                    # runs) is not asked again once the API refused this
                    # process for credit (anthropic_credit.py): it could only
                    # fail, after the library's retry, and the research keeps
                    # its free sections. Other researchers are untouched.
                    on_anthropic = str(r.model).startswith("anthropic/")
                    if on_anthropic and anthropic_credit.latched() is not None:
                        raise anthropic_credit.CreditExhausted(f"not asked again: {anthropic_credit.latched()}")
                    try:
                        return await r.invoke(prompt)
                    except Exception as exc:
                        if on_anthropic and anthropic_credit.refused(exc):
                            anthropic_credit.latch(exc)
                        raise
                if not r or r in ("None", "no_research"):
                    return ""
                return await self.get_llm("researcher", "llm").invoke(prompt)

            # The pages and files named in the resolution criteria, downloaded
            # by code (resolution_fetch.py). Top bots in MiniBench round 1
            # won several questions by reading the source dataset that the
            # research models could not open. RESOLUTION_FETCH=0 turns it off.
            async def fetched() -> str:
                if os.getenv("RESOLUTION_FETCH", "").strip() == "0":
                    return ""
                return await asyncio.to_thread(fetch_resolution_sources, question)

            # Market-series questions (two assets' return gap, the VIX's
            # maximum, a yield or spread at a date) get the distribution a
            # random walk at today's volatility gives, computed in code from
            # market data (market_baseline.py). MARKET_BASELINE=0 turns it off.
            async def market() -> str:
                if os.getenv("MARKET_BASELINE", "1").strip() == "0":
                    return ""
                block = await asyncio.to_thread(market_block, question)
                if block or self._market_llm is None:
                    return block
                # One series and a date or threshold ("will X close above K
                # on D"): a cheap call names the series, code does the rest
                # (market_query.py). Only recorded as a shadow: on 96 past
                # MiniBench questions (market_query_backtest.py) Claude tied
                # the baseline, seeing it in the research did not help
                # (-1.5 points per question, 90% interval -4.8 to +1.8), and
                # an 80% mixture's gain (+0.9, -1.0 to +2.7) missed the bar
                # set before the test. MARKET_QUERY_BLOCK=1 shows it anyway.
                result = await market_query.for_question(question, self._market_llm)
                if result is None:
                    return ""
                shadow = result.probability if result.probability is not None else [
                    [p / 100, v] for p, v in result.percentiles.items()]
                _record(question, "market-baseline", "shadow", shadow)
                return result.render() if os.getenv("MARKET_QUERY_BLOCK", "").strip() == "1" else ""

            blocks = await asyncio.gather(
                primary(),
                fetched(),
                market(),
                *(self._provider(name, question, prompt) for name in self._research_providers),
                return_exceptions=True,
            )
            parts, sizes = [], []
            labels = ["Primary web research", "Resolution source download", "Market statistics"] + list(
                self._research_providers
            )
            # No URL in the criteria, or a question that is not about a market
            # series, is normal for those two steps, and so is the primary
            # research when it is turned off (RESEARCH_MODEL=none).
            quiet = {"Resolution source download", "Market statistics"}
            if self.get_llm("researcher") in ("None", "no_research"):
                quiet.add("Primary web research")
            for label, b in zip(labels, blocks):
                if isinstance(b, Exception):
                    logger.warning(f"Research provider {label} failed: {type(b).__name__}: {b}")
                    continue
                text = (b or "").strip()
                sizes.append(f"{label} {len(text)}")
                if not text:
                    if label not in quiet:
                        logger.warning(f"Research provider {label} returned nothing for {question.page_url}")
                    continue
                parts.append(f"## Source: {label}\n{text}")
            research = "\n\n".join(parts)

            # Guards: context that silently goes missing has cost other bots badly.
            if not (question.resolution_criteria or "").strip():
                logger.warning(f"No resolution criteria for {question.page_url}")
            if len(research) < 1000:
                logger.warning(f"Research is very short ({len(research)} chars) for {question.page_url}")
            opened = research.count("Resolution source opened: yes")
            downloaded = research.count("\nRead by ")
            missed = research.count("\nNOT READ (")
            logger.info(
                f"Research sizes for {question.page_url} (chars): {', '.join(sizes)}; "
                f"fine print {len((question.fine_print or '').strip())}; "
                f"resolution source opened in {opened} block(s); "
                f"criteria URLs downloaded {downloaded}, not read {missed}"
            )
            if self._packet_llm is not None and research:
                try:
                    research = research + "\n\n" + await evidence_packet.build(self._packet_llm, question, research)
                except Exception as exc:  # noqa: BLE001 - the research stands without it
                    logger.warning(f"Evidence packet failed for {question.page_url}: {type(exc).__name__}: {exc}")
            # A null character (a binary page in the download) makes Metaculus
            # reject the whole comment.
            research = research.replace("\x00", "")
            logger.info(f"Research for {question.page_url} ({len(parts)} sources):\n{research}")
            return research

    # ------------------------------------------------------------------
    # ENSEMBLE
    # ------------------------------------------------------------------

    async def _ask_models(
        self,
        question: MetaculusQuestion,
        prompt: str,
        parse: Callable[[str], Awaitable[Any]],
        research: str = "",
    ) -> list[tuple[str, Any, str]]:
        """
        Sends the same prompt to every ensemble model (or to the default model
        when the ensemble is off) and parses each answer. Returns (model,
        prediction, reasoning) for the models that succeeded, so one failure
        does not sink the question. Shadow models run in parallel and are only
        recorded. `research` is the research text inside the prompt, kept for
        the Claude Code shadows that change the prompt (prompt_variants.py).

        With AGENT_ALONE (main.py), when the forecaster that answered in the
        agent's seat is an Opus agent (_publishes_alone), only its answer is
        returned, so the question takes the one-member path of publication,
        with a first line saying so; the other members' answers are recorded
        as "benched" and the reserve's as a shadow, as always. When the agent
        fails, its answer cannot be parsed or it is not Opus, the pool is
        published and recorded as before; only the members' records wait for
        the last answer.

        The ensemble mixes model families on purpose: in a controlled test on
        202 tournament questions (Schneider and Schramm, 2025), different
        models improved Brier from 0.162 to 0.153, while repeating one model
        did not help.
        """
        members = []
        agent_at = None  # the agent seat's place among this question's members
        for llm in self._ensemble:
            seat = llm
            # A seat whose forecaster depends on the question's tournament
            # (main._SeatByTournament) names the one for this question; None
            # leaves the seat empty here.
            pick = getattr(llm, "for_question", None)
            if pick is not None:
                llm = pick(question)
                if llm is None:
                    continue
            if seat is self._agent_seat:
                agent_at = len(members)
            # record_name keeps one name per forecaster across roles: the agent
            # is "agent/<model>@<effort>" as a member and as a shadow.
            members.append((getattr(llm, "record_name", llm.model), llm))
        if not members:
            default = self.get_llm("default", "llm")
            members = [(default.model, default)]
        # With AGENT_ALONE the members' records wait for every answer: whether
        # each one was pooled ("member") or sat out ("benched") is known only
        # once the agent has answered or failed.
        alone_on = self._agent_alone and agent_at is not None
        # AGENT_TWICE=1: on numeric and discrete questions the agent answers a
        # second time, independently, and when both runs publish alone their
        # CDFs are combined like two members (_twice_numeric).
        twice = alone_on and self._agent_twice and isinstance(question, NumericQuestion)

        async def ask(name: str, llm: GeneralLlm, role: str, suffix: str = "") -> tuple[str, Any, str] | None:
            try:
                answer = await llm.invoke(prompt)
                # A member with a fallback model (main._ClaudeCodeFirst) says
                # which of the two answered: recorded and pooled under it.
                name = getattr(answer, "answered_by", name) + suffix
                # Metaculus rejects a comment with a null character (three
                # numeric questions lost their comment that way in 2026-10/11).
                text = answer.replace("\x00", "")
                prediction = await parse(text)
            except Exception as exc:
                logger.warning(f"{name} ({role}) failed: {type(exc).__name__}: {exc}")
                self.model_failures[f"{name} ({role})"] = self.model_failures.get(f"{name} ({role})", 0) + 1
                return None
            if prediction is None:
                logger.warning(f"{name} ({role}): answer could not be parsed")
                self.model_failures[f"{name} ({role})"] = self.model_failures.get(f"{name} ({role})", 0) + 1
                return None
            if role not in ("reserve", "second", "partner") and not (alone_on and role == "member"):
                _record(question, name, role, prediction, _agent_fields(name, role, text))
            return name, prediction, text

        quick = [(name, llm) for name, llm in self._shadows if not getattr(llm, "deferred", False)]
        self._deferred_shadows += [
            (question, name, llm, prompt, parse) for name, llm in self._shadows if getattr(llm, "deferred", False)
        ]
        self._cc_queue += [(question, name, llm, prompt, parse) for name, llm in self._cc_shadows]
        if self._cc_shadows:
            self._cc_research[question.id_of_question] = research
        reserve = [self._reserve] if self._reserve is not None else []
        second_ask = [ask(members[agent_at][0], members[agent_at][1], "second", TWICE_SUFFIX)] if twice else []
        partner_llm = self._agent_partner if alone_on else None
        if hasattr(partner_llm, "for_question"):  # main._SeatByTournament: None outside its tournament
            partner_llm = partner_llm.for_question(question)
        partner_ask = [ask(partner_llm.record_name, partner_llm, "partner")] if partner_llm is not None else []
        results = await asyncio.gather(
            *(ask(name, llm, "member") for name, llm in members),
            *(ask(name, llm, "reserve") for name, llm in reserve),
            *second_ask,
            *partner_ask,
            *(ask(name, llm, "shadow") for name, llm in quick),
        )
        answers = [r for r in results[: len(members)] if r is not None]
        spare = results[len(members)] if reserve else None
        second = results[len(members) + len(reserve)] if twice else None
        partner = results[len(members) + len(reserve) + len(second_ask)] if partner_ask else None
        alone = None
        promoted = False
        if alone_on:
            agent = results[agent_at]
            if (agent is None or not _publishes_alone(agent[0])) and second is not None and _publishes_alone(second[0]):
                # The first run gave nothing to publish and the second did: the
                # second is the agent's answer, under the agent's own name.
                # (Until 2026-12-31 it was kept as a shadow and the other
                # members, or the partner by itself, were published: 3 of 91
                # numeric questions.)
                agent = (second[0].removesuffix(TWICE_SUFFIX), second[1], second[2])
                second, promoted = None, True
                _record(question, agent[0], "member", agent[1], _agent_fields(agent[0], "member", agent[2]))
            if agent is not None and _publishes_alone(agent[0]):
                alone = agent
            elif partner is not None:
                # The Opus agent gave nothing: its partner is the agent published.
                alone, partner = partner, None
                _record(question, alone[0], "member", alone[1])
            for r in answers:
                role = "member" if alone is None or r is alone else "benched"
                _record(question, r[0], role, r[1], _agent_fields(r[0], role, r[2]))
        if second is not None:
            # Published with the first run only when both are Opus agents that
            # answered; otherwise kept as a shadow, never pooled.
            pooled = partner is None and alone is not None and _publishes_alone(alone[0]) and _publishes_alone(second[0])
            role = "member" if pooled else "shadow"
            _record(question, second[0], role, second[1], _agent_fields(second[0], role, second[2]))
            if role == "shadow":
                second = None
        elif promoted:
            logger.warning(f"{question.page_url}: the agent's first run gave no answer; its second run published")
        elif twice:
            logger.warning(f"{question.page_url}: the agent's second run gave no answer; one run published")
        if partner is not None:
            _record(question, partner[0], "member", partner[1])
        if alone is not None:
            if spare is not None:
                _record(question, spare[0], "shadow", spare[1])
            benched = [r for r in answers if r is not alone]
            logger.info(
                f"{question.page_url}: agent alone, {alone[0]} published by itself"
                + (f"; benched (recorded, not pooled): {', '.join(f'{n} {_short(p)}' for n, p, _ in benched)}"
                   if benched else "; no other member answered")
                + (f"; reserve {spare[0]} recorded as a shadow" if spare is not None else "")
                + (f"; a second run {second[0]} {_short(second[1])} combined with it" if second is not None else "")
                + (f"; its partner {partner[0]} {_short(partner[1])} pooled with it" if partner is not None else "")
            )
            header = (
                f"Published: the agents {alone[0]} and {partner[0]}, pooled as equals (AGENT_PARTNER_SPEC). "
                if partner is not None else
                (f"Published: the forecast of the agent {alone[0]} alone (AGENT_ALONE). " if second is None else
                 f"Published: the agent {alone[0]} alone (AGENT_ALONE), two independent runs with their CDFs "
                 f"combined (AGENT_TWICE). ")
                + (f"The other members answered and were recorded, not pooled: "
                   f"{'; '.join(f'{n} {_short(p)}' for n, p, _ in benched)}." if benched
                   else "No other member answered.")
            )
            answers = [(alone[0], alone[1], f"{header}\n\n{alone[2]}")]
            if second is not None:
                answers.append(second)
            if partner is not None:
                answers.append(partner)
        elif spare is not None:
            _record(question, spare[0], "shadow", spare[1])
            if len(answers) < 2:
                missing = [name for (name, _), r in zip(members, results) if r is None] or ["a second member"]
                logger.warning(f"{question.page_url}: {', '.join(missing)} missing; the reserve {spare[0]} joins the pool")
                _record(question, spare[0], "member", spare[1])
                answers.append(spare)
        if not answers:
            raise RuntimeError(ALL_MODELS_FAILED)
        if (self._gap_agent is not None or self._supervisor is not None) and _in_share(
            question, _env_float("PANEL_SHARE", 1.0)
        ):
            self._panels.append((question, prompt, parse, answers, members))
        return answers

    async def _shadow_answer(
        self, question: MetaculusQuestion, name: str, llm: Any, prompt: str, parse: Callable[[str], Awaitable[Any]],
        reraise: tuple = (),
    ) -> tuple[str, Any, str] | None:
        """
        One shadow answer, parsed and recorded; None (and a failure counted)
        when it fails. Exceptions of the types in `reraise` go to the caller
        uncounted.
        """
        key = f"{name} (shadow)"
        try:
            text = await llm.invoke(prompt)
            prediction = await parse(text)
        except reraise:
            raise
        except Exception as exc:
            logger.warning(f"{key} failed on {question.page_url}: {type(exc).__name__}: {exc}")
            self.model_failures[key] = self.model_failures.get(key, 0) + 1
            return None
        if prediction is None:
            self.model_failures[key] = self.model_failures.get(key, 0) + 1
            return None
        _record(question, name, "shadow", prediction)
        return name, prediction, text

    async def run_deferred_shadows(self) -> None:
        """
        Runs the slow shadow work queued by _ask_models, one question at a
        time, after the run's forecasts are published: the agentic
        forecaster, then the panel experiments (gap-fill and supervisor),
        which read the agent's analysis of the same question. Questions with
        a panel go first. A cap on questions (DEFERRED_MAX_PER_RUN, default
        4) and on time (DEFERRED_BUDGET_S, default 900 seconds, checked
        before each question) keep this phase from delaying the next check
        for new questions; these are samples, not coverage.
        """
        pending, self._deferred_shadows = self._deferred_shadows, []
        panels, self._panels = self._panels, []
        if not pending and not panels:
            return
        agents: dict[int, list[tuple]] = {}
        for item in pending:
            agents.setdefault(item[0].id_of_post, []).append(item)
        panel_of = {panel[0].id_of_post: panel for panel in panels}
        order = list(panel_of) + [q for q in agents if q not in panel_of]
        cap = int((os.getenv("DEFERRED_MAX_PER_RUN") or "").strip() or 4)
        budget = _env_float("DEFERRED_BUDGET_S", 900)
        start = time.monotonic()
        for done, post_id in enumerate(order):
            if done >= cap or time.monotonic() - start > budget:
                logger.info(f"Deferred shadows: stopped after {done} of {len(order)} questions (cap {cap}, {budget:.0f} s)")
                break
            analyses = []
            for question, name, llm, prompt, parse in agents.get(post_id, []):
                answer = await self._shadow_answer(question, name, llm, prompt, parse)
                if answer is not None:
                    analyses.append(answer)
            if post_id in panel_of:
                await self._run_panel(panel_of[post_id], analyses)

    async def run_claude_code_shadows(self) -> None:
        """
        Runs the Claude Code shadows queued by _ask_models (cc_forecaster.py:
        the Claude Code CLI on the bot maker's Claude subscription), after
        the deferred shadows, so they never delay a forecast. Every queued
        call starts at once: the module caps how many CLI processes run
        together (CC_MAX_PARALLEL) and ends every call before the run's
        deadline (RUN_DEADLINE_S in main.py). Each answer is recorded as a
        shadow and never pooled. A call the module skipped for lack of time
        is not a model failure, and once the subscription's usage limit is
        reached the calls that have not started their CLI process are
        skipped (the ones already running end by themselves): every one of
        them, or the ones on a single model family when the limit names it
        (ClaudeCodeLimit.family); a rejected credential stops all of them,
        without a failure either. These are samples, not coverage. A shadow
        named "<spec>+<variant>" is asked with the prompt as that variant of
        prompt_variants.py changes it, and left out, without a failure, on a
        question where the variant has nothing to change. The module's call
        log (logs/cc_calls.jsonl) gets each question's post id and question
        id, to match a recorded forecast with the time limit its call ran
        with.
        """
        pending, self._cc_queue = self._cc_queue, []
        research_of, self._cc_research = self._cc_research, {}
        if not pending:
            return
        import cc_forecaster  # main.py loaded it when a spec asked for it

        variants: dict = {}
        if any("+" in item[1] for item in pending):
            import prompt_variants  # main.py loaded it when a shadow named a variant

            variants = prompt_variants.VARIANTS
        # A rejected credential (cc_forecaster.ClaudeCodeCredential) stops
        # every call of the run and is not a failure of the model either.
        credential = tuple(c for c in (getattr(cc_forecaster, "ClaudeCodeCredential", None),) if c is not None)
        uncounted = (cc_forecaster.ClaudeCodeLimit, cc_forecaster.ClaudeCodeSkipped) + credential
        count = {"recorded": 0, "failed": 0, "no time": 0, "usage limit": 0, "unchanged": 0, "credential": 0}
        # The model families a usage limit holds; None stands for every family.
        held: set = set()

        async def one(question: MetaculusQuestion, name: str, llm: Any, prompt: str, parse: Callable) -> None:
            if None in held or getattr(llm, "family", None) in held:
                count["usage limit"] += 1
                return
            variant = name.partition("+")[2]
            if variant:
                try:
                    # In a thread: a variant may read the web for its block.
                    prompt = await asyncio.to_thread(
                        variants[variant], prompt, question, research_of.get(question.id_of_question, ""))
                except Exception as exc:  # noqa: BLE001 - a variant that fails is a failed answer
                    logger.warning(f"{name} (shadow): prompt variant failed on {question.page_url}: {type(exc).__name__}: {exc}")
                    self.model_failures[f"{name} (shadow)"] = self.model_failures.get(f"{name} (shadow)", 0) + 1
                    count["failed"] += 1
                    return
                if prompt is None:
                    count["unchanged"] += 1
                    return
            # Each of these runs as a task of its own, so the tag is this call's alone.
            cc_forecaster.CALL_TAG.set({"post_id": question.id_of_post, "question_id": question.id_of_question})
            try:
                answer = await self._shadow_answer(question, name, llm, prompt, parse, reraise=uncounted)
            except cc_forecaster.ClaudeCodeLimit as exc:
                family = getattr(exc, "family", None)
                if family not in held and None not in held:
                    # alerts.py opens an issue on this line.
                    logger.warning(f"Claude Code usage limit reached: {exc}. The Claude Code shadows "
                                   + (f"on {family.capitalize()} models " if family else "") + "still waiting are skipped")
                held.add(family)
                count["usage limit"] += 1
            except cc_forecaster.ClaudeCodeSkipped:
                count["no time"] += 1
            except credential:
                count["credential"] += 1  # cc_forecaster.py logged it once, for alerts.py
            else:
                count["recorded" if answer is not None else "failed"] += 1

        results = await asyncio.gather(*(one(*item) for item in pending), return_exceptions=True)
        for error in (r for r in results if isinstance(r, BaseException)):
            logger.warning(f"Claude Code shadow failed outside its call: {type(error).__name__}: {error}")
        logger.info(
            f"Claude Code shadows: {len(pending)} queued, {count['recorded']} recorded, {count['failed']} failed, "
            f"{count['no time']} skipped for lack of time before the run's deadline, "
            f"{count['usage limit']} stopped by the usage limit"
            + (f", {count['unchanged']} left out by a prompt variant with nothing to change" if variants else "")
            + (f", {count['credential']} stopped by a rejected credential" if count["credential"] else "")
        )

    async def _run_panel(self, panel: tuple, agent_answers: list[tuple[str, Any, str]]) -> None:
        """
        The gap-fill pass and the members again on its findings (recorded as
        "gapfill+<member>"), then the supervisor over every analysis
        (recorded as "supervisor/<model>").
        """
        question, prompt, parse, answers, members = panel
        task, gap_answers = prompt, []
        if self._gap_agent is not None:
            try:
                section = await gap_fill.findings(self._gap_agent, prompt)
            except Exception as exc:  # noqa: BLE001 - the panel goes on without it
                logger.warning(f"Gap-fill failed on {question.page_url}: {type(exc).__name__}: {exc}")
                self.model_failures[f"{self._gap_agent.model} (shadow)"] = (
                    self.model_failures.get(f"{self._gap_agent.model} (shadow)", 0) + 1
                )
                section = ""
            if section:
                logger.info(f"Gap-fill findings for {question.page_url}:\n{section}")
                task = gap_fill.with_findings(prompt, section)
                reruns = await asyncio.gather(
                    *(self._shadow_answer(question, f"gapfill+{name}", llm, task, parse) for name, llm in members)
                )
                gap_answers = [r for r in reruns if r is not None]
        if self._supervisor is None:
            return
        analyses = (
            [("read the shared briefing", _short(p), t) for _, p, t in answers]
            + [("read the shared briefing plus a second, verified research pass", _short(p), t) for _, p, t in gap_answers]
            + [("researched on its own with web tools", _short(p), t) for _, p, t in agent_answers]
        )
        if len(analyses) < 2:
            return
        pooled = await self._pooled(question, [p for _, p, _ in answers])
        await self._shadow_answer(
            question, self._supervisor.model, self._supervisor,
            supervisor_module.message(task, analyses, pooled), parse,
        )

    async def _pooled(self, question: MetaculusQuestion, predictions: list[Any]) -> str:
        """The members' pooled forecast in words, as the bot publishes it before any market blend."""
        if len(predictions) == 1:
            return _short(predictions[0])
        if isinstance(predictions[0], float):
            pool = _logodds_mean(predictions) if self._binary_pool == "logodds" else _trimmed_mean(predictions)
            return _short(pool)
        if isinstance(predictions[0], NumericDistribution):
            # The members' percentiles as written, without the 15% widening
            # the bot applies when it builds each CDF: the supervisor's own
            # percentiles get that widening when they are parsed.
            predictions = [
                SmoothDistribution.build(p.declared_percentiles, question, method=self._cdf_method, widen=1.0)
                for p in predictions
            ]
        return _short(await super()._aggregate_predictions(predictions, question))

    # ------------------------------------------------------------------
    # BINARY
    # ------------------------------------------------------------------

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria
            below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) The base rate for this class of event, and the reference class
                you are using.
            (d) A brief description of a scenario that results in a No outcome.
            (e) A brief description of a scenario that results in a Yes outcome.

            You treat the status quo as the current trajectory, not today's
            snapshot: for transient states (an active fire, an outbreak, a
            storm, a crisis) estimate the chance it persists using a daily
            hazard from comparable past cases and the shortest official forecast
            available.
            {{base_rate}}

            Before you commit, check three things that sink otherwise good
            forecasts:
            - The principal actor may have a face-saving route to the outcome
              that you have not listed. A government can return a deportee by
              indicting him; a candidate can enter a race by resigning first; a
              company can skip its usual staged rollout. Name that route
              explicitly before dismissing the outcome.
            - If your research quotes a number as the current state, ask
              whether it is sourced and dated. A stale or misread anchor is the
              single most common cause of catastrophic misses.
            - If the question is about an index or a scale, check its floor and
              ceiling. An outcome outside the range is impossible, not merely
              unlikely.

            Two Metaculus resolution conventions that trip up forecasters:
            - If your research does not positively show that the event has
              already occurred, assume it has NOT occurred yet. Absence of
              evidence in the research is not evidence the event happened.
            - A question phrased "will X happen before <date>" is
              forward-looking: it asks about the window between now and that
              date, not about whether X ever happened in the past.

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        # Put in after clean_indents, so the lines keep the prompt's margin.
        arm = binary_base_rate_arm(question.id_of_post)
        prompt = prompt.replace("{base_rate}", BASE_RATE_COUNTED if arm == "counted" else BASE_RATE_OLD, 1)
        prompt = with_v3(prompt, question.id_of_post, _V3_DEADLINE, _V3_RECORDS)
        prompt = with_resolution_check(prompt)
        prompt = with_card(prompt, question.question_text)

        answers = await self._ask_models(question, prompt, self._parse_binary, research)
        if len(answers) == 1:
            _, value, text = answers[0]
            logger.info(f"Forecast {question.page_url}: {value}")
            return ReasonedPrediction(prediction_value=value, reasoning=text)

        values = [p for _, p, _ in answers]
        consensus = _logodds_mean(values) if self._binary_pool == "logodds" else _trimmed_mean(values)
        if max(values) - min(values) >= 0.30:
            logger.warning(
                f"Members disagree by {max(values) - min(values):.0%} on {question.page_url}: "
                + ", ".join(f"{p:.0%}" for p in values)
            )
        details = "\n\n".join(f"### {m} forecast {p:.0%}\n{t}" for m, p, t in answers)
        summary = (
            f"Ensemble of {len(answers)} models: "
            + ", ".join(f"{p:.0%}" for p in values)
            + f" -> consensus {consensus:.1%}"
        )
        logger.info(f"{question.page_url}: {summary}")
        return ReasonedPrediction(prediction_value=consensus, reasoning=f"{summary}\n\n{details}")

    async def _structure(self, text: str, output_type: Any, **kwargs) -> Any:
        """
        structure_output with the parser model. A parser on the Anthropic API
        (the Claude-only runs) that the API refuses for credit raises
        CreditExhausted, which the callers answer by reading the answer with
        code, and once this process was refused (anthropic_credit.py) it is
        not asked at all: it could only fail, after the library's retries.
        When a parser on OpenAI fails, PARSER_FALLBACK (Claude, same key) is
        asked once: on 2026-12-19 the OpenAI account behind the key had no
        credit for three hours, and question 47044 closed unanswered although
        the agent had answered it on every try.
        """
        parser = self.get_llm("parser", "llm")
        on_anthropic = str(getattr(parser, "model", "")).startswith("anthropic/")
        if on_anthropic and anthropic_credit.latched() is not None:
            raise anthropic_credit.CreditExhausted(f"parser not asked: {anthropic_credit.latched()}")
        try:
            return await structure_output(
                text, output_type, model=parser,
                num_validation_samples=self._structure_output_validation_samples, **kwargs,
            )
        except Exception as exc:
            if on_anthropic and anthropic_credit.refused(exc):
                anthropic_credit.latch(exc)
                raise anthropic_credit.CreditExhausted(f"{type(exc).__name__}: {exc}") from exc
            if not str(getattr(parser, "model", "")).startswith("openrouter/openai/"):
                raise
            logger.warning(f"Parser model failed ({type(exc).__name__}); asking {PARSER_FALLBACK}")
            return await structure_output(
                text, output_type, model=GeneralLlm(model=PARSER_FALLBACK, temperature=None, timeout=60, allowed_tries=2),
                num_validation_samples=1, **kwargs,
            )

    async def _parse_binary(self, reasoning: str) -> float:
        try:
            parsed: BinaryPrediction = await self._structure(reasoning, BinaryPrediction)
        except Exception as exc:  # noqa: BLE001 - whatever stopped the parser, the answer is still there
            # The final "Probability: ZZ%" line the prompt asks for is read
            # with code instead.
            value = _read_probability(reasoning)
            if value is None:
                raise
            logger.warning(f"The parser model failed ({type(exc).__name__}); read the probability line with code")
        else:
            value = parsed.prediction_in_decimal

        # An exact 50% is almost never a reasoned conclusion; it usually means
        # the parser failed or the model refused to answer. It cannot be fixed
        # without inventing a number, so it is flagged loudly in the log.
        if value == 0.5:
            logger.warning(
                "FORECAST OF EXACTLY 50%. Check whether the parser read the text "
                "or the model refused to answer. Reasoning excerpt: "
                f"{reasoning[:200]!r}"
            )

        # Metaculus rejects 0% and 100%. Calibration is applied later.
        return max(0.01, min(0.99, value))

    # ------------------------------------------------------------------
    # MULTIPLE CHOICE
    # ------------------------------------------------------------------

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        # One template line per option with its exact name. The old
        # "Option_A: Probability_A" template made models answer with letters,
        # and the parser then mapped 6 of 80 replayed answers onto a different
        # order than the code reading of the same letters.
        option_lines = ("\n" + " " * 12).join(f"{name}: NN%" for name in question.options)
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            The last thing you write is your final probabilities, one line per
            option, with each option's exact name and a percentage:
            {option_lines}
            """
        )
        prompt = with_v3(prompt, question.id_of_post, _V3_COUNTS, _V3_RECORDS)
        prompt = with_resolution_check(prompt)
        prompt = with_card(prompt, question.question_text)

        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation
            of "Option" which you should remove if not part of the option names I
            just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please
            do not skip options with 0% but rather make it an entry in your final
            list with 0% probability.
            """
        )
        async def parse(text: str) -> PredictedOptionList | None:
            try:
                parsed: PredictedOptionList = await self._structure(
                    text, PredictedOptionList, additional_instructions=parsing_instructions,
                )
                aligned = _align_options(parsed, question.options)
            except Exception as exc:  # noqa: BLE001 - try the code reader below
                aligned, error = None, exc
            else:
                error = None
            if aligned is None:
                fallback = _parse_option_lines(text, question.options)
                if fallback is not None:
                    logger.warning(f"Parser model failed on {question.page_url}; read the option lines with code")
                    return fallback
                if error is not None:
                    raise error
            return aligned

        answers = await self._ask_models(question, prompt, parse, research)
        if len(answers) == 1:
            _, predicted, text = answers[0]
            logger.info(f"Forecast {question.page_url}: {predicted}")
            return ReasonedPrediction(prediction_value=predicted, reasoning=text)

        # The library's own rule for combining samples: mean probability per option.
        combined = await super()._aggregate_predictions([p for _, p, _ in answers], question)

        def fmt(options: PredictedOptionList) -> str:
            return ", ".join(f"{o.option_name} {o.probability:.0%}" for o in options.predicted_options)

        details = "\n\n".join(f"### {m} forecast: {fmt(p)}\n{t}" for m, p, t in answers)
        summary = f"Ensemble of {len(answers)} models, averaged per option: {fmt(combined)}"
        logger.info(f"{question.page_url}: {summary}")
        return ReasonedPrediction(prediction_value=combined, reasoning=f"{summary}\n\n{details}")

    # ------------------------------------------------------------------
    # NUMERIC AND DISCRETE
    # ------------------------------------------------------------------

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_msg, lower_msg = self._bound_messages(question)
        band = numeric_band_arm(question.id_of_post) == "band"
        # The old arm keeps its blank line after item (f); item (g) follows (f) directly.
        width_lines = _NUMERIC_WIDTH_BAND.strip() if band else "\n" + " " * 12 + _NUMERIC_WIDTH_OLD.strip()

        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_msg}
            {upper_msg}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units
              (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and
              then increase from there. The value for percentile 10 should always
              be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.
            {width_lines}

            If the outcome is a running total that can only rise (a cumulative
            count or sum to date) and you found its latest official figure,
            write that figure on its own line before your final answer, as
            "Floor: XX", in the same units as your percentiles.

            The last thing you write is your final answer as:
            "
            Percentile 1: XX (lowest number value)
            Percentile 5: XX
            Percentile 10: XX
            Percentile 20: XX
            Percentile 30: XX
            Percentile 40: XX
            Percentile 50: XX
            Percentile 60: XX
            Percentile 70: XX
            Percentile 80: XX
            Percentile 90: XX
            Percentile 95: XX
            Percentile 99: XX (highest number value)
            "
            """
        )
        prompt = with_v3(prompt, question.id_of_post, _V3_PARTS, _V3_RECORDS)
        prompt = with_resolution_check(prompt)
        prompt = with_card(prompt, question.question_text)
        # 13 percentiles instead of 6 since 2026-10-09: on the MiniBench round 1
        # replay (numeric_rules_replay.py) the pair scored +3.32 per question
        # (90% CI +0.46 to +6.36), expected nearer 0 to 2 after checks for
        # selection and noise; explicit tails matter most with PCHIP and the
        # 15% widening. Re-measure on round 2 and revert if it does not hold.

        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a
            numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            - When parsing the text, please make sure to give the values (the ones
              assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim
              after the numbers you parse.
            - As an example, someone else guessed that the answer will be between
              {question.lower_bound} {question.unit_of_measure} and
              {question.upper_bound} {question.unit_of_measure}, so the numbers
              parsed from an answer like this would be verbatim
              "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you
              should parse it in the right units. For instance if the answer gives
              numbers as $500,000,000 and units are "B $" then you should parse the
              answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is
              given) please don't return a parsed output, but rather indicate that
              the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        low, high = question.lower_bound, question.upper_bound
        # Counts asked on a continuous axis get a CDF in steps at the
        # integers (numeric_cdf.is_count_question). On the 3 such questions
        # of MiniBench rounds 1 and 2 (people charged, measles cases,
        # screwworm cases) it scored +35 to +50 points each against the
        # smooth CDF, scored with Metaculus's own bucket rule. NUMERIC_STEPS=0
        # turns it off.
        counts = os.getenv("NUMERIC_STEPS", "1").strip() != "0" and is_count_question(question)
        if counts:
            logger.info(f"{question.page_url}: count question, CDF in integer steps")

        def in_range(value: float) -> bool:
            return low is None or high is None or low - (high - low) <= value <= high + (high - low)

        async def parse(text: str) -> NumericDistribution:
            # The final block read by code first (_parse_percentile_lines): on
            # 662 recorded replay answers it matched the parser model on 649,
            # kept a 1st percentile the model dropped on one, and read 12
            # whose parse had failed. A block outside the question's range is
            # left to the parser model, which converts units ("$500,000,000"
            # for a question in billions).
            percentiles = _parse_percentile_lines(text)
            if percentiles is None or not in_range(percentiles[len(percentiles) // 2].value):
                percentiles = await self._structure(text, list[Percentile], additional_instructions=parsing_instructions)
            floor = _usable_floor(_read_floor(text), percentiles)
            if floor is not None:
                logger.info(f"{question.page_url}: floor {_fmt_num(floor)} stated; no mass below it")
            distribution = SmoothDistribution.build(
                percentiles, question, method=self._cdf_method, widen=self._cdf_widen, integer=counts, floor=floor,
            )
            # Guard: a median far outside the question's range usually means a
            # unit or power-of-ten slip in the answer or the parse.
            median = _quantile(distribution, 0.5)
            if not in_range(median):
                logger.warning(
                    f"Numeric median {_fmt_num(median)} is far outside the range "
                    f"[{_fmt_num(low)}, {_fmt_num(high)}] on {question.page_url}; check units"
                )
            return distribution

        implied = asyncio.create_task(self._record_implied_vol(question))
        try:
            answers = await self._ask_models(question, prompt, parse, research)
        except RuntimeError as exc:
            if str(exc) != ALL_MODELS_FAILED:
                raise
            alone = await self._market_baseline_alone(question)
            if alone is None:
                raise
            return alone
        finally:
            # Never raises (_record_implied_vol), so it holds no failure back.
            await implied
        if len(answers) == 1:
            _, prediction, text = answers[0]
            prediction, note = await self._blend_market_baseline(question, prediction)
            logger.info(f"Forecast {question.page_url}: {prediction.declared_percentiles}")
            return ReasonedPrediction(prediction_value=prediction, reasoning=note + text)

        # The library's own rule for combining samples: the pointwise median of
        # the CDFs, which for two models is their average.
        combined = await super()._aggregate_predictions([p for _, p, _ in answers], question)
        if self._numeric_pool_passes == 1:
            # Handed on as it is by the library's aggregation of the samples,
            # so only the pass at publishing standardizes it again.
            combined = PooledDistribution.of(combined)
        combined, note = await self._blend_market_baseline(question, combined)

        def fmt(dist: NumericDistribution) -> str:
            return " | ".join(
                f"P{round(p.percentile * 100)} {_fmt_num(p.value)}" for p in dist.declared_percentiles
            )

        # The two runs of the agent alone (AGENT_TWICE): the line saying what
        # was published leads the comment, as on the one-run path.
        lead = ""
        if answers[0][2].startswith("Published:"):
            lead, _, rest = answers[0][2].partition("\n\n")
            answers = [(answers[0][0], answers[0][1], rest), *answers[1:]]
            lead += "\n\n"
        details = "\n\n".join(f"### {m} forecast: {fmt(p)}\n{t}" for m, p, t in answers)
        summary = lead + f"Ensemble of {len(answers)} models, CDFs combined: " + " | ".join(
            f"P{round(q * 100)} {_fmt_num(_quantile(combined, q))}" for q in (0.1, 0.5, 0.9)
        )
        logger.info(f"{question.page_url}: {summary}")
        return ReasonedPrediction(prediction_value=combined, reasoning=f"{note}{summary}\n\n{details}")

    async def _research_and_make_predictions(self, question: MetaculusQuestion):
        """
        The library's research then forecast, except on the questions main.py
        put in `baseline_only` (Market Pulse, main._due_reason): there the
        statistical baseline alone is published, with no research and no
        model, so it spends no credit. "insurance" marks a question whose
        forecast predates the latest market close: only the forecast standing
        at the spot time scores, and the baseline on the latest close beats a
        stale one should the final refresh with the models fail or not run.
        "open_baseline" marks a question's first forecast, which never scores
        once the final refresh runs. When the baseline is not usable, an
        insurance publishes nothing (the standing forecast stays) and an
        opening goes to the models as before.
        """
        reason = getattr(self, "baseline_only", {}).get(question.id_of_question)
        if reason:
            prediction = None
            if isinstance(question, NumericQuestion):  # discrete questions included
                prediction = await self._market_baseline_alone(question, reason=reason)
            if prediction is not None:
                note = "No research and no model: the statistical baseline from market data alone."
                return ResearchWithPredictions(
                    research_report=note,
                    summary_report=note,
                    errors=[],
                    predictions=[prediction] * max(1, getattr(self, "predictions_per_research_report", 1)),
                )
            if reason != "open_baseline":
                raise RuntimeError(f"market baseline not usable for the {reason} forecast; the standing forecast stays")
            logger.warning(f"{question.page_url}: opening baseline not usable; the models forecast it")
        return await super()._research_and_make_predictions(question)

    # The comment's first line for each way the baseline is published alone.
    _BASELINE_ALONE_NOTES = {
        "fallback": "Published as the statistical baseline from market data alone: no model answered.",
        "insurance": (
            "Published as the statistical baseline from market data alone, refreshed after the latest market"
            " close with no model asked: only the forecast standing at the spot time scores, and this keeps it"
            " on the latest close should the final refresh with the models fail."
        ),
        "open_baseline": (
            "Opening forecast: the statistical baseline from market data alone, with no model asked. Only the"
            " forecast standing at the spot time scores; the models are asked in the final hours before it."
        ),
    }

    async def _market_baseline_alone(self, question: NumericQuestion, reason: str = "fallback") -> ReasonedPrediction | None:
        """
        The statistical baseline alone; None when the question has no
        baseline or it is not usable. The baseline needs no model. Reasons:
        "fallback", a market-series question on which every model failed (the
        failure then stands when this returns None); "insurance" and
        "open_baseline", published without asking any model
        (_research_and_make_predictions). On 2026-11-08 the Anthropic credit
        was gone, the last refresh before Market Pulse's Nov 9 - Nov 20
        window failed on every question, and the forecasts of 11-02 stood at
        the spot time. Recomputed with closes through 11-06, the baseline
        alone would have scored 68 to 91 points more on the four worst of the
        seven (Nvidia twice, gold, VIX) and 3 to 7 less on the other three.
        MARKET_BASELINE_ALONE=0 turns the fallback off; MARKET_BASELINE_WEIGHT=0
        turns every use off.
        """
        if _env_float("MARKET_BASELINE_WEIGHT", 0.8) <= 0:
            return None
        if reason == "fallback" and (os.getenv("MARKET_BASELINE_ALONE") or "1").strip() == "0":
            return None
        try:
            baseline = await asyncio.to_thread(market_baseline_of, question)
            if baseline is None:
                return None
            distribution = SmoothDistribution.build(
                [Percentile(percentile=p / 100, value=v) for p, v in baseline.percentiles.items()],
                question, method=self._cdf_method, widen=1.0, pull_far_tails=True,
            )
        except Exception as exc:  # noqa: BLE001 - the models' failure stands
            logger.warning(f"Market baseline alone not usable for {question.page_url}: {type(exc).__name__}: "
                           f"{str(exc)[:200]}")
            return None
        if reason == "fallback":
            logger.warning(f"{question.page_url}: every model failed; publishing the market baseline alone")
        else:
            logger.info(f"{question.page_url}: publishing the market baseline alone ({reason}, no model asked)")
        note = self._BASELINE_ALONE_NOTES.get(reason, self._BASELINE_ALONE_NOTES["fallback"])
        return ReasonedPrediction(prediction_value=distribution, reasoning=f"{note}\n\n{baseline.render()}")

    async def _record_implied_vol(self, question: NumericQuestion) -> None:
        """
        On the close of one stock, ETF or index (variants.stock_symbol), the
        at-the-money implied volatility of the first Yahoo option expiry on
        or after the target day, recorded as role "data" for the shadow
        variant implied_vol_width (implied_vol.py). Changes nothing that is
        published; never raises; IMPLIED_VOL=0 turns it off.
        """
        if os.getenv("IMPLIED_VOL", "1").strip() == "0":
            return
        done = self.__dict__.setdefault("_implied_vol_done", set())
        if question.id_of_post in done:
            return
        done.add(question.id_of_post)
        try:
            record = await asyncio.wait_for(
                asyncio.to_thread(implied_vol.for_question, question.question_text,
                                  getattr(question, "scheduled_resolution_time", None)),
                timeout=implied_vol.BUDGET_S + 5,
            )
        except Exception as exc:  # noqa: BLE001 - a shadow's data; the forecast goes on
            logger.info(f"Implied volatility skipped on {question.page_url}: {type(exc).__name__}")
            return
        if record:
            _record(question, implied_vol.MODEL, "data", record["iv"], record)

    async def _blend_market_baseline(
        self, question: NumericQuestion, forecast: NumericDistribution
    ) -> tuple[NumericDistribution, str]:
        """
        On market-series questions (market_baseline.py), publishes a mixture of
        the members' CDF and the statistical baseline's CDF, with the
        baseline's share set by MARKET_BASELINE_WEIGHT (default 0.8, 0 = off).
        On 96 resolved Market Pulse questions (market_backtest.py), Claude
        Sonnet 5 scored 4.2 points per question below the baseline alone with
        only the latest prices and 1.6 below with the baseline in its research;
        mixtures with 80% to 90% baseline tied the baseline alone. The 20% left
        to the models is room for scheduled events, which that test lacked.
        Returns the distribution to publish and a line for the comment.
        """
        weight = _env_float("MARKET_BASELINE_WEIGHT", 0.8)
        if weight <= 0:
            return forecast, ""
        try:
            baseline = await asyncio.to_thread(market_baseline_of, question)
        except Exception as exc:  # noqa: BLE001 - the members' forecast stands
            logger.warning(f"Market baseline failed for {question.page_url}: {type(exc).__name__}: {exc}")
            return forecast, ""
        if baseline is None:
            return forecast, ""
        weight = min(1.0, weight)
        try:
            base = SmoothDistribution.build(
                [Percentile(percentile=p / 100, value=v) for p, v in baseline.percentiles.items()],
                question, method=self._cdf_method, widen=1.0, pull_far_tails=True,
            )
        except Exception as exc:  # noqa: BLE001 - the members' forecast stands
            # The library refuses a baseline far outside the question's bounds.
            # On 2026-11-30 a -14% and +31% day pair in the NVDA series blew up
            # the volatility of the return gap and both Nvidia questions failed
            # on every run until this caught it. Since 2026-12-05 the baseline's
            # build pulls such far tails in (pull_far_tails), so only a
            # baseline with nothing near the bounds still lands here.
            logger.warning(f"Market baseline not usable for {question.page_url}: {type(exc).__name__}: "
                           f"{str(exc)[:200]}")
            return forecast, ""
        grid = base.get_cdf()
        xs = np.array([p.value for p in grid])
        mixed = (1 - weight) * np.array([p.percentile for p in forecast.get_cdf()]) + weight * np.array(
            [p.percentile for p in grid]
        )
        # Back to percentiles on a fine grid, rebuilt with the same smooth CDF.
        levels = [0.01, 0.025, 0.05] + [round(0.1 * k, 2) for k in range(1, 10)] + [0.95, 0.975, 0.99]
        points = []
        for level in levels:
            value = float(np.interp(level, mixed, xs))
            if points and value <= points[-1].value:
                continue
            points.append(Percentile(percentile=level, value=value))
        blended = SmoothDistribution.build(points, question, method=self._cdf_method, widen=1.0)
        note = (
            f"Published as a mixture: {round(100 * weight)}% statistical baseline from market data,"
            f" {round(100 * (1 - weight))}% the models' forecast.\n\n"
        )
        logger.info(f"Market baseline blended at {weight:.0%} on {question.page_url}")
        return blended, note

    def _bound_messages(self, question: NumericQuestion) -> tuple[str, str]:
        upper = (
            question.nominal_upper_bound
            if question.nominal_upper_bound is not None
            else question.upper_bound
        )
        lower = (
            question.nominal_lower_bound
            if question.nominal_lower_bound is not None
            else question.lower_bound
        )
        unit = question.unit_of_measure

        upper_msg = (
            f"The question creator thinks the number is likely not higher than {upper} {unit}."
            if question.open_upper_bound
            else f"The outcome can not be higher than {upper} {unit}."
        )
        lower_msg = (
            f"The question creator thinks the number is likely not lower than {lower} {unit}."
            if question.open_lower_bound
            else f"The outcome can not be lower than {lower} {unit}."
        )
        return upper_msg, lower_msg

    # ------------------------------------------------------------------
    # AGGREGATION AND CALIBRATION
    # ------------------------------------------------------------------

    async def _aggregate_predictions(self, predictions, question):
        """
        Aggregates with the parent class logic, then applies Platt scaling to
        binary forecasts. Calibration comes after aggregation so it corrects
        the final number rather than distorting the spread between samples.
        """
        aggregate = await super()._aggregate_predictions(predictions, question)

        if isinstance(aggregate, float):
            # Always through apply_platt: with A=1, B=0 it still clips to the
            # 2% to 98% publish band (calibration.PUBLISH_FLOOR).
            calibrated = apply_platt(aggregate, self._cal_a, self._cal_b)
            if calibrated != aggregate:
                logger.info(f"Calibration: {aggregate:.4f} -> {calibrated:.4f}")
            aggregate = calibrated

        # Guard: under log scoring one confident miss erases about eleven
        # confident hits, so extreme published forecasts are flagged for review.
        if isinstance(aggregate, float) and (aggregate <= 0.02 or aggregate >= 0.98):
            logger.warning(f"Extreme forecast {aggregate:.1%} on {question.page_url}; review the reasoning")

        return aggregate
