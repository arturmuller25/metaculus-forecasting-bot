"""
Command-line entry point.

    uv run python main.py --mode test                  # bot testing area, dry run
    uv run python main.py --mode tournament            # seasonal tournament + MiniBench, dry run
    uv run python main.py --mode tournament --publish  # submit forecasts

Without --publish the bot runs the full pipeline and saves reports to logs/,
but submits nothing. The tournament rules forbid changing the bot after seeing
its forecast on an open or upcoming tournament question: rehearse changes in
the testing area or on closed questions.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time

# When this process started. The Claude Code forecasters end their calls
# RUN_DEADLINE_S seconds after it (see _claude_code).
_STARTED = time.time()

import dotenv

# The Windows console defaults to cp1252, and question texts contain
# characters such as "≥" that make the logger crash mid-run. Force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

dotenv.load_dotenv()

from forecasting_tools import GeneralLlm, MetaculusClient, MonetaryCostManager

import anthropic_credit
from bot import ForecasterBot

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Two setups, chosen by the keys present in .env:
#
# 1. OpenRouter (how tournament credits are delivered): openrouter/ prefix.
#    The :online suffix turns on web search inside OpenRouter.
#
# 2. Metaculus token only: metaculus/ prefix. The library routes these calls
#    to the Metaculus LLM proxy, authenticated with METACULUS_TOKEN. Useful
#    for testing the pipeline.

_HAS_OPENROUTER = bool(os.getenv("OPENROUTER_API_KEY"))

if _HAS_OPENROUTER:
    # GPT-5.x as the final forecaster is the strongest signal repeated across
    # the last two tournament seasons (r=+0.42 in Metaculus's analysis).
    # GPT-5.6 Sol and Claude Sonnet 5 replaced gpt-5.4 and claude-sonnet-4.6
    # on 2026-09-22: newer, and cheaper per token. GPT-6.1 Sol replaced
    # GPT-5.6 Sol as forecaster on 2026-10-07: in a replay of MiniBench round
    # 1 (forecast_replay.py, two runs) it tied on binaries and did better on
    # numerics (+2.8 points per question, 90% CI +0.05 to +5.7) at the same
    # price. GPT-5.6 Sol still does the research, and runs as a shadow
    # forecaster (SHADOW_MODELS) to catch a regression. Claude Sonnet 5.5
    # replaced Sonnet 5 on 2026-10-19: in a replay of MiniBench round 2 with
    # Claude on the Anthropic API (where it reasons; through OpenRouter it
    # returned no reasoning tokens in round 1), the pair with Sonnet 5.5 beat
    # the pair with Sonnet 5 by 3.1 points per question (90% CI +0.6 to +5.7,
    # 57 questions, two runs), at the same price; Sonnet 5 was the weakest
    # model alone, and the weaker member live in round 2.
    _FORECAST = "openrouter/openai/gpt-6.1-sol"
    _RESEARCH = "openrouter/openai/gpt-5.6-sol:online"
    # Replaced gpt-4o-mini on 2026-12-30 (OpenAI turns it off on 2027-01-14):
    # against the code reading of 106 recorded answers of the three types it
    # was exact on all, gpt-4o-mini on 103.
    _PARSER = "openrouter/openai/gpt-6-luna"
    # No Google model: this key has no usable Gemini quota (checked
    # 2026-09-18: zero quota for gemini-3.1-pro, 20 requests/min for
    # gemini-3.8-flash, which also returns only reasoning tokens, and the
    # Vertex route is blocked by the key).
    #
    # Ensemble members have no :online suffix. Source diversity comes from the
    # research providers; with a web search per member, one question cost
    # $4.38 (measured 2026-09-22) and the members repeated the same engines.
    _ENSEMBLE = [
        "openrouter/openai/gpt-6.1-sol",
        "openrouter/anthropic/claude-sonnet-5.5",
    ]
else:
    _FORECAST = "metaculus/claude-sonnet-4-5"
    _RESEARCH = "metaculus/gpt-4o-search-preview"
    _PARSER = "metaculus/gpt-4o-mini"
    # The Metaculus proxy only routes Anthropic and OpenAI models.
    _ENSEMBLE = [
        "metaculus/claude-sonnet-4-5",
        "metaculus/gpt-4o",
    ]

FORECAST_MODEL = os.getenv("FORECAST_MODEL", _FORECAST)
# An empty RESEARCH_MODEL (an unset repository variable) keeps the default;
# "none" leaves the primary web research out (build_bot).
RESEARCH_MODEL = (os.getenv("RESEARCH_MODEL") or "").strip() or _RESEARCH
PARSER_MODEL = os.getenv("PARSER_MODEL", _PARSER)


def _parser_temperature(model: str) -> float | None:
    """0.0 for the older parsers; the current models take no temperature."""
    return 0.0 if any(name in model for name in ("gpt-4", "haiku-4")) else None


# Cost cap per run, in USD; the run aborts when it is exceeded. Web search
# from :online models is not tracked by the library.
MAX_COST_PER_RUN = float(os.getenv("MAX_COST_PER_RUN", "5.00"))

# Reasoning effort for the forecasting models. "high" is the best-supported
# finding in Metaculus's bot analyses: it beat "low" in 8 of 8 pairs
# (p=0.004). The parser takes no reasoning parameter.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "high").strip()
# Research uses low effort. Measured 2026-09-22 with research_settings_check.py
# on 3 questions (gpt-5.4): low, medium and high cost $0.30, $0.49 and $0.59
# per call in tokens, and higher effort did not return richer research.
RESEARCH_REASONING = os.getenv("RESEARCH_REASONING", "low").strip()
# Model that writes the evidence packet when EVIDENCE_PACKET=1.
PACKET_MODEL = "openrouter/openai/gpt-5.6-sol"


def _thinker(model: str, temperature: float, timeout: int, effort: str | None = None) -> GeneralLlm:
    """GeneralLlm with a reasoning effort, for reasoning models."""
    effort = REASONING_EFFORT if effort is None else effort
    kwargs = dict(model=model, temperature=temperature, timeout=timeout, allowed_tries=2)
    if effort in ("low", "medium", "high"):
        kwargs["reasoning_effort"] = effort
    return GeneralLlm(**kwargs)

class _DirectFirst:
    """
    A Claude ensemble member called through the Anthropic API first
    (ANTHROPIC_API_KEY, the bot maker's own API credit), and through
    OpenRouter when the direct call fails or that credit runs out. Both routes
    reason the same at the same effort (measured with claude_direct_replay.py
    on 56 questions). It keeps the OpenRouter name, so records and comments
    stay comparable over time.

    The Claude-only runs (ANTHROPIC_FALLBACK=0) never call OpenRouter, so
    there a failed direct call made the member fail, and with the credit gone
    (2026-11-04 to 11-19) Market Pulse had no forecast at all. There, when the
    API refuses the call for credit (anthropic_credit.py), the same model on
    the Claude Code CLI answers instead, on the bot maker's Claude
    subscription (_member_stand_in), and the answer names it (_Answered).
    After the first refusal of the process the direct call is not made again.
    CLAUDE_ONLY_FALLBACK=0 keeps the member failing.
    """

    def __init__(self, openrouter_model: str, temperature: float, timeout: int) -> None:
        self.model = openrouter_model
        provider, _, name = openrouter_model.removeprefix("openrouter/").partition("/")
        # OpenRouter writes versions with a dot (claude-opus-5.5), the
        # Anthropic API with a hyphen (claude-opus-5-5).
        self._direct = _thinker(f"{provider}/{name.replace('.', '-')}", temperature, timeout)
        self._backup = _thinker(openrouter_model, temperature, timeout)
        # Built only in the Claude-only runs: elsewhere OpenRouter answers.
        self._stand_in = (_member_stand_in(name.replace(".", "-"))
                          if os.getenv("ANTHROPIC_FALLBACK", "").strip() == "0" else None)

    async def invoke(self, prompt: str) -> str:
        if self._stand_in is not None and anthropic_credit.latched() is not None:
            return await self._stand_in.invoke(prompt)
        try:
            return await self._direct.invoke(prompt)
        except Exception as exc:
            # ANTHROPIC_FALLBACK=0 (the Claude-only runs) keeps every call off
            # the OpenRouter key: the member fails instead, unless the API
            # refused it for credit and Claude Code can answer.
            if os.getenv("ANTHROPIC_FALLBACK", "").strip() == "0":
                if self._stand_in is None or not anthropic_credit.refused(exc):
                    raise
                _refused_for_credit(exc, self.model, self._stand_in.spec)
                return await self._stand_in.invoke(prompt)
            logger.warning(f"Direct Anthropic call for {self.model} failed ({type(exc).__name__}); using OpenRouter")
            return await self._backup.invoke(prompt)


def _member(model: str):
    """An ensemble member: Claude models go direct first when an Anthropic key is set (DIRECT_ANTHROPIC=0 turns it off)."""
    direct = bool(os.getenv("ANTHROPIC_API_KEY", "").strip()) and os.getenv("DIRECT_ANTHROPIC", "").strip() != "0"
    if direct and model.startswith("openrouter/anthropic/"):
        return _DirectFirst(model, 0.3, 120)
    return _thinker(model, 0.3, 120)


# Seconds after the start of this process by which every Claude Code call has
# ended (RUN_DEADLINE_S overrides it; 0 means no deadline). The workflow
# kills the main call of each iteration at 1500 seconds (`timeout 1500` in
# forecast.yml): 1320 leaves 180 for the closing lines, so the kill finds no
# CLI process running.
RUN_DEADLINE_S = 1320


def _claude_code(specs: list[str], what: str) -> list:
    """
    A forecaster on the Claude Code CLI for each spec ("claudecode/<model>@<effort>"
    reads the forecast prompt, "claudecode-agent/<model>@<effort>" also
    searches and reads pages): cc_forecaster.py, paid by the bot maker's
    Claude subscription instead of an API key. The module is imported only
    when a spec asks for it. Without the CLI or its credential, or on any
    error here, the list is empty and one log line says why: these
    forecasters must never stop a run.
    """
    try:
        import cc_forecaster

        ok, reason = cc_forecaster.available()
        if ok:
            seconds = float((os.getenv("RUN_DEADLINE_S") or "").strip() or RUN_DEADLINE_S)
            cc_forecaster.set_deadline(_STARTED + seconds if seconds > 0 else None)
            return [cc_forecaster.ClaudeCodeForecaster.from_spec(spec) for spec in specs]
    except Exception as exc:  # noqa: BLE001
        reason = f"{type(exc).__name__}: {exc}"
    logger.warning(f"Claude Code {what} skipped: {reason}")
    return []


# Seconds a Claude Code member has for a question, the wait for a free CLI
# slot and the repair call included, before its fallback model is asked
# (CC_MEMBER_TIME_LIMIT overrides it). A member answers before the forecast
# is published, so this is far below the shadows' limits. On 92 replayed
# questions no call at effort high passed 92 seconds (Fable 5.2: median 18;
# Opus 5.5 at most 30, Sonnet 5.5 at most 20), while Sonnet 5.5 at effort max
# passed 230 seconds on 22 of them.
CC_MEMBER_TIME_LIMIT = 240


class _Answered(str):
    """An answer that also names the forecaster that wrote it (`answered_by`), for a member with a fallback."""

    answered_by: str

    def __new__(cls, text: str, answered_by: str) -> "_Answered":
        answer = super().__new__(cls, text)
        answer.answered_by = answered_by
        return answer


class _ClaudeCodeFirst:
    """
    An ensemble member on the Claude Code CLI (cc_forecaster.py, the bot
    maker's Claude subscription) with a fallback model that answers in the
    same call whenever Claude Code does not: the usage limit, the run's
    deadline, this member's time limit, an error, or a reply without the
    answer block. After `limit` seconds the CLI call is stopped and the
    fallback is asked; the CLI call's own limit ends 10 seconds earlier (the
    margin cc_forecaster.py keeps before a deadline), so it is stopped and
    logged as a timeout before that. The answer names which of the two wrote
    it (_Answered), and bot._ask_models records and pools it under that name.
    """

    def __init__(self, forecaster, fallback: str, backup, limit: float) -> None:
        self.model = forecaster.model
        self.fallback = fallback
        self._cc, self._backup, self._limit = forecaster, backup, limit
        forecaster.time_limit_s = max(1, int(limit - 10))

    async def invoke(self, prompt: str) -> str:
        try:
            return _Answered(await asyncio.wait_for(self._cc.invoke(prompt), self._limit), self.model)
        except Exception as exc:  # noqa: BLE001 - whatever stopped Claude Code, the fallback answers
            reason = str(exc) or f"no answer in {self._limit:.0f}s"
            logger.warning(f"{self.model} did not answer ({type(exc).__name__}: {reason}); {self.fallback} answers in its place")
        return _Answered(await self._backup.invoke(prompt), self.fallback)


def _claude_code_member(spec: str, members: list[str]):
    """
    The member for an ENSEMBLE_MODELS entry
    "claudecode/<model>@<effort>|<fallback model>": Claude Code first, the
    fallback when it does not answer (_ClaudeCodeFirst). Without the CLI or
    its credential the fallback takes the seat under its own name, with one
    log line. An entry that could not run as written raises ValueError (_seat
    turns it into a warning): one without a fallback, the agent form, a
    Claude Code member or a fallback named twice in the list, or a fallback
    that is RESERVE_MODEL.
    """
    primary, _, fallback = (part.strip() for part in spec.partition("|"))
    if not primary.startswith("claudecode/") or not fallback or "|" in fallback or fallback.startswith("claudecode"):
        raise ValueError(
            f"ENSEMBLE_MODELS: {spec!r} is not a Claude Code member. Write it as "
            '"claudecode/<model>@<effort>|<fallback model>": the fallback, a model on an API, answers whenever '
            "Claude Code does not. The agent form (claudecode-agent/) goes in AGENT_MEMBER_SPEC."
        )
    named = [part.strip() for member in members for part in member.split("|")]
    if named.count(primary) > 1:
        raise ValueError(f"ENSEMBLE_MODELS: {primary} is named twice: the pool and the records would hold two of "
                         "its answers under one name.")
    if named.count(fallback) > 1 or fallback == os.getenv("RESERVE_MODEL", "").strip():
        raise ValueError(
            f"ENSEMBLE_MODELS: the fallback {fallback!r} of {primary} is "
            f"{'named twice' if named.count(fallback) > 1 else 'also RESERVE_MODEL'}. When Claude Code does not "
            "answer, the pool and the records would hold two answers under one name."
        )
    backup, limit = _member(fallback), None
    what = f"member {primary} (its fallback {fallback} takes the seat)"
    try:
        limit = float((os.getenv("CC_MEMBER_TIME_LIMIT") or "").strip() or CC_MEMBER_TIME_LIMIT)
        if not 0 < limit < 86400:  # also nan and inf, which int() cannot take
            raise ValueError(f"CC_MEMBER_TIME_LIMIT is not a number of seconds: {limit}")
    except ValueError as exc:
        limit = None
        logger.warning(f"Claude Code {what} skipped: ValueError: {exc}")
    forecaster = next(iter(_claude_code([primary], what)), None) if limit is not None else None
    if forecaster is None:
        return backup
    logger.info(f"Claude Code member {forecaster.model}: {limit:.0f} s per question, then {fallback} answers in its place")
    return _ClaudeCodeFirst(forecaster, fallback, backup, limit)


def _seat(entry: str, members: list[str], seated: set[str]):
    """
    The ensemble member for one ENSEMBLE_MODELS entry, or None. A Claude Code
    entry that cannot run as written (_claude_code_member) never stops the
    run: one warning, and its fallback model takes the seat alone. No one
    takes it when the fallback is unusable, sits already as another entry or
    as the fallback of an earlier one (`seated`), or is RESERVE_MODEL, which
    keeps its own role: each model answers once per question.
    """
    if not entry.startswith(("claudecode/", "claudecode-agent/")):
        return _member(entry)
    try:
        return _claude_code_member(entry, members)
    except Exception as exc:  # noqa: BLE001 - a configuration mistake must not stop the forecasts
        fallback = entry.partition("|")[2].strip()
        usable = (bool(fallback) and "|" not in fallback and not fallback.startswith("claudecode")
                  and fallback not in members and fallback not in seated
                  and fallback != os.getenv("RESERVE_MODEL", "").strip())
        logger.warning(f"{exc} This run seats {fallback if usable else 'no one'} in its place.")
        if not usable:
            return None
        seated.add(fallback)
        return _member(fallback)


# ---------------------------------------------------------------------------
# Claude Code behind the Anthropic API, for the seats that need its credit
# ---------------------------------------------------------------------------

# Seconds the agent on Claude Code has for a question when it stands in for
# the agent on the API (AGENT_FALLBACK_TIME_LIMIT overrides it), the wait for
# a free CLI slot and the repair call included; the CLI call itself ends 10
# seconds earlier. Seven agent calls through the CLI took 43 to 164 seconds
# at xhigh on 2026-11-15 (cc_forecaster.py), up to three at once.
AGENT_FALLBACK_TIME_LIMIT = 420

# The Fall 2026 FutureEval tournament, whose questions AGENT_MEMBER_SPEC_FALL
# gives an agent of their own (_SeatByTournament).
FALL_PROJECT_ID = 33121


def _seconds(name: str, default: float, what: str) -> float | None:
    """A time limit from the variable `name` (empty: `default`); None, with a warning, when it is not a number of seconds below a day."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = float(raw or default)
    except ValueError:
        value = float("nan")
    if not 0 < value < 86400:  # also nan and inf, which int() cannot take
        logger.warning(f"{what}: {name} is not a number of seconds below a day: {raw!r}")
        return None
    return value


def _refused_for_credit(exc: BaseException, who: str, spec: str) -> None:
    """
    Records the API's refusal for credit (anthropic_credit.latch) and logs
    it with the API's own message, the phrase alerts.py reads.
    """
    first = anthropic_credit.latch(exc)
    logger.warning(
        f"The Anthropic API refused {who} ({type(exc).__name__}: {exc}); {spec} on Claude Code answers in its place"
        + ("; for the rest of this process the seats with a Claude Code stand-in skip the API" if first else "")
    )


class _ClaudeCodeStandIn:
    """
    A forecaster on the Claude Code CLI (cc_forecaster.py, the bot maker's
    Claude subscription) that answers in place of one on the Anthropic API
    once the API refuses for credit, or for the agent's seat when a call
    fails (_AgentChain). It is built at its first call, so a
    process whose credit lasts never loads the module, starts the CLI or
    reads its credential, and it is built once: when Claude Code cannot run
    (no CLI or credential, CC_NOT_BEFORE, the run's hold file) every call
    raises CreditExhausted with the API's refusal. Each call has `limit`
    seconds, the wait for a free CLI slot and the repair call included; the
    CLI call itself ends 10 seconds earlier, as for a Claude Code member, and
    every call ends before RUN_DEADLINE_S (_claude_code). The answer names
    the forecaster that wrote it (_Answered).
    """

    def __init__(self, spec: str, limit: float, what: str) -> None:
        self.spec, self._limit, self._what = spec, limit, what
        self._forecaster = None
        self._built = False
        self._lock = asyncio.Lock()

    async def _get(self):
        async with self._lock:
            if not self._built:
                self._built = True
                # In a thread: available() runs the CLI's local commands while
                # the other members' calls are in flight on the event loop.
                built = await asyncio.to_thread(_claude_code, [self.spec], self._what)
                self._forecaster = next(iter(built), None)
                if self._forecaster is not None:
                    self._forecaster.time_limit_s = max(1, int(self._limit - 10))
                    logger.info(f"Claude Code {self._forecaster.model}, {self._what}: {self._limit:.0f} s per question")
        return self._forecaster

    async def invoke(self, prompt: str) -> "_Answered":
        forecaster = await self._get()
        if forecaster is None:
            refusal = anthropic_credit.latched() or "the Anthropic API refused this process for credit"
            raise anthropic_credit.CreditExhausted(f"{refusal}; Claude Code ({self.spec}) cannot run in this process")
        try:
            text = await asyncio.wait_for(forecaster.invoke(prompt), self._limit)
        except TimeoutError as exc:
            if str(exc):  # the CLI call's own limit, which names itself
                raise
            raise TimeoutError(f"{forecaster.model} gave no answer in {self._limit:.0f}s") from None
        return _Answered(text, forecaster.model)


def _member_stand_in(model: str):
    """
    The Claude Code stand-in of a Claude member of the Claude-only runs:
    claudecode/<model>@<REASONING_EFFORT>, with CC_MEMBER_TIME_LIMIT seconds
    like a Claude Code member. None with CLAUDE_ONLY_FALLBACK=0 or a limit
    that is not a number of seconds.
    """
    if (os.getenv("CLAUDE_ONLY_FALLBACK") or "").strip() == "0":
        return None
    effort = REASONING_EFFORT if REASONING_EFFORT in ("low", "medium", "high", "xhigh", "max") else "high"
    spec = f"claudecode/{model}@{effort}"
    limit = _seconds("CC_MEMBER_TIME_LIMIT", CC_MEMBER_TIME_LIMIT, f"Claude Code stand-in {spec} skipped")
    return None if limit is None else _ClaudeCodeStandIn(spec, limit, f"stand-in for {model}")


class _AgentChain:
    """
    The agent's seat on the Anthropic API (agent_forecaster.py) with an agent
    on Claude Code behind it (_ClaudeCodeStandIn). When the API refuses the
    agent for credit (anthropic_credit.py), Claude Code answers in the same
    call, and after that first refusal every later question of the process
    goes to Claude Code without asking the API again. When Claude Code does
    not answer either (no CLI or credential, its usage limit or hold file,
    the run's deadline, its own time limit, an error), the seat fails as it
    did before the stand-in existed, and the reserve covers it. Any other
    failure of the API agent (an outage, its time limit, a reply without an
    answer block) sends that question alone to Claude Code, and the API's own
    error is raised when Claude Code gives nothing either; with
    AGENT_FALLBACK=credit it is raised at once, as before 2026-12-31. The
    API's answers are returned as they came; one of Claude Code names its
    forecaster (_Answered), which bot._ask_models records and pools.
    """

    def __init__(self, agent, stand_in: _ClaudeCodeStandIn, credit_only: bool = False) -> None:
        self.model = agent.model
        self.record_name = agent.record_name
        self._agent, self._stand_in, self._credit_only = agent, stand_in, credit_only

    async def invoke(self, prompt: str) -> str:
        if anthropic_credit.latched() is None:
            try:
                return await self._agent.invoke(prompt)
            except Exception as exc:
                if not anthropic_credit.refused(exc):
                    return await self._after_failure(prompt, exc)
                _refused_for_credit(exc, self.record_name, self._stand_in.spec)
        return await self._stand_in.invoke(prompt)

    async def _after_failure(self, prompt: str, exc: Exception) -> str:
        """The stand-in's answer after a failure not for credit; the API's error when there is none."""
        if self._credit_only or await self._stand_in._get() is None:
            raise exc
        failed = f"{self.record_name} failed ({type(exc).__name__}: {str(exc)[:300]})"
        logger.warning(f"{failed}; {self._stand_in.spec} on Claude Code answers this question in its place")
        try:
            return await self._stand_in.invoke(prompt)
        except Exception as second:  # noqa: BLE001 - whatever stopped Claude Code, the seat failed for the API's reason
            logger.warning(f"{self._stand_in.spec} did not answer either ({type(second).__name__}: {str(second)[:300]})")
            raise exc


def _agent_stand_in(agent, members: list[str]):
    """
    The Claude Code stand-in of an agent on the Anthropic API:
    AGENT_FALLBACK_SPEC, by default the same model and effort as
    claudecode-agent/<model>@<effort>, with AGENT_FALLBACK_TIME_LIMIT
    seconds. None with AGENT_FALLBACK=0; None with a warning for a spec that
    is not a Claude Code forecaster, one that already answers as a member or
    as RESERVE_MODEL (the pool and the records would hold two answers under
    one name), or a limit that is not a number of seconds.
    """
    if (os.getenv("AGENT_FALLBACK") or "").strip() == "0":
        return None
    spec = (os.getenv("AGENT_FALLBACK_SPEC") or "").strip() or f"claudecode-agent/{agent.api_model}@{agent.effort}"
    alone = f"{agent.record_name} keeps the seat alone, as with AGENT_FALLBACK=0"
    if not spec.startswith(("claudecode-agent/", "claudecode/")) or "|" in spec or "+" in spec:
        logger.warning(f"AGENT_FALLBACK_SPEC {spec!r} is not a Claude Code forecaster, written "
                       f"claudecode-agent/<model>@<effort> or claudecode/<model>@<effort>; {alone}")
        return None
    named = {part.strip() for member in members for part in member.split("|")}
    if spec in named or spec == os.getenv("RESERVE_MODEL", "").strip():
        logger.warning(f"AGENT_FALLBACK_SPEC {spec} already answers as a member or as RESERVE_MODEL: the pool and "
                       f"the records would hold two of its answers under one name; {alone}")
        return None
    what = f"stand-in for the agent {agent.record_name}"
    limit = _seconds("AGENT_FALLBACK_TIME_LIMIT", AGENT_FALLBACK_TIME_LIMIT, f"Claude Code {what} skipped")
    return None if limit is None else _ClaudeCodeStandIn(spec, limit, what)


def _agent_seat(spec: str, members: list[str], what: str = "agent member"):
    """
    The forecaster that takes the agent's seat for one spec (AGENT_MEMBER_SPEC
    or AGENT_MEMBER_SPEC_FALL), or None. "claudecode-agent/<model>@<effort>"
    runs on the Claude Code CLI and the Claude subscription instead of the
    Anthropic credit: without the CLI or its credential there is no agent
    member and the reserve covers the seat. Any other spec is the agent on
    the Anthropic API, which needs ANTHROPIC_API_KEY, with its Claude Code
    stand-in for when the credit runs out or a call fails (_AgentChain;
    AGENT_FALLBACK=0 leaves it alone, as before 2026-11-29, and
    AGENT_FALLBACK=credit keeps the stand-in for the credit only).
    """
    if spec.startswith("claudecode-agent/"):
        return next(iter(_claude_code([spec], what)), None)
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        return None
    from agent_forecaster import AgentForecaster

    agent = AgentForecaster.from_spec(spec)
    agent.record_name = spec
    stand_in = _agent_stand_in(agent, members)
    if stand_in is None:
        return agent
    return _AgentChain(agent, stand_in, (os.getenv("AGENT_FALLBACK") or "").strip().lower() == "credit")


def _in_tournament(question, tournament) -> bool:
    """
    Whether a question belongs to a tournament, given as its project id or
    slug: the question's default project, or a tournament or question series
    its post lists. A Fall 2026 question has default project 33121
    (fall-futureeval-2026), which is also its one tournament; a MiniBench
    question has its round's project (33169 in round 5) with the slug
    "minibench" (checked on 255 posts read on 2026-11-29).
    """
    wanted = str(tournament).strip().lower()
    found = {str(getattr(question, "default_project_id", None))}
    found.update(str(slug).lower() for slug in getattr(question, "tournament_slugs", None) or [])
    post = getattr(question, "api_json", None)
    projects = (post.get("projects") if isinstance(post, dict) else None) or {}
    listed = [projects.get("default_project")] + list(projects.get("tournament") or []) + list(
        projects.get("question_series") or [])
    for entry in listed:
        if isinstance(entry, dict):
            found.update({str(entry.get("id")), str(entry.get("slug")).lower()})
    return wanted in found


class _SeatByTournament:
    """
    The agent's seat with one forecaster for the questions of the tournaments
    given (AGENT_MEMBER_SPEC_FALL on the Fall tournament's) and another for
    the rest (AGENT_MEMBER_SPEC, on MiniBench's). bot._ask_models asks
    for_question() which one answers a question and records and pools the
    answer under that one's name; None leaves the seat empty on the question,
    and the reserve covers it. The tournament is read from the question
    itself (_in_tournament), so a run over both tournaments, or a limited run
    that mixes their questions, gives each question the right agent.
    """

    def __init__(self, default, chosen, *tournaments) -> None:
        self._default, self._chosen, self._tournaments = default, chosen, tournaments
        self.seats = tuple(seat for seat in (default, chosen) if seat is not None)
        self.model = self.seats[0].model
        names = [getattr(seat, "record_name", seat.model) if seat is not None else "no agent" for seat in (default, chosen)]
        # For the bot's log line only: each answer is recorded under the name
        # of the forecaster chosen for its question.
        self.record_name = f"{names[0]} ({names[1]} on tournament {', '.join(str(t) for t in tournaments)})"

    def for_question(self, question):
        return self._chosen if any(_in_tournament(question, t) for t in self._tournaments) else self._default

    async def invoke(self, prompt: str) -> str:
        # Not reached: bot._ask_models picks the seat of each question first.
        return await self.seats[0].invoke(prompt)


TOURNAMENT_URLS = {
    "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
    "minibench": "https://www.metaculus.com/aib/minibench",
    "cup": "https://www.metaculus.com/tournament/metaculus-cup/",
    "market_pulse": "https://www.metaculus.com/tournament/market-pulse-26q4/",
    "animal_futures": "https://www.metaculus.com/notebooks/43978/",
    "test": "https://www.metaculus.com/tournament/bot-testing-area/",
}


def build_bot(publish: bool, samples: int) -> ForecasterBot:
    # RESEARCH_MODEL=none: no primary web research. The other sources of the
    # briefing (Claude's search, the news archive, the resolution source, the
    # market blocks) still run. In a replay of 92 resolved questions the
    # forecasts without that section scored 2.6 points per question above
    # the ones with it (90% interval -0.7 to +6.2), so it is not worse and it
    # is the largest cost of a question.
    no_research = RESEARCH_MODEL.lower() in ("none", "no_research")
    researcher = "no_research" if no_research else _thinker(RESEARCH_MODEL, 0.1, 180, effort=RESEARCH_REASONING)
    if RESEARCH_MODEL.startswith("anthropic/"):
        # Claude through the Anthropic API searches the web with its own tool.
        researcher = GeneralLlm(
            model=RESEARCH_MODEL, temperature=0.1, timeout=180, allowed_tries=2,
            reasoning_effort=RESEARCH_REASONING, web_search_options={"search_context_size": "medium"},
        )
    llms = {
        "default": _thinker(FORECAST_MODEL, 0.3, 120),
        "researcher": researcher,
        "parser": GeneralLlm(model=PARSER_MODEL, temperature=_parser_temperature(PARSER_MODEL), timeout=60, allowed_tries=2),
        "summarizer": GeneralLlm(model=PARSER_MODEL, temperature=_parser_temperature(PARSER_MODEL), timeout=60),
    }
    # ENSEMBLE=0 falls back to the single default model; ENSEMBLE_MODELS
    # overrides the member list. An entry
    # "claudecode/<model>@<effort>|<fallback model>" is a member on the
    # Claude Code CLI whose fallback answers when it does not
    # (_claude_code_member, _seat).
    _override = os.getenv("ENSEMBLE_MODELS", "").strip()
    _members = [m.strip() for m in _override.split(",") if m.strip()] if _override else _ENSEMBLE
    _seated: set[str] = set()
    ensemble = (
        []
        if os.getenv("ENSEMBLE", "1") == "0"
        else [seat for seat in (_seat(m, _members, _seated) for m in _members) if seat is not None]
    )
    # A Claude Code entry that seats no one (_seat) leaves the agent its seat
    # even when it was the only entry.
    seats_on = bool(ensemble) or (
        os.getenv("ENSEMBLE", "1") != "0" and any(m.startswith(("claudecode/", "claudecode-agent/")) for m in _members)
    )
    # AGENT_MEMBER=1 makes the agentic forecaster (agent_forecaster.py) a
    # member, run with the others before publishing and pooled like them,
    # instead of a deferred shadow. The rule set on 2026-10-22 (at least +1.0
    # points per question over the pair, 90% interval above zero) passed on
    # 2026-11-14: +1.99 (+0.73 to +3.28) over 171 questions, 113 replayed as
    # of each forecast time (timetravel_agent.py, +0.86) and 58 live as a
    # shadow (live_score.py, +4.19, the agent answering within 16 minutes of
    # the published forecast and over two hours before each question closed). With
    # ENSEMBLE_MODELS set to Claude Sonnet 5.5 alone the pool is Sonnet and the
    # agent, +3.80 (+1.93 to +5.66) over the pair on the same questions:
    # GPT-6.1 Sol alone scored 3.6 points per question below the pair in both
    # sets. That choice was made after seeing the live data and then held in
    # the replay, so RESERVE_MODEL keeps GPT-6.1 Sol answering every question:
    # recorded as a shadow, and pooled only when fewer than two members answer
    # (the agent needs the Anthropic credit and can time out). When that
    # credit runs out, the same agent on Claude Code takes the seat
    # (_agent_seat, _AgentChain; AGENT_FALLBACK=0 turns it off).
    agent_member = None
    if seats_on and os.getenv("AGENT_MEMBER", "").strip() == "1":
        agent_spec = os.getenv("AGENT_MEMBER_SPEC", "").strip() or "agent/claude-sonnet-5-5@xhigh"
        agent_member = _agent_seat(agent_spec, _members)
        # AGENT_MEMBER_SPEC_FALL gives the Fall tournament's questions an
        # agent of their own (for example Opus 5.5 there and Sonnet 5.5 on
        # MiniBench), chosen per question (_SeatByTournament). Empty, or the
        # same spec, keeps one agent on every question.
        fall_spec = os.getenv("AGENT_MEMBER_SPEC_FALL", "").strip()
        if fall_spec and fall_spec != agent_spec:
            fall_seat = _agent_seat(fall_spec, _members, "agent member of the Fall tournament")
            if fall_seat is None:
                logger.warning(f"AGENT_MEMBER_SPEC_FALL {fall_spec} cannot take the seat in this run; the Fall questions "
                               f"get {agent_spec if agent_member is not None else 'no agent member'} like the others")
            else:
                agent_member = _SeatByTournament(agent_member, fall_seat, FALL_PROJECT_ID)
        if agent_member is not None:
            ensemble.append(agent_member)

    # AGENT_ALONE=1 publishes the agent's forecast alone on a question where
    # the agent that answered is Opus (bot._ask_models): on the 33 resolved
    # questions of MiniBench round 5 the Opus agent on Claude Code, recorded
    # as a shadow, scored +3.28 points per question alone over the pool of
    # Sonnet 5.5 and that agent (90% interval +0.98 to +5.73); a Sonnet agent
    # alone showed no such gain (+1.04, -1.72 to +3.77). The
    # other members and the reserve are still asked and recorded, the members
    # as "benched", so the pool keeps being scored. The Claude-only runs set
    # it to 0 and have no agent.
    agent_alone = os.getenv("AGENT_ALONE", "").strip() == "1"
    if agent_alone and agent_member is None:
        logger.warning("AGENT_ALONE=1 without an agent member in this run: every question is pooled as usual")

    # AGENT_PARTNER_SPEC, e.g. "gpt-agent/openai/gpt-6.3-astra@high": an agent
    # of another family pooled with the one AGENT_ALONE publishes
    # (gpt_agent.py). On the OpenRouter key, so never in the Claude-only runs.
    partner = None
    partner_spec = os.getenv("AGENT_PARTNER_SPEC", "").strip()
    if partner_spec and agent_alone and agent_member is not None and os.getenv("OPENROUTER_API_KEY", "").strip():
        from gpt_agent import GptAgent

        try:
            # A call costs over a dollar, so the partner answers only in the
            # tournaments of AGENT_PARTNER_TOURNAMENTS (ids or slugs, the
            # Fall one when empty) and stops at gpt_agent.KEY_FLOOR. On the
            # 52 MiniBench round 7 questions both of Metaculus's own agents
            # answered, the pool of Opus 5.5 and GPT-6.3 Astra scored +4.0
            # points per question over that Opus (90% interval +0.1 to +7.8).
            partner = _SeatByTournament(None, GptAgent.from_spec(partner_spec),
                                        *_ids_from_env("AGENT_PARTNER_TOURNAMENTS", [FALL_PROJECT_ID]))
        except ValueError as exc:
            logger.warning(f"AGENT_PARTNER_SPEC cannot run ({exc}); the agent goes on without a partner")

    reserve = None
    reserve_model = os.getenv("RESERVE_MODEL", "").strip()
    if ensemble and reserve_model and reserve_model not in _members:
        reserve = (reserve_model, _member(reserve_model))

    # Shadow models: forecast every question on the same research, recorded to
    # logs/forecasts.jsonl but never published. SHADOW_MODELS="model[@effort],..."
    # e.g. "openrouter/openai/gpt-5.4@medium" to test a cheaper forecaster, or
    # "anthropic/claude-opus-5-5" for a shadow paid by the Anthropic key.
    shadows = []
    cc_specs = []
    for spec in (s.strip() for s in os.getenv("SHADOW_MODELS", "").split(",")):
        if not spec:
            continue
        if spec.startswith(("claudecode/", "claudecode-agent/")):
            cc_specs.append(spec)
            continue
        if spec.startswith("agent/"):
            # Agentic forecaster on the Anthropic API (agent_forecaster.py):
            # searches, reads pages and runs code before forecasting. It takes
            # minutes, so it runs after the run's forecasts are published.
            # Already a member with AGENT_MEMBER=1: not run twice.
            if agent_member is not None and not agent_member.model.startswith("claudecode-agent/"):
                continue
            from agent_forecaster import AgentForecaster

            agent = AgentForecaster.from_spec(spec)
            agent.deferred = True
            shadows.append((spec, agent))
            continue
        model, _, effort = spec.partition("@")
        shadows.append((spec, _thinker(model.strip(), 0.3, 120, effort=effort.strip() or None)))
    # Shadows on the Claude Code CLI run last, after the deferred ones
    # (bot.run_claude_code_shadows), under the name the forecaster gives
    # itself. One that is already a member is not run twice.
    # "<spec>+<variant>" is that forecaster asked with the prompt changed by
    # prompt_variants.py, recorded under the name with the variant.
    variants = {}
    if any("+" in spec for spec in cc_specs):
        try:
            import prompt_variants

            variants = prompt_variants.VARIANTS
        except Exception as exc:  # noqa: BLE001 - a shadow must never stop a run
            logger.warning(f"prompt_variants.py did not load: {type(exc).__name__}: {exc}")
    # Both forecasters of a seat chosen per tournament count as seated.
    seated = {seat.model for member in ensemble for seat in getattr(member, "seats", (member,))}
    cc_shadows = []
    built = _claude_code([spec.partition("+")[0] for spec in cc_specs], "shadows") if cc_specs else []
    for spec, forecaster in zip(cc_specs, built):
        variant = spec.partition("+")[2].strip()
        if variant and variant not in variants:
            logger.warning(f"Claude Code shadow {spec} skipped: no prompt variant named {variant!r} in prompt_variants.py")
        elif variant:
            cc_shadows.append((f"{forecaster.model}+{variant}", forecaster))
        elif forecaster.model not in seated:
            cc_shadows.append((forecaster.model, forecaster))

    # Evidence packet (evidence_packet.py): one call per question at low
    # effort that sorts and dates the research. Off since 2026-10-21;
    # EVIDENCE_PACKET=1 turns it on. On MiniBench round 1 replays it added
    # 2.0 points per question with Claude Sonnet 5 as the second member
    # (90% interval +0.8 to +3.2), but with the current pair (GPT-6.1 Sol and
    # Sonnet 5.5) it lost 0.68 over rounds 1 and 2 (112 questions, 90%
    # interval -1.47 to +0.03; round 2 alone -1.22, -2.35 to -0.29), mostly
    # through Sonnet 5.5 on binaries.
    packet_llm = None
    if os.getenv("EVIDENCE_PACKET", "").strip() == "1":
        packet_llm = _thinker(os.getenv("PACKET_MODEL", "").strip() or PACKET_MODEL, 0.1, 120, effort="low")

    # Single-series market questions (market_query.py): a low-effort call
    # names the series, then code computes the baseline. MARKET_QUERY=0 turns
    # it off.
    market_llm = None
    if os.getenv("MARKET_QUERY", "1").strip() != "0":
        market_llm = _thinker(os.getenv("MARKET_QUERY_MODEL", "").strip() or PACKET_MODEL, 0.0, 120, effort="low")

    # Deferred panel experiments on the Anthropic API, recorded as shadows
    # after the run's forecasts are published: GAP_FILL=1 checks the research
    # against primary sources (gap_fill.py) and has the members answer again
    # on its findings; SUPERVISOR=1 reconciles every analysis (supervisor.py).
    # PANEL_SHARE (0 to 1, default 1) samples the questions they run on.
    gap_agent = supervisor_agent = None
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        if os.getenv("GAP_FILL", "").strip() == "1":
            import gap_fill

            gap_agent = gap_fill.make_agent()
        if os.getenv("SUPERVISOR", "").strip() == "1":
            import supervisor

            supervisor_agent = supervisor.make_agent()
    elif os.getenv("GAP_FILL", "").strip() == "1" or os.getenv("SUPERVISOR", "").strip() == "1":
        logger.warning("GAP_FILL and SUPERVISOR need ANTHROPIC_API_KEY; both stay off")

    return ForecasterBot(
        ensemble=ensemble,
        shadows=shadows,
        cc_shadows=cc_shadows,
        reserve=reserve,
        agent_seat=agent_member,
        agent_alone=agent_alone and agent_member is not None,
        agent_partner=partner,
        packet_llm=packet_llm,
        market_llm=market_llm,
        gap_agent=gap_agent,
        supervisor=supervisor_agent,
        # One research report per question, `samples` forecasts on it.
        research_reports_per_question=1,
        predictions_per_research_report=samples,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to="logs/",
        # Metaculus rule for bot-only tournaments: "Bot makers should only
        # submit one forecast per question in these bot-only tournaments."
        # Dry runs forecast everything.
        skip_previously_forecasted_questions=publish,
        extra_metadata_in_explanation=True,
        llms=llms,
    )


def check_env(publish: bool) -> None:
    # METACULUS_TOKEN is the only hard requirement: without a provider key the
    # bot uses the Metaculus proxy, which authenticates with the same token.
    if not os.getenv("METACULUS_TOKEN"):
        print("METACULUS_TOKEN is missing.", file=sys.stderr)
        print("Copy .env.example to .env and fill it in. See README.md.", file=sys.stderr)
        sys.exit(1)

    if not _HAS_OPENROUTER:
        print("No OPENROUTER_API_KEY: using the Metaculus LLM proxy.")
        print("Fine for testing the pipeline; the tournament setup uses OpenRouter.\n")

    if publish:
        print("PUBLISH MODE: forecasts WILL be submitted to Metaculus.\n")
    else:
        print("Dry run: nothing will be published. Use --publish to submit.\n")


def _key_info(key: str | None) -> dict | None:
    """The /key record of an OpenRouter key, or None when it cannot be read."""
    if not key:
        return None
    import json
    import urllib.request

    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.load(resp).get("data", {})
    except Exception as exc:
        logger.warning(f"Could not read the OpenRouter balance: {exc}")
        return None


def use_fallback_key_if_low() -> None:
    """
    Switches to OPENROUTER_FALLBACK_KEY, a key the bot maker funds, when the
    tournament key has less than FALLBACK_BELOW dollars left (default 3,
    about four questions), so questions are not missed while a top-up is
    pending. Checked at the start of every run; once the tournament key is
    topped up, the next run goes back to it. Without the variable nothing
    changes.
    """
    fallback = (os.getenv("OPENROUTER_FALLBACK_KEY") or "").strip()
    if not fallback:
        return
    floor = float((os.getenv("FALLBACK_BELOW") or "").strip() or 3)
    data = _key_info(os.getenv("OPENROUTER_API_KEY"))
    remaining = (data or {}).get("limit_remaining")
    if remaining is not None and float(remaining) < floor:
        os.environ["OPENROUTER_API_KEY"] = fallback
        print(f"Tournament key has ${float(remaining):.2f} left (below ${floor:.2f}): using the fallback key.\n")


def openrouter_usage() -> float | None:
    """
    Total spent on the OpenRouter key, in USD, read from OpenRouter itself.
    The library's cost tracking misses :online search and hidden reasoning
    tokens; the /key endpoint shows what is actually charged.
    """
    data = _key_info(os.getenv("OPENROUTER_API_KEY"))
    if data is None:
        return None

    # On BYOK keys (provider keys plugged into OpenRouter) spend shows in
    # byok_usage while usage stays at zero. Limit minus remaining is what
    # counts against the cap; without a limit, add the two fields.
    limit = data.get("limit")
    remaining = data.get("limit_remaining")
    if limit is not None and remaining is not None:
        return float(limit) - float(remaining)
    return float(data.get("usage") or 0.0) + float(data.get("byok_usage") or 0.0)


def _pick(questions: list, limit: int) -> list:
    """Picks up to `limit` questions, alternating question types, so a small test covers every code path."""
    by_type: dict[str, list] = {}
    for q in questions:
        by_type.setdefault(type(q).__name__, []).append(q)
    picked: list = []
    while len(picked) < limit and any(by_type.values()):
        for pending in by_type.values():
            if pending and len(picked) < limit:
                picked.append(pending.pop(0))
    return picked


# Tournaments where the bot competes with humans and may update its
# forecasts. Market Pulse scores only the forecast standing at each
# question's close; Animal Futures averages scores over time.
REFRESHED_MODES = ("market_pulse", "animal_futures")
SPOT_SCORED_MODES = ("market_pulse",)
REFRESH_DAYS = float(os.getenv("REFRESH_DAYS", "") or 14)
REFRESH_FINAL_HOURS = float(os.getenv("REFRESH_FINAL_HOURS", "") or 12)


# Reasons from _due_reason whose forecast is the statistical baseline alone,
# with no research and no model (bot._research_and_make_predictions).
BASELINE_ONLY_REASONS = ("open_baseline", "insurance")


def _baseline_switch(name: str) -> bool:
    """A Market Pulse baseline-only switch: on unless set to 0, and off whenever MARKET_BASELINE_WEIGHT=0 turns the baseline off."""
    if (os.getenv(name) or "1").strip() == "0":
        return False
    return float((os.getenv("MARKET_BASELINE_WEIGHT") or "").strip() or 0.8) > 0


def _spot_time(question):
    """
    The moment a spot-scored question is scored: the API's
    spot_scoring_time, which the library does not read, else the close.
    They usually match, but not always: the high-yield subquestion 47055
    (Dec 7 - Dec 18, wider range) closes on 12-07 04:00 UTC and is scored on
    12-04 13:00 UTC, so a final refresh timed on the close would come after
    its spot.
    """
    try:
        raw = (question.api_json or {}).get("question", {}).get("spot_scoring_time")
        if raw:
            return _api_time(raw)
    except Exception:  # noqa: BLE001 - fall back to the close
        pass
    return question.close_time


# Series (source, symbol) that could not be read in this process. A failed
# Yahoo read retries for about 30 seconds and a failed FRED read up to 85,
# and every question is planned before any is forecast, so the final
# refresh would wait behind each retry: the insurance skips those series for
# the rest of the run and tries again in the next one.
_UNREADABLE: set = set()


def _latest_close(question, now):
    """market_baseline.latest_close, or None (no insurance this run) when the data cannot be read."""
    import market_baseline

    spec = market_baseline.spec_for_question(question)
    if spec is None:
        return None
    for source, symbol, _ in spec.series:
        if (source, symbol) in _UNREADABLE:
            return None
        try:
            market_baseline.bars_for(source, symbol)  # read once, then cached in the process
        except Exception as exc:  # noqa: BLE001 - the insurance waits for the next run
            _UNREADABLE.add((source, symbol))
            logger.warning(f"Market series {symbol} not read; no insurance on it this run: "
                           f"{type(exc).__name__}: {str(exc)[:200]}")
            return None
    try:
        return market_baseline.latest_close(question, now)
    except Exception as exc:  # noqa: BLE001 - the insurance waits for the next run
        logger.warning(f"Latest market close not read for {question.page_url}: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def _due_reason(question, spot: bool = False, now=None, latest_close=None) -> str | None:
    """
    Why a question should be forecast now, or None. A question with no
    forecast of ours is "new".

    Where only the forecast standing at the spot time counts (spot=True,
    Market Pulse), with the spot from _spot_time, nothing is due once the
    spot has passed, and:
    - "final": the refresh with the models, once in the last
      REFRESH_FINAL_HOURS before the spot, when no forecast of ours was made
      inside that span yet. Nothing else is asked of the models, since a
      forecast that is replaced before the spot scores nothing (until
      2026-11-14 each question was forecast about five times, on a credit
      that ran out).
    - "insurance" (MP_BASELINE_INSURANCE, on by default): the latest market
      close (`latest_close`, a callable taking no argument; by default
      market_baseline.latest_close) came after our last forecast and before
      the spot. The baseline alone is then published on that close, with no
      model: on 2026-11-08 the final refresh failed for lack of credit and a
      forecast a week old stood at the spot, and in the replay of 2026-12-03
      a forecast five sessions old cost 10.7 points per question on the
      10-year yield and 10.0 on the high-yield spread. Since the trigger is
      a close later than our last forecast, it publishes once per close and
      never over a forecast made after it. The final, when due, comes first.
    - "open_baseline" (MP_OPEN_BASELINE_ONLY, on by default): a new question
      the baseline covers, opening before the final span, gets the baseline
      alone, since an opening forecast never scores once the final runs; the
      credit is kept for the final.
    Elsewhere ("refresh"): a forecast older than REFRESH_DAYS, or older than
    12 hours within 2 days of the close.
    """
    from datetime import datetime, timedelta, timezone

    import market_baseline

    now = now or datetime.now(timezone.utc)
    try:
        last = question.timestamp_of_my_last_forecast
    except ValueError:
        last = None
    if not spot:
        if last is None:
            return "new"
        age_hours = (now - last).total_seconds() / 3600
        close = question.close_time
        to_close = (close - now).total_seconds() / 3600 if close is not None else None
        if to_close is not None and to_close <= 48:
            return "refresh" if age_hours > 12 else None
        return "refresh" if age_hours > REFRESH_DAYS * 24 else None

    spot_at = _spot_time(question)
    if spot_at is not None and spot_at <= now:
        return None  # scored already: nothing published now counts
    final_from = spot_at - timedelta(hours=REFRESH_FINAL_HOURS) if spot_at is not None else None
    in_final = final_from is not None and now >= final_from
    covered = market_baseline.spec_for_question(question) is not None
    if last is None:
        if covered and not in_final and _baseline_switch("MP_OPEN_BASELINE_ONLY"):
            return "open_baseline"
        return "new"
    # The final span is measured from its start, not from now: a forecast
    # made just before it (an insurance after a close) must not hold the
    # final back.
    if in_final and last < final_from:
        return "final"
    if covered and _baseline_switch("MP_BASELINE_INSURANCE"):
        closed = latest_close() if latest_close is not None else _latest_close(question, now)
        if closed is not None and last < closed and (spot_at is None or closed < spot_at):
            return "insurance"
    return None


def _due(question, spot: bool = False) -> bool:
    """Whether a question should be forecast now (_due_reason)."""
    return _due_reason(question, spot) is not None


def _plan_due(questions: list, spot: bool, cap: int, now=None) -> tuple[list, dict]:
    """
    The questions to forecast this run and, by question id, the reason of
    those whose forecast is the baseline alone (bot.baseline_only). Those
    forecast by the models come soonest spot first, at most `cap` of them,
    so a first pass over a whole tournament spreads over several runs. The
    baseline-only ones are all taken: they take seconds and no credit, and
    a cap shared with the models could leave a stale forecast standing.
    """
    from datetime import datetime, timezone

    now = now or datetime.now(timezone.utc)
    models, alone = [], []
    for q in questions:
        reason = _due_reason(q, spot=spot, now=now)
        if reason in BASELINE_ONLY_REASONS:
            alone.append((q, reason))
        elif reason:
            models.append(q)

    def soonest(q) -> float:
        moment = _spot_time(q) if spot else q.close_time
        return moment.timestamp() if moment else float("inf")

    models.sort(key=soonest)
    alone.sort(key=lambda pair: soonest(pair[0]))
    chosen = models[:cap] + [q for q, _ in alone]
    return chosen, {q.id_of_question: reason for q, reason in alone}


# Listings asked for when a tournament is listed by schedule: the one the
# library itself uses, to tell whether a post came in it, and one with no
# status filter (None), so a post the API files under any other status still
# comes.
SCHEDULE_STATUSES = ("open", None)


def _api_time(value):
    """An API date (ISO string or epoch seconds) as an aware datetime; None when absent."""
    from datetime import datetime, timezone

    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _open_at(question_json: dict, now, check_resolution: bool = True) -> bool:
    """
    Whether the schedule of a question (its API JSON) says it takes forecasts
    at `now`: open_time <= now < scheduled_close_time, not closed early and
    not resolved. The `status` field is ignored on purpose.
    """
    opens = _api_time(question_json.get("open_time"))
    closes = _api_time(question_json.get("scheduled_close_time"))
    if opens is None or closes is None or not opens <= now < closes:
        return False
    for key in ("actual_close_time", "actual_resolve_time"):
        moment = _api_time(question_json.get(key))
        if moment is not None and moment <= now:
            return False
    # actual_resolve_time above is the check that counts: on 2026-11-14 the
    # API sent `resolution` as null on all 17 resolved Market Pulse questions
    # this account had not forecast.
    return not check_resolution or question_json.get("resolution") in (None, "")


def _open_by_time(posts: list, now=None, check_resolution: bool = True) -> list:
    """
    Question objects, built by the library's own constructors, for every
    question and group subquestion in `posts` (post JSON from the API) that
    is open at `now` by its schedule, whatever its `status` field says. Each
    one is built on its own: the library builds a whole group at once and
    drops it when any subquestion fails to parse, open or not. What cannot
    be parsed is skipped with a warning. `posts` and `now` are parameters so
    this runs offline in a test.
    """
    from datetime import datetime, timezone

    from forecasting_tools import DataOrganizer

    now = now or datetime.now(timezone.utc)
    found: dict = {}
    for post in posts:
        post_id = post.get("id") if isinstance(post, dict) else None
        try:
            if "group_of_questions" in post:
                group = post["group_of_questions"]
                raw = group["questions"]
            elif "question" in post:
                group, raw = None, [post["question"]]
            else:
                continue  # notebook or conditional
            group_ids = [q["id"] for q in raw]
        except Exception as exc:
            logger.warning(f"Listing by schedule: post {post_id} skipped: {type(exc).__name__}: {exc}")
            continue
        for question_json in raw:
            try:
                if not _open_at(question_json, now, check_resolution):
                    continue
                if group is None:
                    question = DataOrganizer.get_question_from_post_json(post)
                else:
                    alone = {**post, "group_of_questions": {**group, "questions": [question_json]}}
                    question = MetaculusClient._unpack_group_question(alone)[0]
                    question.question_ids_of_group = list(group_ids)
                found.setdefault(question.id_of_question, question)
            except Exception as exc:
                logger.warning(
                    f"Listing by schedule: question {question_json.get('id')} of post {post_id} skipped: "
                    f"{type(exc).__name__}: {exc}"
                )
    return list(found.values())


def _fetch_posts(client: MetaculusClient, tournament_id, statuses=SCHEDULE_STATUSES) -> list:
    """
    The posts of a tournament as API JSON, one request per listing (a status,
    or None for no status filter) and per page of 100 (500 posts per listing
    at most), in the library's own order. with_cp goes along, as in the
    library's listing: on 2026-11-14 every question then carried
    my_forecasts, which _due reads, and a listing without it carried none.
    Each post gets a "_listed_as" key naming the listings that returned it,
    for the warnings in _add_open_by_time. A listing that fails is skipped
    with a warning.
    """
    import time

    import requests

    posts: dict = {}
    for status in statuses:
        label = status or "no filter"
        try:
            for page in range(5):
                time.sleep(3)  # the forecasts go through the same API: stay far from its rate limit
                params = {
                    "tournaments": [tournament_id],
                    "limit": 100,
                    "offset": page * 100,
                    "order_by": "-published_time",
                    "with_cp": "true",
                    "include_conditional_cps": "true",
                }
                if status:
                    params["statuses"] = [status]
                response = requests.get(
                    f"{client.base_url}/posts/",
                    params=params,
                    headers={"Authorization": f"Token {client.token}", "Accept-Language": "en"},
                    timeout=client.timeout,
                )
                response.raise_for_status()
                results = response.json().get("results") or []
                for post in results:
                    posts.setdefault(post["id"], post).setdefault("_listed_as", []).append(label)
                if len(results) < 100:
                    break
        except Exception as exc:
            logger.warning(f"Listing by schedule: listing '{label}' of tournament {tournament_id} not read: {type(exc).__name__}: {exc}")
    return list(posts.values())


def _add_open_by_time(listed: list, client: MetaculusClient, tournament_id, now=None, posts=None) -> list:
    """
    The library's list of open questions plus the questions that are open by
    their schedule and missing from it. The library asks for posts with
    status open, builds every subquestion of each group and keeps the ones
    whose own `status` is "open": a post the API files under another status,
    a subquestion whose status lags its schedule and a sibling that fails to
    parse all end with the question absent and nothing in the log. In
    October 2026 the biweekly Market Pulse subquestions stayed out of that
    list through two whole windows.

    A missing question the API itself calls open is added. One it calls
    anything else is only reported, unless OPEN_BY_TIME_HOURS is set: then
    it is also added during its first hours. The default is 0: on the
    leaderboard of 2026-11-14 no participant had more scored questions than
    this bot, so the October subquestions probably never took forecasts, and
    a forecast the API refuses never shows, so _due calls the question new
    and every run pays for it again. The warnings say what the API reported
    for each question, the evidence that was missing in October. Any failure
    here leaves the library's list as it is. OPEN_BY_TIME=0 turns this off.
    """
    from datetime import datetime, timezone

    if (os.getenv("OPEN_BY_TIME") or "1").strip() == "0":
        return listed
    try:
        now = now or datetime.now(timezone.utc)
        hours = float((os.getenv("OPEN_BY_TIME_HOURS") or "").strip() or 0)
        if posts is None:
            posts = _fetch_posts(client, tournament_id)
        known = {q.id_of_question for q in listed}
        extra = [q for q in _open_by_time(posts, now) if q.id_of_question not in known]

        def describe(questions: list) -> str:
            return "; ".join(
                f"question {q.id_of_question} (post {q.id_of_post}, {q.group_question_option or 'single question'}): "
                f"question status '{getattr(q.state, 'value', q.state)}', post status '{q.api_json.get('status')}', "
                f"post listed as {q.api_json.get('_listed_as', 'not recorded')}, open_time {q.open_time}"
                for q in questions
            )

        # _due takes a question with no forecast of ours as new. Without the
        # my_forecasts block that would be every run, at full cost each time.
        blind = [q for q in extra if not isinstance(q.api_json["question"].get("my_forecasts"), dict)]
        left_out = {q.id_of_question for q in blind}
        late = [
            q
            for q in extra
            if q.id_of_question not in left_out
            and getattr(q.state, "value", q.state) != "open"
            and (now - q.open_time).total_seconds() > hours * 3600
        ]
        left_out |= {q.id_of_question for q in late}
        extra = [q for q in extra if q.id_of_question not in left_out]
        if blind:
            logger.warning(
                f"Tournament {tournament_id}: {len(blind)} question(s) open by schedule were left out, "
                f"the API sent no my_forecasts for them: {describe(blind)}"
            )
        if late:
            logger.warning(
                f"Tournament {tournament_id}: {len(late)} question(s) open by schedule were left out, the API does "
                f"not call them open (they are tried only in their first {hours:g} hours, OPEN_BY_TIME_HOURS): {describe(late)}"
            )
        if extra:
            logger.warning(
                f"Tournament {tournament_id}: {len(extra)} question(s) open by schedule were missing from "
                f"the library's open list and were added: {describe(extra)}"
            )
        return listed + extra
    except Exception as exc:
        logger.warning(
            f"Listing by schedule failed for tournament {tournament_id}; using the library's list only: "
            f"{type(exc).__name__}: {exc}"
        )
        return listed


# Everything through the Anthropic API (the bot maker's own credit) and free
# sources, with no OpenRouter call and no AskNews: for tournaments outside
# FutureEval, which the tournament-funded key and the sponsored AskNews plan
# are not meant for (Metaculus asked to keep its key on FutureEval and
# MiniBench, 2026-10-12). "none" matches no provider, so research is Claude's
# web search plus the resolution source download. Without Anthropic credit
# the members answer through Claude Code (_DirectFirst), the research keeps
# only its free sections (the resolution source and the market statistics:
# bot.run_research stops asking Claude's search after the first refusal),
# and binary answers are read by code instead of the parser model
# (bot._parse_binary).
CLAUDE_ONLY = {
    "FORECAST_MODEL": "anthropic/claude-sonnet-5",
    "RESEARCH_MODEL": "anthropic/claude-sonnet-5",
    "PARSER_MODEL": "anthropic/claude-haiku-4-5",
    "ENSEMBLE_MODELS": "openrouter/anthropic/claude-sonnet-5.5,openrouter/anthropic/claude-opus-5.5",
    "RESEARCH_PROVIDERS": "none",
    "SHADOW_MODELS": "",
    # The agent as a member was measured on FutureEval and MiniBench only, and
    # the reserve would call the OpenRouter key.
    "AGENT_MEMBER": "0",
    # No agent, so nothing to publish alone; set anyway so the variable of
    # the tournament runs can never reach these.
    "AGENT_ALONE": "0",
    "AGENT_PARTNER_SPEC": "",
    "RESERVE_MODEL": "",
    "DIRECT_ANTHROPIC": "1",
    "ANTHROPIC_FALLBACK": "0",
    # The packet and the market-question reader were tested with GPT-5.6 Sol only.
    "EVIDENCE_PACKET": "0",
    "MARKET_QUERY": "0",
    "GAP_FILL": "0",
    "SUPERVISOR": "0",
    # Claude Code answers for a Claude member the API refuses for credit
    # (_DirectFirst). The workflow stops each of these runs at 900 seconds
    # (`timeout 900` in forecast.yml): 720 leaves the same 180 for the
    # closing lines as the main mode's 1320 of 1500.
    "RUN_DEADLINE_S": "720",
}


def _ids_from_env(name: str, default: list) -> list:
    """
    The tournaments a mode runs on, from a comma-separated repository variable
    of project ids or slugs (AI_COMPETITION_IDS, MARKET_PULSE_IDS), or the
    library's current ones when it is empty. The library's ids are fixed in
    its release (33121 and market-pulse-26q4 in 0.3.1), so a new season
    (Spring 2027, Market Pulse 27Q1) is added here, by variable, without a
    release; listing both ids covers the weeks the two overlap.
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return list(default)
    ids: list = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            ids.append(int(part) if part.isdigit() else part)
    if ids:
        logger.info(f"{name}: {ids}")
    return ids or list(default)


def futureeval_off() -> bool:
    """
    FUTUREEVAL_OFF=1 keeps the bot out of the seasonal FutureEval tournament
    and of MiniBench, which share one set of rules, while Market Pulse and the
    other extra modes go on. The library adds each new MiniBench round by
    itself, so without this the only way out was to stop the whole bot.
    coverage_check.py reads the same variable, so no alert is raised for the
    questions left out.
    """
    return (os.getenv("FUTUREEVAL_OFF") or "").strip() == "1"


async def run(mode: str, publish: bool, samples: int, limit: int | None) -> list:
    bot = build_bot(publish, samples)
    client = MetaculusClient()

    targets = {
        "tournament": _ids_from_env("AI_COMPETITION_IDS", [client.CURRENT_AI_COMPETITION_ID])
        + [client.CURRENT_MINIBENCH_ID],
        "minibench": [client.CURRENT_MINIBENCH_ID],
        "cup": [client.CURRENT_METACULUS_CUP_ID],
        "market_pulse": _ids_from_env("MARKET_PULSE_IDS", [client.CURRENT_MARKET_PULSE_ID]),
        "animal_futures": [33016],
        "test": ["bot-testing-area"],
    }
    if mode not in targets:
        raise ValueError(f"unknown mode: {mode}")
    if futureeval_off() and mode in ("tournament", "minibench"):
        print("FUTUREEVAL_OFF=1: the bot stays out of the seasonal tournament and MiniBench.")
        targets[mode] = []
    if mode in ("cup", "test"):
        bot.skip_previously_forecasted_questions = False

    before = openrouter_usage()

    # The parameter is hard_limit, not max_cost (the library README is out of
    # date). It raises when the cap is exceeded.
    with MonetaryCostManager(hard_limit=MAX_COST_PER_RUN) as cost:
        if mode in REFRESHED_MODES and limit is None:
            # Tournaments open to humans allow updates: forecast new questions
            # and refresh old forecasts (see _due_reason).
            open_questions = []
            for tid in targets[mode]:
                listed = client.get_all_open_questions_from_tournament(tid)
                open_questions += _add_open_by_time(listed, client, tid)
            # Soonest close first, and a cap per run on the model forecasts,
            # so a first pass over a whole tournament spreads over several
            # iterations instead of holding up the next FutureEval check.
            cap = int((os.getenv("REFRESH_MAX_PER_RUN") or "").strip() or 8)
            due, bot.baseline_only = _plan_due(open_questions, spot=mode in SPOT_SCORED_MODES, cap=cap)
            print(
                f"{len(due)} of {len(open_questions)} open questions to forecast now (models capped at {cap}); "
                f"{len(bot.baseline_only)} with the market baseline alone\n"
            )
            bot.skip_previously_forecasted_questions = False
            reports = await bot.forecast_questions(due, return_exceptions=True) if due else []
        elif limit is None:
            reports = []
            for tid in targets[mode]:
                reports += await bot.forecast_on_tournament(tid, return_exceptions=True)
        else:
            open_questions = []
            for tid in targets[mode]:
                open_questions += client.get_all_open_questions_from_tournament(tid)
            chosen = _pick(open_questions, limit)
            kinds = ", ".join(type(q).__name__.replace("Question", "") for q in chosen)
            print(f"Limited to {len(chosen)} of {len(open_questions)} open questions: {kinds}\n")
            reports = await bot.forecast_questions(chosen, return_exceptions=True)

        tracked = cost.current_usage

    # Slow shadows (the agent) run now, after every forecast is published.
    await bot.run_deferred_shadows()
    # Then the Claude Code shadows, which end before the run's deadline.
    await bot.run_claude_code_shadows()

    after = openrouter_usage()
    print(f"\nCost tracked by the library : ${tracked:.4f}")
    if before is not None and after is not None:
        real_cost = after - before
        n = max(1, sum(1 for r in reports if not isinstance(r, BaseException)))
        print(f"Real cost on OpenRouter     : ${real_cost:.4f}  (${real_cost / n:.4f} per question)")
        print(f"Total spent on the key      : ${after:.4f}")

    # log_report_summary raises RuntimeError with the full traceback when
    # everything fails; diagnose() explains the common cases more readably.
    try:
        bot.log_report_summary(reports)
    except RuntimeError:
        pass
    if bot.model_failures:
        failures = ", ".join(f"{name}: {n}" for name, n in sorted(bot.model_failures.items()))
        print(f"Failed or unparsable model answers this run: {failures}")
    return reports


def diagnose(reports: list) -> None:
    """Explains the most common failures in one sentence plus a next step."""
    errors = [r for r in reports if isinstance(r, BaseException)]
    if not errors:
        return

    blob = " ".join(str(e) for e in errors)

    if "allowance" in blob:
        model = "the requested model"
        import re

        m = re.search(r"allowance for model <([^>]+)>", blob)
        if m:
            model = m.group(1)
        print(
            f"\nDIAGNOSIS: your account has no allowance for {model} on the Metaculus proxy."
            "\nThe token is valid and the questions were read; only LLM credit is missing."
            "\n\nTwo ways out:"
            "\n  1. Request the tournament credits: https://forms.gle/aQdYMq9Pisrf1v7d8"
            "\n     They arrive as an OpenRouter key. Put it in OPENROUTER_API_KEY in .env."
            "\n  2. Use your own OpenAI, Anthropic or OpenRouter key in .env."
        )
    elif "402" in blob or "credits" in blob.lower() or "key limit" in blob.lower():
        print(
            "\nDIAGNOSIS: the OpenRouter key is out of credit."
            "\nAsk Metaculus for a top-up, or set OPENROUTER_FALLBACK_KEY to a funded key of your own."
        )
    elif "401" in blob or "Permission" in blob or "authenticat" in blob.lower():
        print(
            "\nDIAGNOSIS: METACULUS_TOKEN was rejected."
            "\nCreate a new one in Settings > My Forecasting Bots > Reveal API Key."
        )
    elif "429" in blob or "rate" in blob.lower():
        print(
            "\nDIAGNOSIS: rate limit reached."
            "\nLower _max_concurrent_questions in bot.py or wait a few minutes."
        )
    else:
        print("\nDIAGNOSIS: unrecognized failure. First full error:\n")
        print(f"  {type(errors[0]).__name__}: {str(errors[0])[:600]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Metaculus forecasting bot")
    parser.add_argument(
        "--mode",
        choices=["test", "tournament", "minibench", "cup", "market_pulse", "animal_futures"],
        default="test",
        help="where to forecast (default: test, the bot testing area)",
    )
    parser.add_argument(
        "--claude-only",
        action="store_true",
        help="use only the Anthropic API (ANTHROPIC_API_KEY) and free sources, never the OpenRouter key",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="submit forecasts to Metaculus (without it, dry run)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help=(
            "how many times to run the forecast step per question (default: 1). "
            "Each sample queries every ensemble model."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="forecast at most N questions, alternating question types. Use it to test cheaply.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    check_env(args.publish)
    if args.claude_only:
        if not os.getenv("ANTHROPIC_API_KEY", "").strip():
            print("--claude-only needs ANTHROPIC_API_KEY.", file=sys.stderr)
            sys.exit(1)
        global FORECAST_MODEL, RESEARCH_MODEL, PARSER_MODEL, MAX_COST_PER_RUN
        os.environ.update(CLAUDE_ONLY)
        FORECAST_MODEL = CLAUDE_ONLY["FORECAST_MODEL"]
        RESEARCH_MODEL = CLAUDE_ONLY["RESEARCH_MODEL"]
        PARSER_MODEL = CLAUDE_ONLY["PARSER_MODEL"]
        # The $5 cap protects the tournament key; eight Claude-only questions
        # cost about that much, and the Anthropic credit has its own limit.
        MAX_COST_PER_RUN = max(MAX_COST_PER_RUN, 15.0)
        print("Claude only: Anthropic API and free sources, no OpenRouter calls.\n")
    else:
        use_fallback_key_if_low()

    print(f"Mode      : {args.mode}")
    print(f"Model     : {FORECAST_MODEL}")
    print(f"Research  : {RESEARCH_MODEL}")
    print(f"Samples   : {args.samples} per question")
    print(f"Tournament: {TOURNAMENT_URLS.get(args.mode, '-')}")
    print()

    reports = asyncio.run(run(args.mode, args.publish, args.samples, args.limit))

    errors = [r for r in reports if isinstance(r, BaseException)]
    ok = len(reports) - len(errors)
    print(f"\nQuestions forecast: {ok}. Failures: {len(errors)}.")
    if ok:
        print("Reports saved in logs/")
    diagnose(reports)


if __name__ == "__main__":
    main()
    # The Anthropic SDK used by the agentic forecaster leaves an idle anyio
    # worker thread (not a daemon) whose stop callback never runs, so the
    # interpreter waits for it forever after main() returns. On 2026-10-09
    # two GitHub runs hung for hours after their last forecast and a question
    # was missed. Everything is written by now: flush and exit explicitly.
    # os._exit skips the exit handlers, so a Claude Code CLI process still
    # alive is stopped here.
    if sys.modules.get("cc_forecaster") is not None:
        try:
            sys.modules["cc_forecaster"].shutdown()
        except Exception:  # noqa: BLE001 - nothing may stop the exit below
            pass
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
