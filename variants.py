"""
The forecast each variant would publish on a question, rebuilt from the
member records production already writes (logs/artifacts/<run>/forecasts.jsonl).
No model calls and no API calls: every variant here is post-processing of the
same recorded answers, so it costs nothing to compute on every question, and
the shadow board (shadow_board.py) scores all of them on every resolved one.

  today                the pool as production publishes it (the titular)
  one_pass             V2: the pooled CDF through the library's standardization once, not twice
  agent_alone          the agent member alone, every question type
  agent_alone_numeric  B2: the agent member alone on numeric and discrete questions, with B2's
                       guards (questions with both bounds closed and counts in integer steps
                       keep today's pool)
  sonnet_alone         the Claude Sonnet member alone, every question type
  widen_1.00           numeric CDFs without the 15% widening
  widen_1.05           numeric CDFs widened 5% instead of 15%
  extremize_1.1        binary pool pushed out by 1.1 in log-odds
  extremize_1.2        binary pool pushed out by 1.2 in log-odds
  agent_weight_2       B1: the agent member counts twice against once for each other member
  binary_conditional   P5: the agent alone on a binary question when its answer says it opened
                       the resolution source and it sits on the same side of 50% as Sonnet

The math is production's own: live_score.pooled_values (the pool as
published), forecast_replay.published_cdf (the numeric CDF, with the knobs
for widening, the passes and weights), bot._logodds_mean and
calibration.apply_platt (extremizing is Platt scaling with B = 0). Names in
brackets (V2, B1, B2, P5) are the measures of livro_caixa.md
(data/resultados_2026-11-29), where each one was chosen.

A variant that needs a record the question does not have (the agent did not
answer as a member, or the answer text is not in the record) raises
Unavailable with the reason; the board counts those apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping

import live_score as ls

GROUPS_ALL = ("binary", "multiple_choice", "numeric+discrete")
NUMERIC = ("numeric+discrete",)
BINARY = ("binary",)
# Mechanisms (livro_caixa.md, 4.4): levers of one mechanism are substitutes,
# so the board promotes one challenger per mechanism at a time.
BOLDNESS = "binary boldness"  # log-odds, extremizing, the agent's weight, P5
WIDTH = "numeric width"  # widening, B2 (the width the agent picks per question)
STANDARDIZATION = "cdf standardization"  # V2
MC_POOL = "multiple choice pool"  # no lever of its own measured yet
# Who answers, or with what weight, acts on a different mechanism in each
# question group: on binaries it is the boldness of the pool (the agent's
# weight and P5 are listed there), on numeric and discrete questions the
# width ("on the numeric ones B1 is the same mechanism as B2", 4.3).
MEMBER_MIX = {"binary": BOLDNESS, "multiple_choice": MC_POOL, "numeric+discrete": WIDTH}
AGENT_PREFIXES = ("agent/", "claudecode-agent/")
# The record field that would carry the member's answer text. bot._record does
# not write it yet, so binary_conditional is unavailable on every question
# until it does (livro_caixa.md, 5.2).
TEXT_KEY = "text"
OPENED = "(opened: yes)"
# Questions published before this day (UTC) are the ones that chose the
# variants below, or were read with them: every measure behind them, taken
# from 14/11 to 25/11, used live questions of R3, R4 and the Fall the bot
# forecast by 2026-11-14, and replays. The board keeps them out of each
# variant's verdict.
SELECTION_END = "2026-11-15"


class Unavailable(Exception):
    """The question lacks a record the variant needs; the message says which."""


@dataclass
class Case:
    """One resolved question with the records behind the forecast the bot published."""

    project: str
    row: dict  # live_score.load_round: type, outcome, post_json, published_at, published
    question: object  # forecast_replay.question_object(row)
    integer: bool  # integer steps on count questions, as production (live_score.counts_in_steps)
    members: dict[str, object]  # model -> recorded forecast, the published pool's members
    shadows: dict[str, object] = field(default_factory=dict)  # the same run's shadows
    texts: dict[str, str] = field(default_factory=dict)  # model -> answer text, when the record has one

    @property
    def kind(self) -> str:
        return self.row["type"]

    @property
    def group(self) -> str:
        return ls.group_of(self.kind)


@dataclass(frozen=True)
class Variant:
    name: str
    # One challenger per mechanism is promoted at a time (livro_caixa.md, 4.4):
    # one name, or a name for each question group it changes.
    mechanism: str | Mapping[str, str]
    cost: str  # "free": computed from records already written; "paid": needs a model call
    tau: float  # sd of the skeptical prior on its gain, points per question (shadow_board.posterior)
    groups: tuple[str, ...]  # the question groups it changes; scored, and judged, on each apart
    clean_since: str  # UTC date: questions published from then on did not choose it
    build: Callable[[Case], Awaitable[list[float]]]
    what: str

    def mechanism_in(self, group: str) -> str:
        return self.mechanism if isinstance(self.mechanism, str) else self.mechanism[group]


def is_agent(model: str) -> bool:
    return model.startswith(AGENT_PREFIXES)


def agent_member(case: Case) -> str:
    """The agent among the published members."""
    found = [m for m in case.members if is_agent(m)]
    if not found:
        raise Unavailable("the agent is not a member")
    return found[0]


def sonnet_member(case: Case) -> str:
    """The Claude Sonnet member (the briefing seat), whatever its version or route."""
    found = [m for m in case.members if "claude-sonnet" in m and not is_agent(m)]
    if not found:
        raise Unavailable("no Claude Sonnet member")
    return found[0]


def _points(forecasts) -> list[list[tuple[float, float]]]:
    return [[tuple(p) for p in f] for f in forecasts]


async def _pool(case: Case, forecasts: list) -> list[float]:
    """Production's pool of these forecasts on this question (one forecast: production's one-member path)."""
    return await ls.pooled_values(forecasts, case.row, case.question, case.integer)


async def today(case: Case) -> list[float]:
    return await _pool(case, list(case.members.values()))


async def one_pass(case: Case) -> list[float]:
    import forecast_replay as fr

    cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer, one_pass=True)
    return [float(x) for x in cdf]


async def agent_alone(case: Case) -> list[float]:
    return await _pool(case, [case.members[agent_member(case)]])


def b2_guarded(case: Case) -> bool:
    """
    The questions B2 leaves to today's pool: both bounds closed (the agent
    alone lost -5.02 in 6 of them) and counts in integer steps (-2.75 in 3),
    the guards the review of B2 set (livro_caixa.md, 4.3;
    resultados_2026-11-24/pool/revisao_b2.md). Steps are the ones production
    gives a count question, case.integer (live_score.counts_in_steps).
    """
    q = case.question
    both_closed = not getattr(q, "open_lower_bound", True) and not getattr(q, "open_upper_bound", True)
    return both_closed or case.integer


async def agent_alone_numeric(case: Case) -> list[float]:
    # The agent is required on guarded questions too, so B2 is read on the
    # questions it was measured on: those with the agent as a member.
    agent = agent_member(case)
    if b2_guarded(case):
        return await today(case)
    return await _pool(case, [case.members[agent]])


async def sonnet_alone(case: Case) -> list[float]:
    return await _pool(case, [case.members[sonnet_member(case)]])


def widened(k: float) -> Callable[[Case], Awaitable[list[float]]]:
    async def build(case: Case) -> list[float]:
        import forecast_replay as fr

        cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer, widen=k)
        return [float(x) for x in cdf]

    return build


def extremized(k: float) -> Callable[[Case], Awaitable[list[float]]]:
    async def build(case: Case) -> list[float]:
        from calibration import apply_platt

        _, p = await today(case)
        q = apply_platt(p, k, 0.0)
        return [1 - q, q]

    return build


async def agent_weight_2(case: Case) -> list[float]:
    import forecast_replay as fr

    agent = agent_member(case)
    models = list(case.members)
    weights = [2 if m == agent else 1 for m in models]
    if case.kind in ("binary", "multiple_choice"):
        # Counting the agent twice in production's pool: the weighted mean in
        # log-odds (binary) or of the probabilities (multiple choice).
        return await _pool(case, [case.members[m] for m, w in zip(models, weights) for _ in range(w)])
    # On numeric questions production pools by the pointwise median, which
    # with the agent counted twice would be the agent alone; the measure B1
    # used the weighted pointwise mean of the CDFs.
    cdf = await fr.published_cdf(
        _points(case.members[m] for m in models), case.question, integer=case.integer, weights=weights
    )
    return [float(x) for x in cdf]


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


async def binary_conditional(case: Case) -> list[float]:
    agent, sonnet = agent_member(case), sonnet_member(case)
    text = case.texts.get(agent)
    if not text:
        raise Unavailable("no answer text in the agent's record")
    a, s = float(case.members[agent]), float(case.members[sonnet])
    # The agent's first line names the resolution source and says whether it
    # opened it (agent_forecaster.py); exactly 50% is on neither side.
    if OPENED in first_line(text).lower() and (a - 0.5) * (s - 0.5) > 0:
        return await _pool(case, [case.members[agent]])
    return await today(case)


TODAY = Variant("today", "titular", "free", 0.0, GROUPS_ALL, SELECTION_END, today,
                "the pool as production publishes it")

# tau: 0.5 for a parameter, a weight or a fixed post-processing step, where the
# 39 measured levers spread by 0 to 0.46 points per question beyond their
# measurement error (livro_caixa.md, 3.4); 1 for a change of who answers
# (members, the agent alone), the class of the agent and the model swaps.
VARIANTS = (
    TODAY,
    Variant("one_pass", STANDARDIZATION, "free", 0.5, NUMERIC, SELECTION_END, one_pass,
            "V2: the pooled CDF passes the library's standardization once"),
    Variant("agent_alone", MEMBER_MIX, "free", 1.0, GROUPS_ALL, SELECTION_END, agent_alone,
            "the agent member alone"),
    Variant("agent_alone_numeric", WIDTH, "free", 1.0, NUMERIC, SELECTION_END, agent_alone_numeric,
            "B2: the agent member alone on numeric and discrete questions, with the guards"),
    Variant("sonnet_alone", MEMBER_MIX, "free", 1.0, GROUPS_ALL, SELECTION_END, sonnet_alone,
            "the Claude Sonnet member alone"),
    Variant("widen_1.00", WIDTH, "free", 0.5, NUMERIC, SELECTION_END, widened(1.0),
            "member CDFs without the 15% widening"),
    Variant("widen_1.05", WIDTH, "free", 0.5, NUMERIC, SELECTION_END, widened(1.05),
            "member CDFs widened 5%"),
    Variant("extremize_1.1", BOLDNESS, "free", 0.5, BINARY, SELECTION_END, extremized(1.1),
            "the binary pool times 1.1 in log-odds"),
    Variant("extremize_1.2", BOLDNESS, "free", 0.5, BINARY, SELECTION_END, extremized(1.2),
            "the binary pool times 1.2 in log-odds"),
    Variant("agent_weight_2", MEMBER_MIX, "free", 0.5, GROUPS_ALL, SELECTION_END, agent_weight_2,
            "B1: the agent member weighs 2 against 1"),
    # The rule for P5 (REGRA_BINARIAS_AO_VIVO.md, 29/11) was written before any
    # score of a binary forecast from 21/11 on, when the agent became a member.
    Variant("binary_conditional", BOLDNESS, "free", 1.0, BINARY, "2026-11-21", binary_conditional,
            "P5: the agent alone when it opened the source and agrees on the side"),
)
BY_NAME = {v.name: v for v in VARIANTS}
