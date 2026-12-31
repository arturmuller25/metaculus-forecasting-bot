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
  narrow_market_0.69   S1: price questions on crypto, commodities, FX, bonds and retail prices
                       (not stocks or indices) widened 0.69 instead of 1.15
  volatility_width     the close of one stock, ETF or stock index: our median with a lognormal
                       width from the EWMA volatility known the day before the forecast
  extremize_by_content S2: the binary pool pushed out by content (events 1.5, numeric
                       thresholds 1.7, sports 0.7)
  politics_platt       A4.3: politics binaries, logit p' = -0.2 + 1.2 logit p
  members_pool         with AGENT_ALONE, the pool of every member that answered, benched ones
                       included, in place of the agent published alone; only on those questions

AGENT_ALONE (bot.py) publishes an Opus agent's answer alone: its record is
then the only "member" one and the members left out are recorded as
"benched". `today` pools the member records, so it is what was published
either way. The variants that choose who answers (the agent or Sonnet alone,
B1, B2, P5) read every member that answered, benched ones included, and where
they fall back to a pool it is that one; on questions before AGENT_ALONE
nothing changes for them. The other variants change today's forecast, the
agent alone where it was published alone.
  market_anchor        a binary question's equivalent Polymarket or Kalshi contract at the
                       time of our forecast, recalibrated by domain and horizon, mixed half
                       and half in log-odds with our pool (market_anchor.py, from its cache)
  implied_vol_width    the close of one stock, ETF or index: our median with a lognormal width
                       from the option-implied volatility recorded when we forecast (implied_vol.py)
  core_0.9_w0.5        numeric CDFs narrowed by 0.9 around the median, mixed half and half with
                       the published one (narrow core, guarded tails)
  shrink_0.85          the binary forecast pulled toward 50% by 0.85 in log-odds (GJP, G4)
  clip_0.05            the binary forecast kept between 5% and 95% (GJP, G5)
  open_tail_2pct       at least 2% of the mass beyond each open bound (nostreambot)
  stretch_1.5_cap10    the binary forecast times 1.5 in log-odds, not past 10% or 90% (Pirohuni)
  release_narrow_0.7   official statistical releases (inflation, GDP, unemployment...): member CDFs
                       at 0.7 of the width production uses
  mc_flat_names_0.8    multiple choice between names (not number or date ranges), each option to
                       the power 0.8

The base. A variant that adds one step to the forecast, or changes who
answers, is built on what production publishes now, the titulars given to the
board (CURRENT, publishing): widened 1.05 and times 1.1 in log-odds since
2026-12-09. Until 2026-12-30 it was built on the pool of November (1.15 and
1.0) while the titular it was compared with had the new width, so its row
mixed the idea with the width: narrow_market_0.69 looked weaker than it is and
core_0.9_w0.5 stronger. Variants that set the width or the stretch themselves
(widen_*, one_pass, extremize_*, stretch_1.5_cap10, shrink_0.85) replace that
step and start from the pool. `today` stays the pool of November: it is what
production published then, and the assembly proof needs it.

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

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Awaitable, Callable, Iterator, Mapping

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
MARKET = "market anchor"  # a prediction market's price mixed into the binary pool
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
# variant's verdict, except where the outcome came later (LIST_FIXED).
SELECTION_END = "2026-11-15"
# The list was fixed on 2026-11-29 at 22:01 in Brasilia, 2026-11-30 in UTC:
# an outcome entered on Metaculus after that day was read by none of the
# measures that chose the first variants, whenever the question was published.
LIST_FIXED = "2026-11-30"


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
    data: dict[str, dict] = field(default_factory=dict)  # model -> the same run's "data" record (implied_vol.MODEL)
    # Members that answered and were left out because the agent was published
    # alone (AGENT_ALONE): recorded as "benched" (live_score.pick_benched).
    # Last, so the fields before keep their places.
    benched: dict[str, object] = field(default_factory=dict)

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
    # The last UTC day whose outcomes were read when the variant was chosen,
    # where it is not clean_since. Outcomes entered later are clean too.
    chosen_on: str = ""

    @property
    def read_until(self) -> str:
        return self.chosen_on or self.clean_since

    def mechanism_in(self, group: str) -> str:
        return self.mechanism if isinstance(self.mechanism, str) else self.mechanism[group]


def is_agent(model: str) -> bool:
    return model.startswith(AGENT_PREFIXES)


def answered(case: Case) -> dict[str, object]:
    """
    Every member that answered: the published ones and, when the agent was
    published alone, the benched ones. Before AGENT_ALONE, the members.
    """
    return {**case.members, **case.benched}


def agent_member(case: Case) -> str:
    """The agent among the members that answered."""
    found = [m for m in answered(case) if is_agent(m)]
    if not found:
        raise Unavailable("the agent is not a member")
    return found[0]


def sonnet_member(case: Case) -> str:
    """The Claude Sonnet member (the briefing seat), whatever its version or route, benched or not."""
    found = [m for m in answered(case) if "claude-sonnet" in m and not is_agent(m)]
    if not found:
        raise Unavailable("no Claude Sonnet member")
    return found[0]


def _points(forecasts) -> list[list[tuple[float, float]]]:
    from numeric_cdf import Floored, floor_of

    # A member's floor (numeric_cdf.Floored) travels with its points.
    return [Floored([tuple(p) for p in f], floor_of(f)) for f in forecasts]


# What production publishes now, per question group: the titulars in the order
# they were promoted (publishing sets it, from the board's --titular). Empty:
# today's pool, as until 2026-11-29.
CURRENT: dict[str, tuple[str, ...]] = {}
# While a titular is being built, the ones promoted before it: a promoted
# variant that is itself a step on the forecast stands on those.
_BELOW: ContextVar[tuple[str, ...] | None] = ContextVar("below", default=None)
# Titulars about who answers, not about what is done to the answer: they have
# no part in the forecast of other members.
_WHO_ANSWERS = frozenset({"agent_alone", "agent_alone_numeric", "sonnet_alone", "agent_weight_2", "binary_conditional",
                          "members_pool"})


@contextmanager
def publishing(chains: Mapping[str, tuple[str, ...]]) -> Iterator[None]:
    """The titulars of each group while the block runs."""
    kept = dict(CURRENT)
    CURRENT.clear()
    CURRENT.update(chains)
    try:
        yield
    finally:
        CURRENT.clear()
        CURRENT.update(kept)


def _titulars(case: Case) -> tuple[str, ...]:
    below = _BELOW.get()
    return tuple(CURRENT.get(case.group, ())) if below is None else below


async def _on(variant: "Variant", case: Case, below: tuple[str, ...]) -> list[float]:
    token = _BELOW.set(below)
    try:
        return await variant.build(case)
    finally:
        _BELOW.reset(token)


async def build(variant: "Variant", case: Case) -> list[float]:
    """The variant's forecast on this question: over every titular when it is a challenger, over the earlier ones when it is one."""
    chain = tuple(CURRENT.get(case.group, ()))
    return await _on(variant, case, chain[: chain.index(variant.name)] if variant.name in chain else chain)


async def current(case: Case) -> list[float]:
    """The forecast production publishes now from this question's records."""
    chain = _titulars(case)
    return await (_on(BY_NAME[chain[-1]], case, chain[:-1]) if chain else today(case))


async def _pool(case: Case, forecasts: list) -> list[float]:
    """What production would publish from these forecasts: their pool, with the steps it applies now (width, stretch)."""
    token = _BELOW.set(tuple(n for n in _titulars(case) if n not in _WHO_ANSWERS))
    try:
        return await current(replace(case, members={str(k): f for k, f in enumerate(forecasts)}, benched={}))
    finally:
        _BELOW.reset(token)


def _width(case: Case) -> float:
    """The widening of member CDFs in production now."""
    return next((float(n[6:]) for n in reversed(_titulars(case)) if n.startswith("widen_")), 1.15)


async def today(case: Case) -> list[float]:
    # The member records are the published forecast's: the pool before
    # AGENT_ALONE, and the agent alone on the questions it was published alone.
    return await ls.pooled_values(list(case.members.values()), case.row, case.question, case.integer)


async def _answered_pool(case: Case) -> list[float]:
    """The pool of every member that answered: the published one before AGENT_ALONE."""
    return await _pool(case, list(answered(case).values()))


async def members_pool(case: Case) -> list[float]:
    if not case.benched:
        raise Unavailable("no member benched: the same forecast as today")
    return await _answered_pool(case)


async def one_pass(case: Case) -> list[float]:
    import forecast_replay as fr

    cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer, one_pass=True)
    return [float(x) for x in cdf]


async def agent_alone(case: Case) -> list[float]:
    return await _pool(case, [answered(case)[agent_member(case)]])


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
        return await _answered_pool(case)
    return await _pool(case, [answered(case)[agent]])


async def sonnet_alone(case: Case) -> list[float]:
    return await _pool(case, [answered(case)[sonnet_member(case)]])


# NUMERIC_POOL_PASSES=1 in production from this day (the one_pass titular).
ONE_PASS_SINCE = "2026-11-30"


def _one_pass_then(case: Case) -> bool:
    """Whether production pooled this question's numeric CDF with one standardization pass."""
    from datetime import datetime, timezone

    since = datetime.fromisoformat(ONE_PASS_SINCE).replace(tzinfo=timezone.utc).timestamp()
    return case.row["published_at"] >= since


def widened(k: float) -> Callable[[Case], Awaitable[list[float]]]:
    # The passes follow production's (one from ONE_PASS_SINCE on), so a
    # width variant changes the width alone; widen_1.05 became the numeric
    # titular after one_pass on 2026-12-09 and has to rebuild what was
    # published with both.
    async def build(case: Case) -> list[float]:
        import forecast_replay as fr

        cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer, widen=k,
                                     one_pass=_one_pass_then(case))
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
    everyone = answered(case)
    models = list(everyone)
    weights = [2 if m == agent else 1 for m in models]
    if case.kind in ("binary", "multiple_choice"):
        # Counting the agent twice in production's pool: the weighted mean in
        # log-odds (binary) or of the probabilities (multiple choice).
        return await _pool(case, [everyone[m] for m, w in zip(models, weights) for _ in range(w)])
    # On numeric questions production pools by the pointwise median, which
    # with the agent counted twice would be the agent alone; the measure B1
    # used the weighted pointwise mean of the CDFs.
    cdf = await fr.published_cdf(
        _points(everyone[m] for m in models), case.question, integer=case.integer, weights=weights,
        widen=_width(case), one_pass=_one_pass_then(case),
    )
    return [float(x) for x in cdf]


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


async def binary_conditional(case: Case) -> list[float]:
    agent, sonnet = agent_member(case), sonnet_member(case)
    text = case.texts.get(agent)
    if not text:
        raise Unavailable("no answer text in the agent's record")
    everyone = answered(case)
    a, s = float(everyone[agent]), float(everyone[sonnet])
    # The agent's first line names the resolution source and says whether it
    # opened it (agent_forecaster.py); exactly 50% is on neither side.
    if OPENED in first_line(text).lower() and (a - 0.5) * (s - 0.5) > 0:
        return await _pool(case, [everyone[agent]])
    return await _answered_pool(case)


# ---------------------------------------------------------------------------
# Shadows of 2026-12-02 (data/resultados_2026-12-02): none passed its rule, so
# they are judged only on questions published from 2026-12-03 on.
# ---------------------------------------------------------------------------

# S1 (condicionais/RESULTADO.md): price questions on assets other than stocks,
# ETFs and stock indices, classified by title.
_ASSET = re.compile(
    r"\b(bitcoin|BTC|zcash|ZEC|ethereum|ETH|solana|crypto|fear (&|and) greed|futures|brent|WTI|wheat|corn|"
    r"soybeans?|gold|silver|copper|natural gas|USD/[A-Z]{3}|[A-Z]{3}/[A-Z]{3}|exchange rate|reference rate|"
    r"d[oó]lar|riesgo pa[ií]s|country risk|bond|treasury yield|gasoline|gas price|spark spread|eggs?|"
    r"freight rate|outperform|underperform)\b", re.I)
_LEVEL = re.compile(r"\b(price|close|closing|settle|settlement|rate|level|value|index|be on|at the close|inflow)\b", re.I)
_NOT_LEVEL = re.compile(r"\b(how many|report as|weekly|inventor|supply|demand|CPI|inflation)\b", re.I)
_DIRECT = re.compile(r"\b(outperform|underperform|spark spread)\b", re.I)


def is_market_other(title: str) -> bool:
    """A price of an asset that is not a stock, an ETF or a stock index."""
    return bool(_DIRECT.search(title) or (_ASSET.search(title) and _LEVEL.search(title) and not _NOT_LEVEL.search(title)))


async def narrow_market(case: Case) -> list[float]:
    import forecast_replay as fr

    if not is_market_other(case.row.get("title", "")):
        return await current(case)
    cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer, widen=0.69,
                                 one_pass=_one_pass_then(case))
    return [float(x) for x in cdf]


# 2026-12-31 (resultados_2026-12-31/codigo_aberto/codigo-a.md, 2.3): on 20
# resolved official releases three quarters of the outcomes fell in the middle
# half of our curve, and 0.7 of the width gained 7.2 per question [+2.5; +11.1]
# where it cost 14.4 on the other 240. The group was found by looking at
# eleven, where luck of that size shows up about 40% of the time, and it falls
# to 2.1 [-9.5; +11.0] on the 7 since 2026-11-14: only later outcomes count,
# and not before 20 of them.
_RELEASE = re.compile(
    r"\b(cpi|hicp|consumer price|inflation|ipca|ppi|pce|corporate goods|gdp|unemployment|payrolls?|retail sales|"
    r"industrial production|pmi|trade balance|housing starts|jobless|home sales|exports|imports)\b", re.I)


def is_release(title: str) -> bool:
    """An official economic release that comes out once, against a consensus."""
    return bool(_RELEASE.search(title))


async def release_narrow(case: Case) -> list[float]:
    import forecast_replay as fr

    if not is_release(case.row.get("title", "")):
        return await current(case)
    cdf = await fr.published_cdf(_points(case.members.values()), case.question, integer=case.integer,
                                 widen=0.7 * _width(case), one_pass=_one_pass_then(case))
    return [float(x) for x in cdf]


# S2 (condicionais/RESULTADO.md, H3a): binary boldness by content.
_SPORT = re.compile(r"\b(beat|World Series|semi-final|penalty shootout|MVP|passing yards|Nations League|"
                    r"Rugby League|IIHF|weigh-off|Thursday Night Football|Red Wings|Lions)\b", re.I)
_THRESHOLD = re.compile(r"\b(exceed|above|below|at least|more than|or higher|or more|under|fewer|greater than|"
                        r"weaker than|record closing high|new low|reach \$|account for more)\b", re.I)
_YEARS_AND_DATES = re.compile(r"\b(19|20)\d\d\b|\b\d{1,2}([" + chr(0x2013) + r"-]\d{1,2})?,? 20\d\d")
CONTENT_K = {"sport": 0.7, "threshold": 1.7, "event": 1.5}


def binary_content(title: str) -> str:
    if _SPORT.search(title) and "Trump" not in title:
        return "sport"
    if _THRESHOLD.search(title) and re.search(r"\d", _YEARS_AND_DATES.sub("", title)):
        return "threshold"
    return "event"


async def extremize_by_content(case: Case) -> list[float]:
    from calibration import apply_platt

    _, p = await today(case)
    q = apply_platt(p, CONTENT_K[binary_content(case.row.get("title", ""))], 0.0)
    return [1 - q, q]


# A4.3 (data/resultados_2026-12-03/calibracao_binarias): on politics binaries,
# logit p' = -0.2 + 1.2 logit p, the external values for politics (Halawi
# 2024), toward No and away from 50%. Passed its rule on the pool (+2.95,
# 90% interval +0.84 to +4.85, n=51), but only on rounds 1 to 4; about zero
# on round 5 and the Fall. Politics as the leaders' classifier decides it
# (data/resultados_2026-12-02/lideres/scripts/classify.py): the first rule
# that matches wins, and a sport by binary_content is never politics.
def _words(pattern: str) -> str:
    return r"\b(?:" + pattern + r")\b"


_DOMAIN_RULES = [
    ("market", _words(r"stock|share price|closing share price|closing price|close at|close (?:above|below)|settle above|"
                      r"S&P|Nasdaq|Dow Jones|Ibovespa|Nikkei|FTSE|DAX|Bitcoin|BTC|Ethereum|crypto|Solana|XRP|Zcash|"
                      r"exchange rate|Treasury|futures|Brent|WTI|VIX|VVIX|market cap|Fear & Greed|ETF|[A-Z]{3,4}\d|"
                      r"gas price|price of regular|holdings")),
    ("sport", _words(r"NFL|NBA|NHL|MLB|Premier League|Champions League|La Liga|Serie A|Bundesliga|World Cup|Grand Prix|"
                     r"F1|Formula 1|ATP|WTA|UFC|Super Bowl|playoff|PGA|cricket|rugby|marathon|Olympic|FIS|ski|chess|"
                     r"darts|Lions|Bears|Cowboys|Eagles|fight|IIHF|nine-dart")),
    ("ai", _words(r"AI(?!-)|OpenAI|Anthropic|Claude|GPT|Gemini|Grok|Qwen|Qwen4|DeepSeek|LLM|Arena|TOP500|exascale|"
                  r"Nvidia|SpaceX|Falcon 9|Tesla|Robotaxi|Lovable|Perplexity")),
    ("politics", _words(r"elected|election|elections|vote|votes|voters|ballot|ballots|poll|polling|approval|parliament|"
                        r"president|presidential|prime minister|government|senate|congress|congressional|minister|"
                        r"party|coalition|referendum|impeach|Trump|Putin|Zelenskyy|Supreme Court|court|convicted|"
                        r"trial|bill|sanctions|treaty|ceasefire|war|military|NATO|Iran|Israel|Ukraine|Russia|tariff|"
                        r"executive order|resign|cabinet|European Council|governor|gubernatorial|debate|Bundestag|"
                        r"Dewan Rakyat|candidate|donor|judges|Senate|Congress|concede")),
]


def is_politics(title: str) -> bool:
    for name, pattern in _DOMAIN_RULES:
        if re.search(pattern, title or ""):
            return name == "politics" and binary_content(title) != "sport"
    return False


async def politics_platt(case: Case) -> list[float]:
    from calibration import apply_platt

    if not is_politics(case.row.get("title", "")):
        return await current(case)
    _, p = await today(case)
    q = apply_platt(p, 1.2, -0.2)
    return [1 - q, q]


# Volatility width (r5_autopsia/VERIFICACAO_volatilidade.md): on the close of
# one stock, ETF or stock index, our median with the width of the EWMA daily
# volatility known the day before the forecast, lognormal, no widening.
_INDICES = {
    "ibovespa": "^BVSP", "nasdaq composite": "^IXIC", "nasdaq-100": "^NDX", "nasdaq 100": "^NDX",
    "s&p 500": "^GSPC", "dow jones": "^DJI", "kospi": "^KS11", "bist 100": "XU100.IS", "nikkei": "^N225",
    "hang seng": "^HSI", "ftse 100": "^FTSE", "dax": "^GDAXI", "cac 40": "^FCHI", "euro stoxx 50": "^STOXX50E",
}
_STOCK_CLOSE = re.compile(r"\b(clos(e|ing)|share price|stock price)\b", re.I)
_TICKER = re.compile(r"\(([A-Z][A-Z0-9.]{0,9})\)")
_MONTH = r"(January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE_DMY = re.compile(r"\b(\d{1,2}) " + _MONTH + r",? (20\d\d)\b")
_DATE_MDY = re.compile(r"\b" + _MONTH + r" (\d{1,2}),? (20\d\d)\b")
MIN_CLOSES = 60


def stock_symbol(title: str) -> str | None:
    """The Yahoo symbol of the one stock, ETF or index whose close the question asks, or None."""
    if not _STOCK_CLOSE.search(title) or is_market_other(title) or _NOT_LEVEL.search(title):
        return None
    low = title.lower()
    found = [sym for name, sym in _INDICES.items() if name in low]
    tickers = _TICKER.findall(title)
    if len(found) + len(tickers) != 1:
        return None  # none, or a comparison of two
    if found:
        return found[0]
    t = tickers[0]
    return t + ".SA" if re.fullmatch(r"[A-Z]{4}\d{1,2}", t) else t  # B3 tickers trade on Yahoo with .SA


def target_day(case: Case):
    from datetime import date, datetime

    title = case.row.get("title", "")
    months = {m: i for i, m in enumerate(_MONTH[1:-1].split("|"), start=1)}
    days = [date(int(y), months[m], int(d)) for d, m, y in _DATE_DMY.findall(title)]
    days += [date(int(y), months[m], int(d)) for m, d, y in _DATE_MDY.findall(title)]
    if days:
        return max(days)
    when = (case.row["post_json"].get("question") or {}).get("scheduled_resolve_time")
    if not when:
        raise Unavailable("no target date")
    return datetime.fromisoformat(when.replace("Z", "+00:00")).date()


def _median_of(cdf: list[float], question) -> float:
    import numpy as np
    from types import SimpleNamespace

    from forecasting_tools import NumericDistribution

    arr = np.asarray(cdf, dtype=float)
    i = int(np.searchsorted(arr, 0.5))
    if i == 0 or i >= len(arr):
        raise Unavailable("median outside the range")
    loc = (i - 1 + (0.5 - arr[i - 1]) / (arr[i] - arr[i - 1])) / (len(arr) - 1)
    axis = SimpleNamespace(lower_bound=question.lower_bound, upper_bound=question.upper_bound,
                           zero_point=question.zero_point)
    return float(NumericDistribution._cdf_location_to_nominal_location(axis, loc))


def _mixture_quantile(p: float, s: float, wide: float = 1.85, weight: float = 0.75) -> float:
    """The p quantile of weight*N(0, s) + (1-weight)*N(0, wide*s), by bisection."""
    from statistics import NormalDist

    z = NormalDist()
    lo, hi = -12 * wide * s, 12 * wide * s
    for _ in range(100):
        mid = (lo + hi) / 2
        if weight * z.cdf(mid / s) + (1 - weight) * z.cdf(mid / (wide * s)) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


async def volatility_width(case: Case, mixture: bool = False) -> list[float]:
    import math
    from datetime import datetime, timedelta, timezone
    from statistics import NormalDist

    import numpy as np

    import forecast_replay as fr
    import market_baseline as mb

    symbol = stock_symbol(case.row.get("title", ""))
    if symbol is None:
        return await current(case)
    as_of = datetime.fromtimestamp(case.row["published_at"], timezone.utc).date() - timedelta(days=1)
    try:
        bars = mb._upto(mb.yahoo_bars(symbol), as_of)
    except Exception as exc:  # noqa: BLE001 - a symbol Yahoo does not know
        raise Unavailable(f"no Yahoo series for {symbol} ({type(exc).__name__})") from exc
    closes = [b.close for b in bars if b.close > 0]
    if len(closes) < MIN_CLOSES:
        raise Unavailable(f"{symbol}: {len(closes)} closes before the forecast")
    moves = [math.log(b / a) for a, b in zip(closes, closes[1:])]
    sigma = float(mb._ewma_vol(np.array(moves))[-1])
    h = mb._trading_days(as_of, target_day(case))  # NYSE trading days
    if h < 1:
        raise Unavailable("target day not after the forecast")
    m = _median_of(await current(case), case.question)
    z = NormalDist()
    s = sigma * math.sqrt(h)
    if mixture:
        pts = [(p / 100, m * math.exp(_mixture_quantile(p / 100, s))) for p in mb.PERCENTILES]
    else:
        pts = [(p / 100, m * math.exp(z.inv_cdf(p / 100) * s)) for p in mb.PERCENTILES]
    cdf = await fr.published_cdf([pts], case.question, integer=case.integer, widen=1.0)
    return [float(x) for x in cdf]


async def lognormal_mix(case: Case) -> list[float]:
    return await volatility_width(case, mixture=True)


# ---------------------------------------------------------------------------
# Shadows of 2026-12-03 (data/resultados_2026-12-03/mercado_e_opcoes/REGRA.md,
# fixed before any score): judged on questions published from 2026-12-04 on.
# ---------------------------------------------------------------------------


async def market_anchor(case: Case) -> list[float]:
    import market_anchor as ma

    _, p = await current(case)
    try:
        q = ma.anchored(case.row["post_id"], case.row["published_at"], case.row.get("title", ""), p)
    except ma.NoSearch as why:
        raise Unavailable(f"no market search recorded ({why})") from why
    if q is None:  # searched: no equivalent contract with a price at our forecast
        return [1 - p, p]
    return [1 - q, q]


async def implied_vol_width(case: Case) -> list[float]:
    import math
    from datetime import datetime, timezone
    from statistics import NormalDist

    import forecast_replay as fr
    import implied_vol
    import market_baseline as mb

    if stock_symbol(case.row.get("title", "")) is None:
        return await current(case)
    record = case.data.get(implied_vol.MODEL) or {}
    iv = record.get("iv")
    if not iv or iv <= 0:
        raise Unavailable("no implied volatility recorded")
    forecast_day = datetime.fromtimestamp(case.row["published_at"], timezone.utc).date()
    days = (target_day(case) - forecast_day).days
    if days < 1:
        raise Unavailable("target day not after the forecast")
    width = float(iv) * math.sqrt(days / 365)
    m = _median_of(await current(case), case.question)
    z = NormalDist()
    pts = [(p / 100, m * math.exp(z.inv_cdf(p / 100) * width)) for p in mb.PERCENTILES]
    cdf = await fr.published_cdf([pts], case.question, integer=case.integer, widen=1.0)
    return [float(x) for x in cdf]


# ---------------------------------------------------------------------------
# Shadows of 2026-12-03, from the audit of discarded ideas
# (data/resultados_2026-12-03/auditoria_descartes) and the Good Judgment
# Project data (data/acervo_outras/gjp/APRENDIZADOS.md): judged on questions
# published from 2026-12-04 on.
# ---------------------------------------------------------------------------


def _pmf(cdf):
    import numpy as np

    return np.diff(np.concatenate([[0.0], cdf, [1.0]]))


def narrowed_core(cdf: list[float], k: float, w: float, open_lower: bool, open_upper: bool) -> list[float]:
    """
    The published CDF narrowed around its median by k on the question's 0 to 1
    axis, each inner bucket kept at no less than the published CDF's smallest
    inner mass, then mixed with the published CDF at weight w (narrow core,
    guarded tails). The transform of ideias_estatistica_contas/numericas.py
    (data/resultados_2026-11-29), where k 0.9 and w 0.5 gained +0.92 per
    question (90% interval +0.56 to +1.28, n=79) on the pool, and the loss on
    any question is bounded by 50 ln(w). A closed bound keeps no mass outside.
    """
    import numpy as np

    c = np.asarray(cdf, float)
    L = len(c)
    xs = np.linspace(0, 1, L)
    published = _pmf(c)
    floor = float(np.min(published[1:-1])) if L > 2 else 0.0
    med = float(np.interp(0.5, c, xs)) if c[0] < 0.5 < c[-1] else (0.0 if c[0] >= 0.5 else 1.0)
    g = np.interp(med + (xs - med) / k, xs, c, left=c[0], right=c[-1])
    pm = _pmf(g)
    pm[1:-1] = np.maximum(pm[1:-1], floor)
    if not open_lower:
        pm[0] = 0.0
    if not open_upper:
        pm[-1] = 0.0
    pm = (1 - w) * pm / pm.sum() + w * published
    return [float(x) for x in np.cumsum(pm / pm.sum())[:-1]]


def core_tail(k: float, w: float) -> Callable[[Case], Awaitable[list[float]]]:
    async def build(case: Case) -> list[float]:
        q = case.question
        return narrowed_core(await current(case), k, w, getattr(q, "open_lower_bound", True),
                             getattr(q, "open_upper_bound", True))

    return build


def clipped(edge: float) -> Callable[[Case], Awaitable[list[float]]]:
    """
    The binary forecast kept within edge and 1 - edge. In the GJP data, cutting
    at 5% and 95% cost the superforecasters 0.0018 in log score and gained the
    ordinary forecasters 0.031 (APRENDIZADOS.md, G5).
    """

    async def build(case: Case) -> list[float]:
        _, p = await current(case)
        q = min(max(p, edge), 1 - edge)
        return [1 - q, q]

    return build


# ---------------------------------------------------------------------------
# Shadows of 2026-12-03 from open-source bots
# (data/acervo_outras/codigo_aberto/INSPIRACAO.md, ideas 7 and 9): judged on
# questions published from 2026-12-04 on.
# ---------------------------------------------------------------------------


def open_tail_floor(cdf: list[float], m: float, open_lower: bool, open_upper: bool) -> list[float]:
    """
    At least m of the mass beyond each open bound, the inner buckets scaled
    down to make room; closed bounds and tails already at m or more are kept.
    nostreambot measured +33 points over 334 questions with m = 0.02.
    """
    import numpy as np

    pm = _pmf(np.asarray(cdf, float))
    if open_lower:
        pm[0] = max(pm[0], m)
    if open_upper:
        pm[-1] = max(pm[-1], m)
    inner = pm[1:-1].sum()
    if inner > 0:
        pm[1:-1] *= (1.0 - pm[0] - pm[-1]) / inner
    return [float(x) for x in np.cumsum(pm)[:-1]]


def open_tail(m: float) -> Callable[[Case], Awaitable[list[float]]]:
    async def build(case: Case) -> list[float]:
        q = case.question
        return open_tail_floor(await current(case), m, getattr(q, "open_lower_bound", True),
                               getattr(q, "open_upper_bound", True))

    return build


def stretched_capped(k: float, cap: float) -> Callable[[Case], Awaitable[list[float]]]:
    """
    The binary forecast times k in log-odds, the stretch never carrying it past
    cap or 1 - cap (a forecast already beyond stays where it was). Pirohuni's
    Fall bot: k 1.5 and cap 0.10 gained +2.9 per question over 82 binaries,
    measured in sample; our calibration slope of 1.30 says we are timid.
    """

    async def build(case: Case) -> list[float]:
        from calibration import apply_platt

        _, p = await today(case)
        q = apply_platt(p, k, 0.0)
        q = min(max(q, min(p, cap)), max(p, 1 - cap))
        return [1 - q, q]

    return build


MULTIPLE_CHOICE = ("multiple_choice",)


def powered(p: list[float], k: float) -> list[float]:
    """Each option's probability raised to k and renormalized: k above 1 sharpens toward the favorite."""
    raised = [max(float(x), 0.0) ** k for x in p]
    total = sum(raised)
    if total <= 0:
        return [float(x) for x in p]
    return [x / total for x in raised]


def mc_powered(k: float) -> Callable[[Case], Awaitable[list[float]]]:
    """
    Idea from KCAP2.0's code (2026-12-12 review, NOVIDADES_CODIGO.md; no
    license, so the idea only, written here): sharpen multiple choice by
    raising each option to k. No number was published for it.
    """

    async def build(case: Case) -> list[float]:
        return powered(await current(case), k)

    return build


def in_ranges(options: list[str]) -> bool:
    """Whether most options are number or date ranges (a digit in 60% of them or more), not names."""
    return sum(bool(re.search(r"\d", o)) for o in options) >= 0.6 * len(options)


async def mc_flat_names(case: Case) -> list[float]:
    """
    Flatter only where the options are names: over five bots (2026-12-31,
    previsoes-publicas.md 4.5) the power 0.8 gained 3.8 per question
    [-0.6; +8.7] on 40 questions between names and lost 2.3 [-5.0; +0.6] on
    34 between ranges or counts, two effects mc_power_0.8 adds up.
    """
    values = await current(case)
    return values if in_ranges(case.row["post_json"]["question"]["options"]) else powered(values, 0.8)


TODAY = Variant("today", "titular", "free", 0.0, GROUPS_ALL, SELECTION_END, today,
                "the pool as production publishes it")

# tau: 0.5 for a parameter, a weight or a fixed post-processing step, where the
# 39 measured levers spread by 0 to 0.46 points per question beyond their
# measurement error (livro_caixa.md, 3.4); 1 for a change of who answers
# (members, the agent alone), the class of the agent and the model swaps.
VARIANTS = (
    TODAY,
    Variant("one_pass", STANDARDIZATION, "free", 0.5, NUMERIC, SELECTION_END, one_pass,
            "V2: the pooled CDF passes the library's standardization once", LIST_FIXED),
    Variant("agent_alone", MEMBER_MIX, "free", 1.0, GROUPS_ALL, SELECTION_END, agent_alone,
            "the agent member alone", LIST_FIXED),
    Variant("agent_alone_numeric", WIDTH, "free", 1.0, NUMERIC, SELECTION_END, agent_alone_numeric,
            "B2: the agent member alone on numeric and discrete questions, with the guards", LIST_FIXED),
    Variant("sonnet_alone", MEMBER_MIX, "free", 1.0, GROUPS_ALL, SELECTION_END, sonnet_alone,
            "the Claude Sonnet member alone", LIST_FIXED),
    Variant("widen_1.00", WIDTH, "free", 0.5, NUMERIC, SELECTION_END, widened(1.0),
            "member CDFs without the 15% widening", LIST_FIXED),
    Variant("widen_1.05", WIDTH, "free", 0.5, NUMERIC, SELECTION_END, widened(1.05),
            "member CDFs widened 5%", LIST_FIXED),
    Variant("extremize_1.1", BOLDNESS, "free", 0.5, BINARY, SELECTION_END, extremized(1.1),
            "the binary pool times 1.1 in log-odds", LIST_FIXED),
    Variant("extremize_1.2", BOLDNESS, "free", 0.5, BINARY, SELECTION_END, extremized(1.2),
            "the binary pool times 1.2 in log-odds", LIST_FIXED),
    # 2026-12-10: over all 165 resolved binaries the Platt slope fits at about
    # 1.4 (calib_bin.py), a fit read from the outcomes, so these two count
    # only questions published from today on.
    Variant("extremize_1.3", BOLDNESS, "free", 0.5, BINARY, "2026-12-10", extremized(1.3),
            "the binary pool times 1.3 in log-odds"),
    Variant("extremize_1.4", BOLDNESS, "free", 0.5, BINARY, "2026-12-10", extremized(1.4),
            "the binary pool times 1.4 in log-odds"),
    Variant("agent_weight_2", MEMBER_MIX, "free", 0.5, GROUPS_ALL, SELECTION_END, agent_weight_2,
            "B1: the agent member weighs 2 against 1", LIST_FIXED),
    # The rule for P5 (REGRA_BINARIAS_AO_VIVO.md, 29/11) was written before any
    # score of a binary forecast from 21/11 on, when the agent became a member.
    Variant("binary_conditional", BOLDNESS, "free", 1.0, BINARY, "2026-11-21", binary_conditional,
            "P5: the agent alone when it opened the source and agrees on the side", LIST_FIXED),
    Variant("narrow_market_0.69", WIDTH, "free", 0.5, NUMERIC, "2026-12-03", narrow_market,
            "crypto, commodity, FX, bond and retail-price questions (not stocks or indices) widened 0.69"),
    Variant("volatility_width", WIDTH, "free", 0.5, NUMERIC, "2026-12-03", volatility_width,
            "the close of one stock, ETF or index: our median, lognormal width from the EWMA volatility of the eve"),
    # Idea 10 of the open-code review (KCAP2.0, design only): fixed from its
    # code on 2026-12-05 before any of our outcomes were looked at.
    Variant("lognormal_mix_1.85", WIDTH, "free", 0.5, NUMERIC, "2026-12-05", lognormal_mix,
            "as volatility_width, but a 75/25 mixture of lognormals, the wide part 1.85 times as wide"),
    Variant("extremize_by_content", BOLDNESS, "free", 0.5, BINARY, "2026-12-03", extremize_by_content,
            "binary pool times 1.5 in log-odds (1.7 on numeric thresholds, 0.7 on sports)"),
    Variant("politics_platt", BOLDNESS, "free", 0.5, BINARY, "2026-12-04", politics_platt,
            "politics binaries: logit p' = -0.2 + 1.2 logit p (toward No and away from 50%)"),
    # AGENT_ALONE (bot.py): where the agent was published alone, the pool it
    # left. Unavailable elsewhere, where it would be today itself.
    Variant("members_pool", MEMBER_MIX, "free", 1.0, GROUPS_ALL, "2026-12-03", members_pool,
            "the pool of every member that answered, in place of the agent published alone"),
    Variant("market_anchor", MARKET, "free", 0.5, BINARY, "2026-12-04", market_anchor,
            "the equivalent Polymarket or Kalshi contract, recalibrated by domain and horizon, half the log-odds"),
    Variant("implied_vol_width", WIDTH, "free", 0.5, NUMERIC, "2026-12-04", implied_vol_width,
            "the close of one stock, ETF or index: our median, lognormal width from the recorded implied volatility"),
    # The narrow core the plan of 29/11 left as a free shadow and never wired;
    # the audit warns it may turn on the agent alone, already narrow.
    Variant("core_0.9_w0.5", WIDTH, "free", 0.5, NUMERIC, "2026-12-04", core_tail(0.9, 0.5),
            "the published CDF narrowed by 0.9 around its median, mixed half and half with itself"),
    # GJP (G4): one forecaster's single forecast gains from shrinking, not stretching.
    Variant("shrink_0.85", BOLDNESS, "free", 0.5, BINARY, "2026-12-04", extremized(0.85),
            "the binary pool times 0.85 in log-odds (toward 50%)"),
    Variant("clip_0.05", BOLDNESS, "free", 0.5, BINARY, "2026-12-04", clipped(0.05),
            "the binary forecast kept between 5% and 95%"),
    Variant("open_tail_2pct", WIDTH, "free", 0.5, NUMERIC, "2026-12-04", open_tail(0.02),
            "at least 2% of the mass beyond each open bound (nostreambot)"),
    Variant("stretch_1.5_cap10", BOLDNESS, "free", 0.5, BINARY, "2026-12-04", stretched_capped(1.5, 0.10),
            "the binary pool times 1.5 in log-odds, not stretched past 10% or 90% (Pirohuni)"),
    # 2026-12-12 review of open code: KCAP2.0 sharpens multiple choice; fixed
    # before any of our multiple choice outcomes were read for it.
    Variant("mc_power_1.5", MC_POOL, "free", 0.5, MULTIPLE_CHOICE, "2026-12-12", mc_powered(1.5),
            "multiple choice: each option's probability to the power 1.5, renormalized (KCAP2.0)"),
    # 2026-12-30: on 14 resolved answers of the agent the favorite got 58% and
    # came true in 50%; 0.8 gained 7 points per question with an interval
    # from -2 to +18, chosen on those answers, so only later ones count. No
    # question published from 2026-12-28 on (MiniBench 33234) had resolved by
    # the 31st: the round counts for this one and the two below.
    Variant("mc_power_0.8", MC_POOL, "free", 0.5, MULTIPLE_CHOICE, "2026-12-28", mc_powered(0.8),
            "multiple choice: each option's probability to the power 0.8, renormalized (flatter)"),
    Variant("mc_flat_names_0.8", MC_POOL, "free", 0.5, MULTIPLE_CHOICE, "2026-12-28", mc_flat_names,
            "multiple choice between names, not ranges: each option's probability to the power 0.8"),
    Variant("release_narrow_0.7", WIDTH, "free", 0.5, NUMERIC, "2026-12-28", release_narrow,
            "official releases (inflation, GDP, unemployment...): 0.7 of the width in production"),
)
BY_NAME = {v.name: v for v in VARIANTS}
