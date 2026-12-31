"""
Offline checks of AGENT_ALONE (bot._ask_models): an Opus agent's answer
published alone, the other members recorded as "benched", the reserve as a
shadow, and the pool as before whenever the agent does not answer as Opus.
Then the publication path of each question type and what live_score.py,
variants.py and shadow_board.py rebuild from the new records. No network and
no model call: every GeneralLlm call, the API agent and Claude Code are
replaced; .env is not loaded and placeholders stand in for the keys.

    uv run python test_agent_alone.py [prepared round folder, default logs/replay_r5]

The folder's cache (forecast_replay.py prepare) gives real numeric, discrete
and multiple choice questions; it is only read.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROUND = sys.argv[1] if len(sys.argv) > 1 else os.path.join("logs", "replay_r5")
SECRET_NAMES = ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "OPENROUTER_FALLBACK_KEY", "ANTHROPIC_API_KEY",
                "ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "EXA_API_KEY", "PERPLEXITY_API_KEY",
                "CLAUDE_CODE_OAUTH_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
CONFIG_NAMES = ("ENSEMBLE_MODELS", "ENSEMBLE", "AGENT_MEMBER", "AGENT_MEMBER_SPEC", "AGENT_MEMBER_SPEC_FALL",
                "AGENT_FALLBACK", "AGENT_FALLBACK_SPEC", "AGENT_FALLBACK_TIME_LIMIT", "CLAUDE_ONLY_FALLBACK",
                "RESERVE_MODEL", "SHADOW_MODELS", "DIRECT_ANTHROPIC", "ANTHROPIC_FALLBACK", "EVIDENCE_PACKET",
                "MARKET_QUERY", "GAP_FILL", "SUPERVISOR", "RESEARCH_PROVIDERS", "FORECAST_MODEL", "RESEARCH_MODEL",
                "PARSER_MODEL", "RUN_DEADLINE_S", "PANEL_SHARE", "AGENT_ALONE", "MARKET_BASELINE_WEIGHT",
                "NUMERIC_POOL_PASSES", "GITHUB_ACTIONS", "AGENT_TWICE")
SONNET, SOL = "openrouter/anthropic/claude-sonnet-5.5", "openrouter/openai/gpt-6.2-sol"
OPUS_AGENT, SONNET_AGENT = "agent/claude-opus-5-5@xhigh", "agent/claude-sonnet-5-5@xhigh"
CC_OPUS_AGENT = "claudecode-agent/claude-opus-5-5@xhigh"
PRODUCTION = {"ENSEMBLE_MODELS": SONNET, "AGENT_MEMBER": "1", "AGENT_MEMBER_SPEC": OPUS_AGENT,
              "AGENT_MEMBER_SPEC_FALL": OPUS_AGENT, "RESERVE_MODEL": SOL, "SUPERVISOR": "0", "GAP_FILL": "0",
              "MARKET_QUERY": "0", "MARKET_BASELINE_WEIGHT": "0", "ANTHROPIC_API_KEY": "test-placeholder"}
ALONE = {**PRODUCTION, "AGENT_ALONE": "1"}
CREDIT = ("Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or "
          "purchase credits.")
FALL = (33121, "fall-futureeval-2026", "tournament")
MINIBENCH = (33169, "minibench", "question_series")

os.chdir(HERE)
sys.path.insert(0, HERE)
import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *args, **kwargs: False
for _name in SECRET_NAMES + CONFIG_NAMES:
    os.environ.pop(_name, None)
os.environ.update({"METACULUS_TOKEN": "test-placeholder", "OPENROUTER_API_KEY": "test-placeholder",
                   "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
logging.getLogger().setLevel(logging.CRITICAL)
WORK = tempfile.mkdtemp(prefix="test_agent_alone_")
os.environ["AGENT_CALL_LOG"] = os.path.join(WORK, "agent_calls.jsonl")

import agent_forecaster  # noqa: E402
import anthropic_credit  # noqa: E402
import bot as bot_module  # noqa: E402
import forecast_replay as fr  # noqa: E402
import live_score as ls  # noqa: E402
import main  # noqa: E402
import numeric_cdf  # noqa: E402
import shadow_board as sb  # noqa: E402
import variants as vs  # noqa: E402
from forecasting_tools import BinaryPrediction, GeneralLlm, NumericReport  # noqa: E402

LOG = os.path.join(WORK, "run1", "forecasts.jsonl")
bot_module.FORECAST_LOG = LOG
CLAUDE_ONLY = dict(main.CLAUDE_ONLY)
failures = 0


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.rows = []

    def emit(self, record):
        self.rows.append(record.getMessage())

    def has(self, text):
        return [m for m in self.rows if text in m]


capture = Capture()
for _log in ("main", "bot"):
    logging.getLogger(_log).setLevel(logging.INFO)
    logging.getLogger(_log).addHandler(capture)
    logging.getLogger(_log).propagate = False


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


def api_credit_error():
    import anthropic
    import httpx2

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": CREDIT}, "request_id": "req_test"}
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)


# What each forecaster writes, by kind of question; set per question below.
TEXTS = {"sonnet": "analysis\nProbability: 40%", "sol": "analysis\nProbability: 70%",
         "agent": "facts\nProbability: 20%"}
OPENED_LINE = "Resolution source: Example page https://example.invalid (opened: yes)\n"
plan = {"agent": "ok", "sonnet": "ok"}
calls: list[str] = []


async def fake_general(self, prompt, *args, **kwargs):
    calls.append(self.model)
    if "sonnet" in self.model:
        if plan["sonnet"] == "error":
            raise RuntimeError("overloaded_error: the API is overloaded")
        return TEXTS["sonnet"]
    return TEXTS["sol"]


AGENT_QUEUE: list = []  # section 3: what each agent call answers, in order ("error" fails it)


async def fake_agent(self, prompt):
    calls.append(self.record_name)
    if AGENT_QUEUE:
        text = AGENT_QUEUE.pop(0)
        if text == "error":
            raise RuntimeError("overloaded_error: the API is overloaded")
        return OPENED_LINE + text
    how = plan["agent"]
    if how == "error":
        raise RuntimeError("overloaded_error: the API is overloaded")
    if how == "timeout":
        raise TimeoutError(f"{self.record_name} gave no answer in 300s")
    if how == "credit":
        raise api_credit_error()
    if how == "garbage":
        return OPENED_LINE + "I could not settle on a number."
    return OPENED_LINE + TEXTS["agent"]


class FakeClaudeCode:
    """A Claude Code forecaster as main._claude_code builds it, answering the agent's text."""

    def __init__(self, spec):
        self.model = spec.partition("|")[0]
        self.time_limit_s = 400

    async def invoke(self, prompt):
        calls.append(self.model)
        return OPENED_LINE + TEXTS["agent"]


async def fake_structure(text, output_type, *args, **kwargs):
    if output_type is BinaryPrediction:
        found = re.findall(r"Probability:\s*(\d+)%", text)
        if not found:
            raise ValueError("no probability")
        return BinaryPrediction(prediction_in_decimal=float(found[-1]) / 100)
    raise ValueError("the parser model is not in these checks: the code readers answer")


GeneralLlm.invoke = fake_general
agent_forecaster.AgentForecaster.invoke = fake_agent
bot_module.structure_output = fake_structure
main._claude_code = lambda specs, what: [FakeClaudeCode(s) for s in specs]


def fresh(env: dict) -> None:
    for name in CONFIG_NAMES + tuple(CLAUDE_ONLY):
        os.environ.pop(name, None)
    # The rebuild checks read today's pool, built at the width of before
    # 2026-12-09; production's 1.05 since then is the shadow board's
    # widen_1.05 titular, so these runs keep 1.15.
    os.environ["NUMERIC_WIDEN"] = "1.15"
    os.environ.update(env)
    anthropic_credit.reset()
    capture.rows.clear()
    calls.clear()
    plan.update({"agent": "ok", "sonnet": "ok"})
    claude_only = "FORECAST_MODEL" in env
    main.FORECAST_MODEL = CLAUDE_ONLY["FORECAST_MODEL"] if claude_only else main._FORECAST
    main.RESEARCH_MODEL = CLAUDE_ONLY["RESEARCH_MODEL"] if claude_only else main._RESEARCH
    main.PARSER_MODEL = CLAUDE_ONLY["PARSER_MODEL"] if claude_only else main._PARSER


def records(post=None) -> list:
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return [r for r in rows if post is None or r["post_id"] == post]


def roles(post) -> list:
    return sorted([r["role"], r["model"], r["forecast"] if isinstance(r["forecast"], float) else "...",
                   r.get("source_opened", "absent")] for r in records(post))


def question(post: int, project=MINIBENCH):
    pid, slug, kind = project
    listed = {"tournament": [{"id": pid, "slug": slug}]} if kind == "tournament" else {
        "question_series": [{"id": pid, "slug": slug}]}
    return SimpleNamespace(
        id_of_post=post, id_of_question=post, page_url=f"https://example.invalid/q/{post}", default_project_id=pid,
        tournament_slugs=[slug], api_json={"projects": {"default_project": {"id": pid, "slug": slug, "type": kind},
                                                        **listed}},
        question_text=f"Question {post}?", background_info="", resolution_criteria="criteria", fine_print="")


async def parse(text: str):
    found = re.findall(r"Probability:\s*(\d+)%", text)
    return float(found[-1]) / 100 if found else None


def ask(b, q):
    return asyncio.run(b._ask_models(q, f"prompt {q.id_of_post}", parse))


def names(answers) -> list:
    return [(n, p) for n, p, _ in answers]


SONNET_DIRECT = None  # the Sonnet member's record name, read from the first record


# ----------------------------------------------------------------------------
# 1. The seat: who is pooled and how each answer is recorded
# ----------------------------------------------------------------------------
print("\n1. _ask_models")
TEXTS.update({"sonnet": "analysis\nProbability: 40%", "sol": "analysis\nProbability: 70%",
              "agent": "facts\nProbability: 20%"})

fresh(ALONE)
b = main.build_bot(False, 1)
check("1a. the bot knows the agent's seat", (b._agent_alone, b._agent_seat is not None), (True, True))
got = ask(b, question(101))
SONNET_DIRECT = next(r["model"] for r in records(101) if r["role"] == "benched")
check("1a. Opus agent answers: published alone", names(got), [(OPUS_AGENT, 0.2)])
check("1a. the comment says so", got[0][2].split("\n")[0].startswith(f"Published: the forecast of the agent {OPUS_AGENT} alone"),
      True)
check("1a. the comment names the benched member", f"{SONNET_DIRECT} 40.0%" in got[0][2].split("\n")[0], True)
check("1a. the agent's own answer follows", OPENED_LINE.strip() in got[0][2], True)
check("1a. records", roles(101), sorted([["member", OPUS_AGENT, 0.2, True], ["benched", SONNET_DIRECT, 0.4, "absent"],
                                         ["shadow", SOL, 0.7, "absent"]]))
check("1a. log line", len(capture.has("agent alone, agent/claude-opus-5-5@xhigh published by itself; benched")), 1)
check("1a. everyone was asked once", (len(calls), OPUS_AGENT in calls, SOL in calls), (3, True, True))

for how in ("error", "timeout", "garbage"):
    fresh({**ALONE, "AGENT_FALLBACK": "credit"})  # the stand-in for the credit only: these failures reach the pool
    plan["agent"] = how
    b = main.build_bot(False, 1)
    post = {"error": 102, "timeout": 103, "garbage": 104}[how]
    got = ask(b, question(post))
    check(f"1b. agent {how}: the pool as before, the reserve joins", names(got), [(SONNET_DIRECT, 0.4), (SOL, 0.7)])
    check(f"1b. agent {how}: records as before", roles(post), sorted(
        [["member", SONNET_DIRECT, 0.4, "absent"], ["shadow", SOL, 0.7, "absent"], ["member", SOL, 0.7, "absent"]]))
    check(f"1b. agent {how}: no header", any("Published: the forecast" in t for _, _, t in got), False)

for how, post in (("error", 122), ("timeout", 123)):
    fresh(ALONE)
    plan["agent"] = how
    b = main.build_bot(False, 1)
    got = ask(b, question(post))
    check(f"1b. agent {how}, default: the Opus agent on Claude Code answers and is published alone", names(got),
          [(CC_OPUS_AGENT, 0.2)])
    check(f"1b. agent {how}, default: records", roles(post), sorted(
        [["member", CC_OPUS_AGENT, 0.2, True], ["benched", SONNET_DIRECT, 0.4, "absent"], ["shadow", SOL, 0.7, "absent"]]))

fresh(ALONE)
plan["agent"] = "credit"
b = main.build_bot(False, 1)
got = ask(b, question(105))
check("1c. credit refused: the Opus agent on Claude Code answers and is published alone", names(got),
      [(CC_OPUS_AGENT, 0.2)])
check("1c. records", roles(105), sorted([["member", CC_OPUS_AGENT, 0.2, True], ["benched", SONNET_DIRECT, 0.4, "absent"],
                                         ["shadow", SOL, 0.7, "absent"]]))
got = ask(b, question(106))
check("1c. the next question goes to Claude Code directly, still alone", names(got), [(CC_OPUS_AGENT, 0.2)])

fresh({**ALONE, "AGENT_FALLBACK_SPEC": "claudecode/claude-opus-5-5@xhigh"})
plan["agent"] = "credit"
b = main.build_bot(False, 1)
got = ask(b, question(107))
check("1d. credit refused, stand-in reads the briefing only (not the agent form): pooled", names(got),
      [(SONNET_DIRECT, 0.4), ("claudecode/claude-opus-5-5@xhigh", 0.2)])
check("1d. records", roles(107), sorted([["member", SONNET_DIRECT, 0.4, "absent"],
                                         ["member", "claudecode/claude-opus-5-5@xhigh", 0.2, "absent"],
                                         ["shadow", SOL, 0.7, "absent"]]))

fresh({**ALONE, "AGENT_MEMBER_SPEC": SONNET_AGENT, "AGENT_MEMBER_SPEC_FALL": OPUS_AGENT})
b = main.build_bot(False, 1)
got = ask(b, question(108, FALL))
check("1e. Fall question, Opus agent of its own: alone", names(got), [(OPUS_AGENT, 0.2)])
got = ask(b, question(109, MINIBENCH))
check("1e. MiniBench question, Sonnet agent: pooled", names(got), [(SONNET_DIRECT, 0.4), (SONNET_AGENT, 0.2)])
check("1e. MiniBench records", roles(109), sorted([["member", SONNET_DIRECT, 0.4, "absent"],
                                                   ["member", SONNET_AGENT, 0.2, True], ["shadow", SOL, 0.7, "absent"]]))

fresh({**ALONE, "AGENT_MEMBER_SPEC": OPUS_AGENT, "AGENT_MEMBER_SPEC_FALL": SONNET_AGENT})
b = main.build_bot(False, 1)
check("1f. Sonnet agent on the Fall question: pooled", names(ask(b, question(110, FALL))),
      [(SONNET_DIRECT, 0.4), (SONNET_AGENT, 0.2)])

fresh(ALONE)
plan["sonnet"] = "error"
b = main.build_bot(False, 1)
got = ask(b, question(111))
check("1g. Sonnet fails, the Opus agent answers: alone, the reserve stays a shadow", names(got), [(OPUS_AGENT, 0.2)])
check("1g. records", roles(111), sorted([["member", OPUS_AGENT, 0.2, True], ["shadow", SOL, 0.7, "absent"]]))
check("1g. the comment says no other member answered", "No other member answered." in got[0][2].split("\n")[0], True)

fresh(PRODUCTION)
b = main.build_bot(False, 1)
got = ask(b, question(112))
check("1h. AGENT_ALONE unset: pooled as before", names(got), [(SONNET_DIRECT, 0.4), (OPUS_AGENT, 0.2)])
check("1h. records as before", roles(112), sorted([["member", SONNET_DIRECT, 0.4, "absent"], ["member", OPUS_AGENT, 0.2, True],
                                                  ["shadow", SOL, 0.7, "absent"]]))
check("1h. no AGENT_ALONE log line", (b._agent_alone, capture.has("Agent alone")), (False, []))

fresh({**ALONE, "AGENT_ALONE": "0"})
b = main.build_bot(False, 1)
check("1i. AGENT_ALONE=0: off", b._agent_alone, False)

fresh({**ALONE, **CLAUDE_ONLY})
b = main.build_bot(False, 1)
check("1j. claude only with the tournament's AGENT_ALONE=1 merged under it: off, no agent seat",
      (os.environ.get("AGENT_ALONE"), b._agent_alone, b._agent_seat), ("0", False, None))

fresh({**ALONE, "AGENT_MEMBER": "0"})
b = main.build_bot(False, 1)
check("1k. AGENT_ALONE=1 without an agent member: off, with a warning",
      (b._agent_alone, len(capture.has("AGENT_ALONE=1 without an agent member"))), (False, 1))

check("1l. _publishes_alone", [bot_module._publishes_alone(n) for n in (
    OPUS_AGENT, CC_OPUS_AGENT, SONNET_AGENT, "claudecode/claude-opus-5-5@xhigh", "openrouter/anthropic/claude-opus-5.5",
    "agent/claude-OPUS-6@high")], [True, True, False, False, False, True])


# ----------------------------------------------------------------------------
# 2. The publication path of each question type, and what the board rebuilds
# ----------------------------------------------------------------------------
print("\n2. Publication path and the board's today")
rows = {r["post_id"]: r for r in ls.load_round(ROUND)}
need = {46570: "multiple_choice", 46563: "numeric", 46562: "discrete", 46604: "numeric"}
missing = [p for p in need if p not in rows]
if missing:
    print(f"FAIL the round folder {ROUND} lacks posts {missing}")
    sys.exit(1)

COUNT_POST = 46604  # treated as a count question in integer steps for this check
_count = numeric_cdf.is_count_question
numeric_cdf.is_count_question = lambda q: getattr(q, "id_of_post", None) == COUNT_POST or _count(q)
bot_module.is_count_question = numeric_cdf.is_count_question


def block(q, shift: float) -> str:
    lo, hi = q.lower_bound, q.upper_bound
    levels = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
    spread = [0.05, 0.1, 0.14, 0.2, 0.25, 0.29, 0.33, 0.37, 0.41, 0.47, 0.55, 0.6, 0.7]
    vals = [lo + (s + shift) * (hi - lo) for s in spread]
    return "\n".join(f"Percentile {lv}: {v:.6g}" for lv, v in zip(levels, vals))


published: dict[int, list[float]] = {}
fresh(ALONE)
b = main.build_bot(False, 1)

# Binary, through the bot's own forecast method (the parser stand-in reads the line).
qb = question(201)
pred = asyncio.run(b._run_forecast_on_binary(qb, "research"))
check("2a. binary: the agent's probability, not the pool", pred.prediction_value, 0.2)
check("2a. binary comment", pred.reasoning.startswith(f"Published: the forecast of the agent {OPUS_AGENT} alone"), True)
published[201] = [0.8, 0.2]

qm = fr.question_object(rows[46570])
opts = qm.options
TEXTS["agent"] = "facts\n" + "\n".join(f"{o}: {p}%" for o, p in zip(opts, [70] + [30 // (len(opts) - 1)] * (len(opts) - 1)))
TEXTS["sonnet"] = "analysis\n" + "\n".join(f"{o}: {100 // len(opts)}%" for o in opts)
TEXTS["sol"] = TEXTS["sonnet"]
pred = asyncio.run(b._run_forecast_on_multiple_choice(qm, "research"))
agent_mc = bot_module._parse_option_lines(TEXTS["agent"], opts)
check("2b. multiple choice: the agent's options alone",
      [round(o.probability, 4) for o in pred.prediction_value.predicted_options],
      [round(o.probability, 4) for o in agent_mc.predicted_options])
check("2b. multiple choice comment", pred.reasoning.startswith("Published: the forecast of the agent"), True)
published[46570] = [o.probability for o in pred.prediction_value.predicted_options]

for post in (46563, 46562, COUNT_POST):
    q = fr.question_object(rows[post])
    TEXTS["agent"] = "facts\n" + block(q, 0.0)
    TEXTS["sonnet"] = "analysis\n" + block(q, 0.2)
    TEXTS["sol"] = TEXTS["sonnet"]
    capture.rows.clear()
    pred = asyncio.run(b._run_forecast_on_numeric(q, "research"))
    expected = numeric_cdf.SmoothDistribution.build(bot_module._parse_percentile_lines(TEXTS["agent"]), q, method=b._cdf_method,
                                        widen=b._cdf_widen, integer=post == COUNT_POST)
    got_cdf = [p.percentile for p in pred.prediction_value.get_cdf()]
    want_cdf = [p.percentile for p in expected.get_cdf()]
    check(f"2c. {rows[post]['type']} {post}{' (count, integer steps)' if post == COUNT_POST else ''}: "
          "the agent's CDF as one member's", max(abs(a - c) for a, c in zip(got_cdf, want_cdf)) < 1e-12, True)
    check(f"2c. {post}: count steps logged", bool(capture.has("count question, CDF in integer steps")),
          post == COUNT_POST)
    check(f"2c. {post} comment", pred.reasoning.startswith("Published: the forecast of the agent"), True)
    top = asyncio.run(NumericReport.aggregate_predictions([pred.prediction_value], q))
    published[post] = [p.percentile for p in top.get_cdf()]

# The records just written, read the way live_score.py and shadow_board.py read them.
by_post = ls.load_records(WORK)
items_ls = []
for post, values in published.items():
    if post == 201:
        row = {"post_id": 201, "type": "binary", "title": "Question 201?", "outcome": 0, "post_json": {"question": {}}}
        q = None
    else:
        row = dict(rows[post])
        q = fr.question_object(row)
    stamp = max(r["t"] for r in by_post[post]["run1"] if r["role"] == "member")
    row.update({"published_at": stamp + 30, "published": values})
    members, shadows, run = ls.pick_records(by_post[post], row["published_at"])
    benched = ls.pick_benched(by_post[post], run, row["published_at"])
    check(f"2d. {post}: member records = the agent; benched = Sonnet; shadows = the reserve",
          (sorted(members), sorted(benched), sorted(shadows)), ([OPUS_AGENT], [SONNET_DIRECT], [SOL]))
    integer = ls.counts_in_steps(row["type"], q) if q is not None else False
    case = vs.Case(project="test", row=row, question=q, integer=integer,
                   members={m: r["forecast"] for m, r in members.items()},
                   shadows={m: r["forecast"] for m, r in shadows.items()},
                   benched={m: r["forecast"] for m, r in benched.items()})
    today = asyncio.run(vs.today(case))
    gap = max(abs(a - c) for a, c in zip(today, values))
    check(f"2e. {post}: today rebuilds the published forecast (gap {gap:.2e})",
          gap <= (0.0051 if row["type"] == "binary" else 0.011), True)
    pool = asyncio.run(vs.members_pool(case))
    both = asyncio.run(ls.pooled_values([members[OPUS_AGENT]["forecast"], benched[SONNET_DIRECT]["forecast"]], row,
                                        q, integer))
    check(f"2f. {post}: members_pool is the pool of the agent and Sonnet", max(abs(a - c) for a, c in zip(pool, both)) < 1e-12,
          True)
    check(f"2f. {post}: and differs from today", max(abs(a - c) for a, c in zip(pool, today)) > 1e-3, True)
    alone = asyncio.run(vs.agent_alone(case))
    check(f"2g. {post}: agent_alone equals today here", max(abs(a - c) for a, c in zip(alone, today)) < 1e-12, True)
    sonnet = asyncio.run(vs.sonnet_alone(case))
    sonnet_want = asyncio.run(ls.pooled_values([benched[SONNET_DIRECT]["forecast"]], row, q, integer))
    check(f"2g. {post}: sonnet_alone reads the benched record", max(abs(a - c) for a, c in zip(sonnet, sonnet_want)) < 1e-12,
          True)
    weighted = asyncio.run(vs.agent_weight_2(case))
    check(f"2g. {post}: agent_weight_2 weighs the agent against the benched Sonnet",
          max(abs(a - c) for a, c in zip(weighted, today)) > 1e-6, True)

# A question from before AGENT_ALONE: members_pool is unavailable, today unchanged.
old = vs.Case(project="test", row={"post_id": 1, "type": "binary", "post_json": {"question": {}}}, question=None,
              integer=False, members={SONNET_DIRECT: 0.4, OPUS_AGENT: 0.2})
try:
    asyncio.run(vs.members_pool(old))
    check("2h. members_pool before AGENT_ALONE", "computed", "unavailable")
except vs.Unavailable as why:
    check("2h. members_pool before AGENT_ALONE", str(why), "no member benched: the same forecast as today")
check("2h. today before AGENT_ALONE is the pool", [round(x, 6) for x in asyncio.run(vs.today(old))],
      [round(x, 6) for x in asyncio.run(ls.pooled_values([0.4, 0.2], old.row, None, False))])

# The cached posts of these questions, copied with the forecast just
# "published", read by live_score.py and shadow_board.py as a round.
folder = os.path.join(WORK, "round")
os.makedirs(os.path.join(folder, "cache"), exist_ok=True)
for post in (46570, 46563, 46562, COUNT_POST):
    with open(os.path.join(ROUND, "cache", f"post_{post}.json"), encoding="utf-8") as fh:
        post_json = json.load(fh)
    stamp = max(r["t"] for r in by_post[post]["run1"] if r["role"] == "member")
    post_json["question"]["my_forecasts"] = {"latest": {"start_time": stamp + 30, "forecast_values": published[post]}}
    with open(os.path.join(folder, "cache", f"post_{post}.json"), "w", encoding="utf-8") as fh:
        json.dump(post_json, fh)
scored = asyncio.run(ls.score_round("test", folder, ls.load_records(WORK)))
check("2i. live_score: base equals the published forecast on every question",
      sorted((i["post_id"], i.get("match")) for i in scored), sorted((p, True) for p in (46570, 46563, 46562, COUNT_POST)))
check("2i. live_score: benched listed and the pool scored",
      sorted((i["post_id"], i["benched"], "pool" in i["diffs"]) for i in scored),
      sorted((p, [SONNET_DIRECT], True) for p in (46570, 46563, 46562, COUNT_POST)))
board = asyncio.run(sb.run([f"test:{folder}"], WORK, ["today"]))
check("2j. shadow_board: the assembly proof passes on every question",
      (board["proof"]["all"]["questions"], board["proof"]["all"]["passed"]), (4, 4))
check("2j. shadow_board: members_pool scored on each",
      sorted((i["post_id"], "members_pool" in i["scores"], i["benched"]) for i in board["items"]),
      sorted((p, True, [SONNET_DIRECT]) for p in (46570, 46563, 46562, COUNT_POST)))

# ----------------------------------------------------------------------------
# 3. AGENT_TWICE: a second agent run on numeric and discrete questions
# ----------------------------------------------------------------------------
print("\n3. AGENT_TWICE")
WORK3 = os.path.join(WORK, "twice")
LOG3 = os.path.join(WORK3, "run1", "forecasts.jsonl")
bot_module.FORECAST_LOG = LOG = LOG3
TWICE_NAME = OPUS_AGENT + bot_module.TWICE_SUFFIX


def cdf_of(text: str, q, integer: bool):
    return numeric_cdf.SmoothDistribution.build(bot_module._parse_percentile_lines(text), q, method=b._cdf_method,
                                                widen=b._cdf_widen, integer=integer)


fresh({**ALONE, "AGENT_TWICE": "0"})
b = main.build_bot(False, 1)
check("3a. AGENT_TWICE=0: off", b._agent_twice, False)
fresh({**PRODUCTION, "AGENT_TWICE": "1"})
b = main.build_bot(False, 1)
check("3a. AGENT_TWICE=1 without AGENT_ALONE: off", b._agent_twice, False)
fresh({**ALONE, "AGENT_TWICE": "1"})
b = main.build_bot(False, 1)
check("3a. AGENT_TWICE=1 with AGENT_ALONE: on", b._agent_twice, True)

published3: dict[int, list[float]] = {}
for post in (46563, 46562, COUNT_POST):
    q = fr.question_object(rows[post])
    first, second_text = "facts\n" + block(q, 0.0), "facts\n" + block(q, 0.15)
    AGENT_QUEUE[:] = [first, second_text]
    TEXTS["sonnet"] = "analysis\n" + block(q, 0.2)
    TEXTS["sol"] = TEXTS["sonnet"]
    calls.clear()
    pred = asyncio.run(b._run_forecast_on_numeric(q, "research"))
    check(f"3b. {post}: the agent was asked twice", calls.count(OPUS_AGENT), 2)
    integer = post == COUNT_POST
    want = asyncio.run(b._aggregate_predictions([cdf_of(first, q, integer), cdf_of(second_text, q, integer)], q))
    if b._numeric_pool_passes == 1:
        want = numeric_cdf.PooledDistribution.of(want)
    got_cdf = [p.percentile for p in pred.prediction_value.get_cdf()]
    want_cdf = [p.percentile for p in want.get_cdf()]
    check(f"3c. {post}: published = the two runs combined like two members",
          max(abs(a - c) for a, c in zip(got_cdf, want_cdf)) < 1e-12, True)
    one = [p.percentile for p in cdf_of(first, q, integer).get_cdf()]
    check(f"3c. {post}: and not the first run alone", max(abs(a - c) for a, c in zip(got_cdf, one)) > 1e-3, True)
    check(f"3d. {post}: the comment leads with the two runs", pred.reasoning.startswith(
        f"Published: the agent {OPUS_AGENT} alone (AGENT_ALONE), two independent runs"), True)
    check(f"3d. {post}: both runs' answers follow, the header once",
          (pred.reasoning.count("Published:"), f"### {TWICE_NAME} forecast" in pred.reasoning), (1, True))
    check(f"3e. {post}: records", sorted([r["role"], r["model"]] for r in records(post)),
          sorted([["member", OPUS_AGENT], ["member", TWICE_NAME], ["benched", SONNET_DIRECT], ["shadow", SOL]]))
    top = asyncio.run(NumericReport.aggregate_predictions([pred.prediction_value], q))
    published3[post] = [p.percentile for p in top.get_cdf()]

# The second run fails: one run published, as before.
q = fr.question_object(rows[46563])
TEXTS["sonnet"] = TEXTS["sol"] = "analysis\n" + block(q, 0.2)
AGENT_QUEUE[:] = ["facts\n" + block(q, 0.0), "error"]
pred = asyncio.run(b._run_forecast_on_numeric(q, "research"))
check("3f. second run fails: the first published alone",
      max(abs(a - c) for a, c in zip([p.percentile for p in pred.prediction_value.get_cdf()],
                                     [p.percentile for p in cdf_of("facts\n" + block(q, 0.0), q, False).get_cdf()])) < 1e-12,
      True)
check("3f. comment as before", pred.reasoning.startswith(f"Published: the forecast of the agent {OPUS_AGENT} alone"), True)
check("3f. warning logged", bool(capture.has("second run gave no answer")), True)

# The first run fails: the second is the agent's answer, published alone under the agent's name.
AGENT_QUEUE[:] = ["error", "facts\n" + block(q, 0.1)]
qq = fr.question_object(dict(rows[46563], post_id=46999))
qq.id_of_post = 46999
pred = asyncio.run(b._run_forecast_on_numeric(qq, "research"))
check("3g. first run fails: the second recorded as the agent, the others benched",
      sorted([r["role"], r["model"]] for r in records(46999)),
      sorted([["member", OPUS_AGENT], ["benched", SONNET_DIRECT], ["shadow", SOL]]))
check("3g. published = the second run",
      max(abs(a - c) for a, c in zip([p.percentile for p in pred.prediction_value.get_cdf()],
                                     [p.percentile for p in cdf_of("facts\n" + block(q, 0.1), qq, False).get_cdf()])) < 1e-12,
      True)
check("3g. comment names the agent alone", pred.reasoning.startswith(
    f"Published: the forecast of the agent {OPUS_AGENT} alone"), True)
check("3g. warning logged", bool(capture.has("its second run published")), True)

# Both runs fail: the pool of the other members, as before.
AGENT_QUEUE[:] = ["error", "error"]
qq = fr.question_object(dict(rows[46563], post_id=46998))
qq.id_of_post = 46998
pred = asyncio.run(b._run_forecast_on_numeric(qq, "research"))
check("3g. both runs fail: the pool", (sorted([r["role"], r["model"]] for r in records(46998)), "Ensemble of 2 models" in pred.reasoning),
      (sorted([["member", SONNET_DIRECT], ["member", SOL], ["shadow", SOL]]), True))

# Binary and multiple choice: one run.
AGENT_QUEUE.clear()
TEXTS["agent"] = "facts\nProbability: 20%"
calls.clear()
asyncio.run(b._run_forecast_on_binary(question(301), "research"))
check("3h. binary: the agent asked once", calls.count(OPUS_AGENT), 1)

# live_score and shadow_board read the two-run records: the proof passes, and
# agent_alone (the first run) is what the board compares the two runs with.
by_post = ls.load_records(WORK3)
folder3 = os.path.join(WORK3, "round")
os.makedirs(os.path.join(folder3, "cache"), exist_ok=True)
for post in published3:
    with open(os.path.join(ROUND, "cache", f"post_{post}.json"), encoding="utf-8") as fh:
        post_json = json.load(fh)
    stamp = max(r["t"] for r in by_post[post]["run1"] if r["role"] == "member")
    post_json["question"]["my_forecasts"] = {"latest": {"start_time": stamp + 30, "forecast_values": published3[post]}}
    with open(os.path.join(folder3, "cache", f"post_{post}.json"), "w", encoding="utf-8") as fh:
        json.dump(post_json, fh)
    row = dict(rows[post])
    qp = fr.question_object(row)
    row.update({"published_at": stamp + 30, "published": published3[post]})
    members, shadows, run = ls.pick_records(by_post[post], row["published_at"])
    benched = ls.pick_benched(by_post[post], run, row["published_at"])
    check(f"3i. {post}: members = both runs", sorted(members), sorted([OPUS_AGENT, TWICE_NAME]))
    integer = ls.counts_in_steps(row["type"], qp)
    case = vs.Case(project="test", row=row, question=qp, integer=integer,
                   members={m: r["forecast"] for m, r in members.items()},
                   shadows={m: r["forecast"] for m, r in shadows.items()},
                   benched={m: r["forecast"] for m, r in benched.items()})
    today = asyncio.run(vs.today(case))
    check(f"3i. {post}: today rebuilds the published forecast",
          max(abs(a - c) for a, c in zip(today, published3[post])) <= 0.011, True)
    alone = asyncio.run(vs.agent_alone(case))
    first_only = asyncio.run(ls.pooled_values([members[OPUS_AGENT]["forecast"]], row, qp, integer))
    check(f"3i. {post}: agent_alone is the first run", max(abs(a - c) for a, c in zip(alone, first_only)) < 1e-12, True)
board = asyncio.run(sb.run([f"test:{folder3}"], WORK3, ["today"]))
check("3j. shadow_board: assembly proof passes with two runs",
      (board["proof"]["all"]["questions"], board["proof"]["all"]["passed"]), (3, 3))

# ----------------------------------------------------------------------------
# 4. The floor of a cumulative count ("Floor: XX" before the percentiles)
# ----------------------------------------------------------------------------
print("\n4. Floor")
check("4a. read: plain, commas, bold, last line wins, none",
      [bot_module._read_floor(t) for t in ("x\nFloor: 1,234\n", "**Floor:** 56", "Floor: 3\nFloor: 4.5", "no floor")],
      [1234.0, 56.0, 4.5, None])
pts = [numeric_cdf.Percentile(percentile=0.01, value=6.0), numeric_cdf.Percentile(percentile=0.99, value=20.0)]
check("4b. usable: at or below the lowest percentile, else none",
      [bot_module._usable_floor(f, pts) for f in (5.0, 6.0, 7.0, None)], [5.0, 6.0, None, None])

WORK4 = os.path.join(WORK, "floor")
bot_module.FORECAST_LOG = LOG = os.path.join(WORK4, "run1", "forecasts.jsonl")
fresh({**ALONE, "AGENT_TWICE": "1"})
b = main.build_bot(False, 1)
published4: dict[int, list[float]] = {}
cuts: dict[int, int] = {}
for post in (46563, COUNT_POST):
    q = fr.question_object(rows[post])
    integer = post == COUNT_POST
    lowest = q.lower_bound + 0.05 * (q.upper_bound - q.lower_bound)  # block()'s Percentile 1
    floor_line = f"Floor: {lowest:.6g}\n"
    AGENT_QUEUE[:] = ["facts\n" + floor_line + block(q, 0.0), "facts\n" + floor_line + block(q, 0.0)]
    TEXTS["sonnet"] = TEXTS["sol"] = "analysis\n" + block(q, 0.2)
    capture.rows.clear()
    pred = asyncio.run(b._run_forecast_on_numeric(q, "research"))
    floored = [p.percentile for p in pred.prediction_value.get_cdf()]
    plain = [p.percentile for p in cdf_of("facts\n" + block(q, 0.0), q, integer).get_cdf()]
    size = len(floored)
    cut = cuts[post] = int((float(f"{lowest:.6g}") - q.lower_bound) / (q.upper_bound - q.lower_bound) * (size - 1)) - 1
    check(f"4c. {post}: less mass below the floor than without it", floored[cut] < plain[cut], True)
    check(f"4c. {post}: only the library's minimum left below it", floored[cut] < 0.01 + 0.0001 * size, True)
    check(f"4c. {post}: the floor logged", bool(capture.has("floor ")), True)
    check(f"4d. {post}: every agent record carries the floor",
          sorted((r["model"], r.get("floor")) for r in records(post) if r["role"] == "member"),
          sorted((m, float(f"{lowest:.6g}")) for m in (OPUS_AGENT, TWICE_NAME)))
    top = asyncio.run(NumericReport.aggregate_predictions([pred.prediction_value], q))
    published4[post] = [p.percentile for p in top.get_cdf()]
# A floor above the answer's own lowest percentile is not applied.
q = fr.question_object(rows[46563])
too_high = q.lower_bound + 0.3 * (q.upper_bound - q.lower_bound)
AGENT_QUEUE[:] = [f"facts\nFloor: {too_high:.6g}\n" + block(q, 0.0), "error"]
qq = fr.question_object(dict(rows[46563], post_id=46998))
qq.id_of_post = 46998
pred = asyncio.run(b._run_forecast_on_numeric(qq, "research"))
check("4e. floor above the lowest percentile: ignored",
      ([r.get("floor") for r in records(46998) if r["role"] == "member"],
       max(abs(a - c.percentile) for a, c in zip([p.percentile for p in pred.prediction_value.get_cdf()],
                                                  cdf_of("facts\n" + block(q, 0.0), q, False).get_cdf())) < 1e-12),
      ([None], True))

# live_score and the shadow board rebuild the floored forecast.
by_post = ls.load_records(WORK4)
check("4f. load_records wraps every floored record",
      sorted({type(r["forecast"]).__name__ for p in published4 for r in by_post[p]["run1"] if r.get("floor") is not None}),
      ["Floored"])
folder4 = os.path.join(WORK4, "round")
os.makedirs(os.path.join(folder4, "cache"), exist_ok=True)
for post in published4:
    with open(os.path.join(ROUND, "cache", f"post_{post}.json"), encoding="utf-8") as fh:
        post_json = json.load(fh)
    stamp = max(r["t"] for r in by_post[post]["run1"] if r["role"] == "member")
    post_json["question"]["my_forecasts"] = {"latest": {"start_time": stamp + 30, "forecast_values": published4[post]}}
    with open(os.path.join(folder4, "cache", f"post_{post}.json"), "w", encoding="utf-8") as fh:
        json.dump(post_json, fh)
    row = dict(rows[post])
    qp = fr.question_object(row)
    row.update({"published_at": stamp + 30, "published": published4[post]})
    members, shadows, run = ls.pick_records(by_post[post], row["published_at"])
    benched = ls.pick_benched(by_post[post], run, row["published_at"])
    case = vs.Case(project="test", row=row, question=qp, integer=ls.counts_in_steps(row["type"], qp),
                   members={m: r["forecast"] for m, r in members.items()},
                   shadows={m: r["forecast"] for m, r in shadows.items()},
                   benched={m: r["forecast"] for m, r in benched.items()})
    today = asyncio.run(vs.today(case))
    check(f"4f. {post}: today rebuilds the floored forecast",
          max(abs(a - c) for a, c in zip(today, published4[post])) <= 0.011, True)
    one_pass = asyncio.run(vs.one_pass(case))
    check(f"4f. {post}: a variant keeps the floor too (one_pass below the cut)", one_pass[cuts[post]] < 0.01 + 0.0001 * size,
          True)
board = asyncio.run(sb.run([f"test:{folder4}"], WORK4, ["today"]))
check("4g. shadow_board: assembly proof passes with floors",
      (board["proof"]["all"]["questions"], board["proof"]["all"]["passed"]), (2, 2))

print(f"\n{'All checks passed' if not failures else f'{failures} checks FAILED'}")
sys.exit(1 if failures else 0)
