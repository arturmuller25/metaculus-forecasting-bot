"""
Offline checks of the seats that need the Anthropic credit: the agent's seat
with Claude Code behind it (AGENT_FALLBACK), the Claude-only members with
Claude Code behind them (CLAUDE_ONLY_FALLBACK), the agent of the Fall
tournament (AGENT_MEMBER_SPEC_FALL) and the agent member's source_opened
field. No network and no model call: the Anthropic API agent runs with a
stand-in client that raises the API's real credit error, every GeneralLlm
call is replaced, and Claude Code is a stand-in module, or the real
cc_forecaster.py with no CLI to run. .env is not loaded and placeholders
stand in for the keys.

    uv run python test_agent_chain.py

Part 1 runs the same scenarios on the code of BASE (git archive) and on this
code, each in its own process, and checks that the bot, the answers, the
records (but for the new field) and the log lines are the same whenever
nothing is refused for credit, or the new stand-ins are turned off. Parts 2
to 8 check the new paths; part 8 runs the real cc_forecaster.py with a
stand-in CLI written by this file (a Python script, no model).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import types
from types import SimpleNamespace

BASE = "74654f0"  # production before this change
HERE = os.path.dirname(os.path.abspath(__file__))
SECRET_NAMES = ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "OPENROUTER_FALLBACK_KEY", "ANTHROPIC_API_KEY",
                "ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "EXA_API_KEY", "PERPLEXITY_API_KEY",
                "CLAUDE_CODE_OAUTH_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
CONFIG_NAMES = ("ENSEMBLE_MODELS", "ENSEMBLE", "AGENT_MEMBER", "AGENT_MEMBER_SPEC", "AGENT_MEMBER_SPEC_FALL",
                "AGENT_FALLBACK", "AGENT_FALLBACK_SPEC", "AGENT_FALLBACK_TIME_LIMIT", "CLAUDE_ONLY_FALLBACK",
                "RESERVE_MODEL", "SHADOW_MODELS", "DIRECT_ANTHROPIC", "ANTHROPIC_FALLBACK", "EVIDENCE_PACKET",
                "MARKET_QUERY", "GAP_FILL", "SUPERVISOR", "RESEARCH_PROVIDERS", "FORECAST_MODEL", "RESEARCH_MODEL",
                "PARSER_MODEL", "RUN_DEADLINE_S", "CC_MAX_PARALLEL", "PANEL_SHARE", "CC_MEMBER_TIME_LIMIT",
                "CC_NOT_BEFORE", "CC_HOLD_FILE", "CLAUDE_BIN", "EXTRA_MODES", "RESOLUTION_FETCH", "MARKET_BASELINE",
                "CC_CODE_TOOL", "CC_CODE_TOOL_SELFTEST", "GITHUB_ACTIONS")
SONNET, SOL = "openrouter/anthropic/claude-sonnet-5.5", "openrouter/openai/gpt-6.2-sol"
API_AGENT, OPUS_AGENT = "agent/claude-sonnet-5-5@xhigh", "agent/claude-opus-5-5@xhigh"
CC_SONNET_AGENT, CC_OPUS_AGENT = "claudecode-agent/claude-sonnet-5-5@xhigh", "claudecode-agent/claude-opus-5-5@xhigh"
# The repository variables of production on 2026-11-29 that main.py reads.
PRODUCTION = {"ENSEMBLE_MODELS": SONNET, "AGENT_MEMBER": "1", "RESERVE_MODEL": SOL, "SUPERVISOR": "0", "GAP_FILL": "0",
              "PANEL_SHARE": "1", "EXTRA_MODES": "market_pulse"}
KEY = {"ANTHROPIC_API_KEY": "test-placeholder"}
CREDIT = ("Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or "
          "purchase credits.")
DASHES = chr(0x2013) + chr(0x2014)


def clean_environment() -> None:
    """No real key and no .env in this process; placeholders so the tournament setup is the one built."""
    import dotenv

    dotenv.load_dotenv = lambda *args, **kwargs: False
    for name in SECRET_NAMES + CONFIG_NAMES:
        os.environ.pop(name, None)
    os.environ.update({"METACULUS_TOKEN": "test-placeholder", "OPENROUTER_API_KEY": "test-placeholder",
                       # litellm would read its price list from the network when imported.
                       "LITELLM_LOCAL_MODEL_COST_MAP": "True"})


def set_env(values: dict, claude_only: dict | None = None) -> None:
    for name in CONFIG_NAMES + ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN") + tuple(claude_only or ()):
        os.environ.pop(name, None)
    os.environ.update(values)


def api_credit_error():
    """The Anthropic SDK's error when the credit is gone, as the API agent got it on 2026-11-03."""
    import anthropic
    import httpx2

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": CREDIT}, "request_id": "req_test"}
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.BadRequestError(f"Error code: 400 - {body}", response=response, body=body)


def litellm_credit_error():
    """litellm's error for the same refusal, as the Claude members and the research got it on 2026-11-14."""
    import litellm

    body = {"type": "error", "error": {"type": "invalid_request_error", "message": CREDIT}}
    return litellm.BadRequestError(message="AnthropicException - " + json.dumps(body), model="claude-sonnet-5-5",
                                   llm_provider="anthropic")


def question(post: int, project=(33169, "minibench", "question_series")):
    """A question as the bot reads it: a Fall one is question(..., FALL), a MiniBench one the default."""
    pid, slug, kind = project
    listed = {"tournament": [{"id": pid, "slug": slug}]} if kind == "tournament" else {
        "question_series": [{"id": pid, "slug": slug}]}
    return SimpleNamespace(
        id_of_post=post, id_of_question=post, page_url=f"https://example.invalid/q/{post}", default_project_id=pid,
        tournament_slugs=[slug], api_json={"projects": {"default_project": {"id": pid, "slug": slug, "type": kind},
                                                        **listed}},
        question_text=f"Question {post}?", resolution_criteria="criteria", fine_print="")


FALL = (33121, "fall-futureeval-2026", "tournament")


async def parse(text: str):
    found = re.findall(r"Probability:\s*(\d+)%", text)
    return float(found[-1]) / 100 if found else None


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.rows = []

    def emit(self, record):
        self.rows.append((record.levelname, record.getMessage()))

    def take(self, has="", level=None):
        return [m for lv, m in self.rows if has in m and (level is None or lv == level)]

    def lines(self):
        """As main.py prints them, the form alerts.py reads."""
        return [f"12:00:00 | {lv} | {m}" for lv, m in self.rows]


def attach(capture: Capture) -> None:
    for name in ("main", "bot"):
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        log.addHandler(capture)
        log.propagate = False


def read_records(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# ----------------------------------------------------------------------------
# Part 1, scenario mode: what one version of the code does (run in a process of its own per code folder)
# ----------------------------------------------------------------------------

def plain(obj) -> dict:
    """The simple settings of a forecaster, without object identities and without the new stand-in."""
    return json.loads(json.dumps({k: v for k, v in vars(obj).items() if k != "_stand_in"}, sort_keys=True,
                                 default=lambda o: type(o).__name__))


def scenario(code_dir: str) -> None:
    clean_environment()
    os.chdir(code_dir)
    sys.path.insert(0, code_dir)
    capture = Capture()
    attach(capture)
    import agent_forecaster
    import bot as bot_module
    import main
    from forecasting_tools import BinaryPrediction, GeneralLlm

    work = tempfile.mkdtemp(prefix="scenario_")
    os.environ["AGENT_CALL_LOG"] = os.path.join(work, "agent_calls.jsonl")
    log = os.path.join(work, "forecasts.jsonl")
    bot_module.FORECAST_LOG = log
    plan = {"agent": "ok", "direct": "ok", "parser": "ok"}
    calls = []

    async def fake_general(self, prompt, *args, **kwargs):
        calls.append(self.model)
        if self.model.startswith("anthropic/") and plan["direct"] == "error":
            raise RuntimeError("overloaded_error: the API is overloaded")
        if self.model.startswith("anthropic/") and plan["direct"] == "credit":
            raise litellm_credit_error()
        return f"analysis of {self.model}\nProbability: {40 if 'sonnet' in self.model else 60}%"

    async def fake_agent(self, prompt):
        calls.append(self.model)
        if plan["agent"] == "error":
            raise RuntimeError("overloaded_error: the API is overloaded")
        if plan["agent"] == "credit":
            raise api_credit_error()
        return "Resolution source: Example page https://example.invalid (opened: yes), 41 on 2026-11-28\nfacts\nProbability: 25%"

    async def fake_structure(text, output_type, *args, **kwargs):
        if plan["parser"] == "error":
            raise ValueError("Sampled outputs from structure_output are not the same")
        return BinaryPrediction(prediction_in_decimal=0.4)

    GeneralLlm.invoke = fake_general
    agent_forecaster.AgentForecaster.invoke = fake_agent
    bot_module.structure_output = fake_structure
    # Any import of cc_forecaster fails: nothing below may need Claude Code.
    sys.modules["cc_forecaster"] = None
    claude_only = dict(main.CLAUDE_ONLY)
    cases = {
        "production, the agent answers": ({**PRODUCTION, **KEY}, {}),
        "production, the agent fails (not for credit), AGENT_FALLBACK=credit": (
            {**PRODUCTION, **KEY, "AGENT_FALLBACK": "credit"}, {"agent": "error"}),
        "production, the agent refused for credit, AGENT_FALLBACK=0": (
            {**PRODUCTION, **KEY, "AGENT_FALLBACK": "0"}, {"agent": "credit"}),
        "production, no Anthropic key": (dict(PRODUCTION), {}),
        "production, the parser fails": ({**PRODUCTION, **KEY}, {"parser": "error"}),
        "claude only, the members answer": ({**PRODUCTION, **KEY, **claude_only}, {}),
        "claude only, a member fails (not for credit)": ({**PRODUCTION, **KEY, **claude_only}, {"direct": "error"}),
        "claude only, refused for credit, CLAUDE_ONLY_FALLBACK=0": (
            {**PRODUCTION, **KEY, **claude_only, "CLAUDE_ONLY_FALLBACK": "0"}, {"direct": "credit"}),
    }
    out = {}
    for label, (env, how) in cases.items():
        set_env(env, claude_only)
        plan.update({"agent": "ok", "direct": "ok", "parser": "ok", **how})
        only = "FORECAST_MODEL" in env
        main.FORECAST_MODEL = claude_only["FORECAST_MODEL"] if only else main._FORECAST
        main.RESEARCH_MODEL = claude_only["RESEARCH_MODEL"] if only else main._RESEARCH
        main.PARSER_MODEL = claude_only["PARSER_MODEL"] if only else main._PARSER
        if os.path.exists(log):
            os.remove(log)
        capture.rows.clear()
        calls.clear()
        b = main.build_bot(True, 1)
        built = list(capture.rows)
        capture.rows.clear()
        result = {}

        async def run_case() -> None:
            try:
                answers = []
                for post in (501, 502):
                    q = question(post, FALL if post == 501 else (33169, "minibench", "question_series"))
                    answers += [[n, p, t] for n, p, t in await b._ask_models(q, f"prompt {post}", parse)]
                result["answers"] = answers
            except Exception as exc:  # noqa: BLE001 - recorded and compared
                result["error"] = f"{type(exc).__name__}: {exc}"
            try:
                result["binary parse"] = await b._parse_binary("analysis\nProbability: 40%")
            except Exception as exc:  # noqa: BLE001
                result["binary parse"] = f"{type(exc).__name__}: {exc}"

        asyncio.run(run_case())
        records = read_records(log)
        out[label] = {
            "members": [[getattr(m, "record_name", m.model), type(getattr(m, "_agent", m)).__name__,
                         plain(getattr(m, "_agent", m))] for m in b._ensemble],
            "reserve": None if b._reserve is None else b._reserve[0],
            "build log": built,
            "result": result,
            "records": [{k: v for k, v in r.items() if k not in ("time", "source_opened")} for r in records],
            "record keys": sorted({k for r in records for k in r}),
            "source_opened": [[r["model"], r["role"], r.get("source_opened", "absent")] for r in records],
            "logs": capture.rows,
            "failures": b.model_failures,
            "calls": calls,
            "claude code loaded": sys.modules.get("cc_forecaster") is not None,
            "chain": [type(m).__name__ for m in b._ensemble],
        }
    print("SCENARIO_JSON:" + json.dumps(out, sort_keys=True, default=str))


if len(sys.argv) == 3 and sys.argv[1] == "--scenario":
    scenario(sys.argv[2])
    sys.exit(0)

# ----------------------------------------------------------------------------
# Test mode
# ----------------------------------------------------------------------------

os.chdir(HERE)
sys.path.insert(0, HERE)
clean_environment()
logging.getLogger().setLevel(logging.CRITICAL)
WORK = tempfile.mkdtemp(prefix="test_agent_chain_")
os.environ["AGENT_CALL_LOG"] = os.path.join(WORK, "agent_calls.jsonl")
os.environ["CC_CALL_LOG"] = os.path.join(WORK, "cc_calls.jsonl")

import agent_forecaster  # noqa: E402
import alerts  # noqa: E402
import anthropic_credit  # noqa: E402
import bot as bot_module  # noqa: E402
import main  # noqa: E402
from forecasting_tools import GeneralLlm  # noqa: E402

LOG = os.path.join(WORK, "forecasts.jsonl")
bot_module.FORECAST_LOG = LOG
CLAUDE_ONLY = dict(main.CLAUDE_ONLY)
capture = Capture()
attach(capture)
failures = 0


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


def fresh(env: dict) -> None:
    """A new process, as far as these checks go: environment, records, log lines and the credit latch."""
    set_env(env, CLAUDE_ONLY)
    anthropic_credit.reset()
    capture.rows.clear()
    if os.path.exists(LOG):
        os.remove(LOG)
    claude_only = "FORECAST_MODEL" in env
    main.FORECAST_MODEL = CLAUDE_ONLY["FORECAST_MODEL"] if claude_only else main._FORECAST
    main.RESEARCH_MODEL = CLAUDE_ONLY["RESEARCH_MODEL"] if claude_only else main._RESEARCH
    main.PARSER_MODEL = CLAUDE_ONLY["PARSER_MODEL"] if claude_only else main._PARSER


def rows(listed: list) -> list:
    """Records in a fixed order: the members' answers are written as each one arrives."""
    return sorted(listed, key=lambda r: (r[0], r[1], r[2]))


def records() -> list:
    return rows([[r["post_id"], r["role"], r["model"], r["forecast"], r.get("source_opened", "absent")]
                 for r in read_records(LOG)])


class FakeAnthropic:
    """anthropic.AsyncAnthropic for the real AgentForecaster: every request is refused for credit."""

    requests = 0

    def __init__(self, *args, **kwargs):
        self.messages = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def stream(self, **kwargs):
        FakeAnthropic.requests += 1
        return _RefusedStream()


class _RefusedStream:
    async def __aenter__(self):
        raise api_credit_error()

    async def __aexit__(self, *args):
        return False


import anthropic  # noqa: E402

anthropic.AsyncAnthropic = FakeAnthropic


class Fake:
    """A member or the reserve, by name."""

    def __init__(self, model, answer, record_name=None):
        self.model, self.answer = model, answer
        if record_name:
            self.record_name = record_name
        self.calls = 0

    async def invoke(self, prompt):
        self.calls += 1
        await asyncio.sleep(0)
        return self.answer


def with_fakes(b) -> "object":
    """The Sonnet member and the reserve replaced by fakes; the agent's seat stays as built."""
    b._ensemble = [m if m.model.startswith(("agent/", "claudecode")) or hasattr(m, "for_question")
                   else Fake(m.model, "analysis of Sonnet\nProbability: 40%") for m in b._ensemble]
    if b._reserve is not None:
        b._reserve = (b._reserve[0], Fake(b._reserve[0], "analysis of Sol\nProbability: 60%"))
    return b


def fake_cc(available=(True, ""), how="ok"):
    """A stand-in for cc_forecaster.py that follows its contract."""
    mod = types.ModuleType("cc_forecaster")

    class ClaudeCodeLimit(RuntimeError):
        pass

    class ClaudeCodeSkipped(RuntimeError):
        pass

    class ClaudeCodeCredential(RuntimeError):
        pass

    mod.s = {"available": 0, "deadline": "never set", "built": [], "calls": []}
    mod.how = how

    def available_():
        mod.s["available"] += 1
        return available

    def set_deadline(when):
        mod.s["deadline"] = when

    class ClaudeCodeForecaster:
        def __init__(self, spec):
            self.model = spec
            self.time_limit_s = 480

        @classmethod
        def from_spec(cls, spec):
            mod.s["built"].append(spec)
            return cls(spec)

        async def invoke(self, prompt):
            mod.s["calls"].append((self.model, prompt))
            if mod.how == "limit":
                raise ClaudeCodeLimit("You've hit your weekly limit, resets Mon 12:00am")
            if mod.how == "slow":
                await asyncio.sleep(5)
            if mod.how == "skipped":
                raise ClaudeCodeSkipped("100s left before the deadline, a call needs 150s")
            first = "Resolution source: Example page https://example.invalid (opened: no, it returned 403)\n" if (
                self.model.startswith("claudecode-agent/")) else ""
            return f"{first}answer of {self.model}\nProbability: 30%"

    mod.available, mod.set_deadline, mod.shutdown = available_, set_deadline, lambda: None
    mod.ClaudeCodeLimit, mod.ClaudeCodeSkipped, mod.ClaudeCodeCredential = ClaudeCodeLimit, ClaudeCodeSkipped, ClaudeCodeCredential
    mod.ClaudeCodeForecaster = ClaudeCodeForecaster
    sys.modules["cc_forecaster"] = mod
    return mod


def real_cc():
    """The real cc_forecaster.py, imported again so its process state is new."""
    sys.modules.pop("cc_forecaster", None)
    import cc_forecaster

    return cc_forecaster


def agent_seat(b):
    return next(m for m in b._ensemble if not isinstance(m, Fake))


# ----------------------------------------------------------------------------

def part_1() -> None:
    print(f"\n1. Without a refusal for credit, or with the stand-ins off, the bot of {BASE}")
    out = subprocess.run(["git", "-C", HERE, "archive", "--format=tar", BASE], capture_output=True)
    if out.returncode != 0:
        check(f"1. export of the code at {BASE}", out.stderr.decode("utf-8", "replace")[:200], "")
        return
    old_dir = tempfile.mkdtemp(prefix="base_")
    with tarfile.open(fileobj=io.BytesIO(out.stdout)) as tar:
        tar.extractall(old_dir, filter="data")
    env = {k: v for k, v in os.environ.items() if k not in SECRET_NAMES}
    env["PYTHONIOENCODING"] = "utf-8"
    # The width's default moved from 1.15 to 1.05 on 2026-12-09 (a shadow-board
    # promotion); this part compares the chain's wiring, so both sides build at 1.15.
    env["NUMERIC_WIDEN"] = "1.15"
    described = {}
    for label, folder in (("before", old_dir), ("now", HERE)):
        run = subprocess.run([sys.executable, os.path.abspath(__file__), "--scenario", folder],
                             capture_output=True, env=env, cwd=folder, timeout=600)
        text = run.stdout.decode("utf-8", "replace")
        found = [line for line in text.splitlines() if line.startswith("SCENARIO_JSON:")]
        if not found:
            check(f"1. scenarios {label}", run.stderr.decode("utf-8", "replace")[-1500:], "")
            return
        described[label] = json.loads(found[0][len("SCENARIO_JSON:"):])
    check("1. the code before has no stand-in (the comparison is not with itself)",
          os.path.exists(os.path.join(old_dir, "anthropic_credit.py")), False)
    def wiring(value):
        # The agent's system prompt is content, changed on purpose since
        # BASE (step 5 of the research order, 2026-12-03); this part checks
        # the chain's wiring, so the prompt text is left out of the comparison.
        if isinstance(value, dict):
            return {k: wiring(v) for k, v in value.items() if k != "system"}
        if isinstance(value, list):
            return [wiring(v) for v in value]
        return value

    for label, now in described["now"].items():
        before = described["before"][label]
        for key in ("members", "reserve", "build log", "result", "records", "logs", "failures", "calls",
                    "claude code loaded"):
            if key == "result" and "parser" in label:
                # Until 2026-12-23 a failed parser lost the binary answer; the code reads it now.
                check(f"1. {label}: binary answer kept", now[key].pop("binary parse"), 0.4)
                before[key].pop("binary parse")
            check(f"1. {label}: {key} as before", wiring(now[key]) == wiring(before[key]), True)
            if now[key] != before[key]:
                print(f"       before {before[key]}\n       now    {now[key]}")
        check(f"1. {label}: the records gain source_opened only",
              sorted(set(now["record keys"]) - set(before["record keys"])),
              ["source_opened"] if any(r[2] != "absent" for r in now["source_opened"]) else [])
    prod = described["now"]["production, the agent answers"]
    check("1. production: the agent's seat is a chain over the API agent", prod["chain"], ["_DirectFirst", "_AgentChain"])
    check("1. production: names in the pool", [a[0] for a in prod["result"]["answers"]], [SONNET, API_AGENT] * 2)
    check("1. production: source_opened on the agent member's records only", prod["source_opened"], [
        [SONNET, "member", "absent"], [API_AGENT, "member", True], [SOL, "shadow", "absent"]] * 2)
    off = described["now"]["production, the agent refused for credit, AGENT_FALLBACK=0"]
    check("1. AGENT_FALLBACK=0: the API agent alone, as before", off["chain"], ["_DirectFirst", "AgentForecaster"])
    only = described["now"]["claude only, the members answer"]
    check("1. claude only: members", [m[0] for m in only["members"]],
          ["openrouter/anthropic/claude-sonnet-5.5", "openrouter/anthropic/claude-opus-5.5"])
    check("1. claude only: no OpenRouter call", [c for c in only["calls"] if c.startswith("openrouter/")], [])


async def part_2() -> None:
    print("\n2. The agent refused for credit, Claude Code available: the agent on Claude Code answers")
    fresh({**PRODUCTION, **KEY})
    mod = fake_cc()
    FakeAnthropic.requests = 0
    b = with_fakes(main.build_bot(False, 1))
    seat = agent_seat(b)
    check("2. the seat", [type(seat).__name__, seat.record_name, seat._stand_in.spec], ["_AgentChain", API_AGENT, CC_SONNET_AGENT])
    check("2. Claude Code untouched until a refusal", [mod.s["available"], mod.s["built"]], [0, []])
    first = await b._ask_models(question(601), "prompt 601", parse)
    check("2. the pool, first question", [n for n, _, _ in first], [SONNET, CC_SONNET_AGENT])
    check("2. one request to the API", FakeAnthropic.requests, 1)
    check("2. stand-in built once, limit 410 for the CLI, run deadline set",
          [mod.s["built"], mod.s["calls"][0][0], b._ensemble[1]._stand_in._forecaster.time_limit_s,
           mod.s["deadline"] == main._STARTED + main.RUN_DEADLINE_S], [[CC_SONNET_AGENT], CC_SONNET_AGENT, 410, True])
    refusal = capture.take("The Anthropic API refused", "WARNING")
    check("2. one warning with the API's message, read by alerts.py",
          [len(refusal), anthropic_credit.CREDIT_PHRASE in refusal[0], "skip the API" in refusal[0]], [1, True, True])
    check("2. the latch holds the refusal", anthropic_credit.CREDIT_PHRASE in (anthropic_credit.latched() or ""), True)
    second = await b._ask_models(question(602), "prompt 602", parse)
    check("2. the pool, second question", [n for n, _, _ in second], [SONNET, CC_SONNET_AGENT])
    check("2. the second question skips the API (latch per process)", [FakeAnthropic.requests, len(mod.s["calls"])], [1, 2])
    check("2. records name who answered, source_opened from its first line", records(), rows([
        [601, "member", SONNET, 0.4, "absent"], [601, "member", CC_SONNET_AGENT, 0.3, False],
        [601, "shadow", SOL, 0.6, "absent"],
        [602, "member", SONNET, 0.4, "absent"], [602, "member", CC_SONNET_AGENT, 0.3, False],
        [602, "shadow", SOL, 0.6, "absent"]]))
    agent_log = read_records(os.environ["AGENT_CALL_LOG"])
    check("2. the API agent logged its refused call", [r["outcome"].startswith("error: BadRequestError") for r in agent_log][-1:], [True])
    issues = [title for title, _ in alerts.find_alerts(capture.lines(), [], None, 40)]
    check("2. alerts.py opens the credit issue, and no other", issues, ["Anthropic credit exhausted"])
    body = dict(alerts.find_alerts(capture.lines(), [], None, 40))["Anthropic credit exhausted"]
    check("2. the issue says where the seat went", ["Claude Code" in body, "AGENT_FALLBACK" in body], [True, True])

    print("\n2b. Latch already set: the first question goes straight to Claude Code")
    fresh({**PRODUCTION, **KEY})
    mod = fake_cc()
    FakeAnthropic.requests = 0
    anthropic_credit.latch(api_credit_error())
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(611), "prompt 611", parse)
    check("2b. no API request, Claude Code answered", [FakeAnthropic.requests, [n for n, _, _ in answers]], [0, [SONNET, CC_SONNET_AGENT]])


async def part_3() -> None:
    print("\n3. Claude Code not available: the reserve covers the seat, as before")
    fresh({**PRODUCTION, **KEY, "CLAUDE_BIN": os.path.join(WORK, "no-such-claude.exe")})
    cc = real_cc()
    FakeAnthropic.requests = 0
    b = with_fakes(main.build_bot(False, 1))
    first = await b._ask_models(question(621), "prompt 621", parse)
    check("3. the pool, first question", [n for n, _, _ in first], [SONNET, SOL])
    failed = capture.take(f"{API_AGENT} (member) failed", "WARNING")
    check("3. the member's failure carries the API's message (alerts.py reads it)",
          [len(failed), anthropic_credit.CREDIT_PHRASE in failed[0], "CreditExhausted" in failed[0]], [1, True, True])
    skipped = capture.take("skipped: Claude Code CLI not found", "WARNING")
    check("3. one line says why Claude Code cannot run", len(skipped), 1)
    second = await b._ask_models(question(622), "prompt 622", parse)
    check("3. the pool, second question", [n for n, _, _ in second], [SONNET, SOL])
    check("3. the API is not asked again, the CLI not probed again",
          [FakeAnthropic.requests, len(capture.take("skipped: Claude Code CLI not found"))], [1, 1])
    check("3. records: the reserve joins as a member", records(), rows([
        [621, "member", SONNET, 0.4, "absent"], [621, "shadow", SOL, 0.6, "absent"], [621, "member", SOL, 0.6, "absent"],
        [622, "member", SONNET, 0.4, "absent"], [622, "shadow", SOL, 0.6, "absent"], [622, "member", SOL, 0.6, "absent"]]))
    check("3. the real module held nothing", cc.limit_reached(), None)

    print("\n3b. Claude Code on hold (CC_NOT_BEFORE): the reserve covers the seat")
    fresh({**PRODUCTION, **KEY, "CC_NOT_BEFORE": "2099-01-01T00:00:00"})
    real_cc()
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(631), "prompt 631", parse)
    check("3b. the pool", [n for n, _, _ in answers], [SONNET, SOL])
    check("3b. the hold is logged", len(capture.take("held until 2099-01-01 00:00 UTC by CC_NOT_BEFORE")), 1)

    print("\n3c. Claude Code at its usage limit: the reserve covers the seat")
    fresh({**PRODUCTION, **KEY})
    fake_cc(how="limit")
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(641), "prompt 641", parse)
    check("3c. the pool", [n for n, _, _ in answers], [SONNET, SOL])
    issues = sorted(title for title, _ in alerts.find_alerts(capture.lines(), [], None, 40))
    check("3c. alerts.py opens both issues", issues, ["Anthropic credit exhausted", "Claude Code usage limit reached"])

    print("\n3d. Claude Code too slow: its own time limit, then the reserve")
    fresh({**PRODUCTION, **KEY, "AGENT_FALLBACK_TIME_LIMIT": "0.5"})
    fake_cc(how="slow")
    b = with_fakes(main.build_bot(False, 1))
    start = time.monotonic()
    answers = await b._ask_models(question(651), "prompt 651", parse)
    check("3d. the pool, within the limit", [[n for n, _, _ in answers], time.monotonic() - start < 3], [[SONNET, SOL], True])
    check("3d. the failure says the stand-in gave no answer in time",
          len(capture.take(f"TimeoutError: {CC_SONNET_AGENT} gave no answer in")), 1)

    print("\n3e. Claude Code skips the call (deadline): the reserve covers the seat")
    fresh({**PRODUCTION, **KEY})
    fake_cc(how="skipped")
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(655), "prompt 655", parse)
    check("3e. the pool", [n for n, _, _ in answers], [SONNET, SOL])


async def part_4() -> None:
    print("\n4. Other failures and settings")
    asked = []

    async def overloaded(self, prompt):
        asked.append(prompt)
        raise RuntimeError("overloaded_error")

    async def failing(posts, env=None, **cc) -> tuple:
        """The pools of these questions while every call of the API agent fails with an error not for credit."""
        fresh({**PRODUCTION, **KEY, **(env or {})})
        mod = fake_cc(**cc)
        asked.clear()
        saved = agent_forecaster.AgentForecaster.invoke
        agent_forecaster.AgentForecaster.invoke = overloaded
        try:
            b = with_fakes(main.build_bot(False, 1))
            pools = [[n for n, _, _ in await b._ask_models(question(p), f"prompt {p}", parse)] for p in posts]
        finally:
            agent_forecaster.AgentForecaster.invoke = saved
        return pools, mod

    failed = f"{API_AGENT} (member) failed: RuntimeError: overloaded_error"
    pools, mod = await failing([661], {"AGENT_FALLBACK": "credit"})
    check("4. AGENT_FALLBACK=credit, a failure not for credit: raised at once, reserve joins",
          [pools, len(capture.take(failed))], [[[SONNET, SOL]], 1])
    check("4. no latch and Claude Code untouched", [anthropic_credit.latched(), mod.s["available"], mod.s["built"]], [None, 0, []])

    pools, mod = await failing([662, 663])
    check("4. a failure not for credit: Claude Code answers, question by question", pools, [[SONNET, CC_SONNET_AGENT]] * 2)
    check("4. nothing latched, the API asked again for the second question",
          [anthropic_credit.latched(), asked, len(mod.s["calls"]), mod.s["built"]],
          [None, ["prompt 662", "prompt 663"], 2, [CC_SONNET_AGENT]])
    check("4. records name who answered", records(), rows([
        [p, "member", m, f, s] for p in (662, 663)
        for m, f, s in ((SONNET, 0.4, "absent"), (CC_SONNET_AGENT, 0.3, False))]
        + [[p, "shadow", SOL, 0.6, "absent"] for p in (662, 663)]))
    check("4. one warning per question with the API's error, no failed member, no alert",
          [len(capture.take(f"{API_AGENT} failed (RuntimeError: overloaded_error)", "WARNING")), len(capture.take(failed)),
           [title for title, _ in alerts.find_alerts(capture.lines(), [], None, 40)]], [2, 0, []])

    pools, mod = await failing([665, 666, 667])
    found = alerts.find_alerts(capture.lines(), [], None, 40)
    check("4. three failures in a run: one alert of its own, with the API's error",
          [[title for title, _ in found], "RuntimeError: overloaded_error)" in found[0][1], pools],
          [["The agent's API is failing"], True, [[SONNET, CC_SONNET_AGENT]] * 3])

    for how, why in ((dict(how="limit"), "its usage limit"), (dict(how="skipped"), "the run's deadline"),
                     (dict(available=(False, "no credential")), "no credential")):
        pools, mod = await failing([664], **how)
        check(f"4. neither answers ({why}): the API's own error, reserve joins",
              [pools, len(capture.take(failed)), anthropic_credit.latched()], [[[SONNET, SOL]], 1, None])

    fresh({**PRODUCTION, **KEY, "AGENT_FALLBACK": "0"})
    b = main.build_bot(False, 1)
    check("4. AGENT_FALLBACK=0: the API agent alone", type(b._ensemble[-1]).__name__, "AgentForecaster")

    fresh({**PRODUCTION, **KEY, "AGENT_FALLBACK_SPEC": "claudecode-agent/claude-opus-5-5@high"})
    b = main.build_bot(False, 1)
    check("4. AGENT_FALLBACK_SPEC names the stand-in", b._ensemble[-1]._stand_in.spec, "claudecode-agent/claude-opus-5-5@high")

    fresh({**PRODUCTION, **KEY, "AGENT_FALLBACK_SPEC": "openrouter/anthropic/claude-opus-5.5"})
    b = main.build_bot(False, 1)
    check("4. a spec that is not Claude Code: warning, the API agent alone",
          [type(b._ensemble[-1]).__name__, len(capture.take("is not a Claude Code forecaster", "WARNING"))], ["AgentForecaster", 1])

    fresh({**PRODUCTION, **KEY, "AGENT_FALLBACK_TIME_LIMIT": "soon"})
    b = main.build_bot(False, 1)
    check("4. a limit that is not seconds: warning, the API agent alone",
          [type(b._ensemble[-1]).__name__, len(capture.take("AGENT_FALLBACK_TIME_LIMIT", "WARNING"))], ["AgentForecaster", 1])

    fresh({**PRODUCTION, **KEY, "ENSEMBLE_MODELS": f"claudecode/claude-sonnet-5-5@high|{SONNET}",
           "AGENT_FALLBACK_SPEC": "claudecode/claude-sonnet-5-5@high"})
    fake_cc()
    b = main.build_bot(False, 1)
    check("4. a stand-in that is already a member: warning, the API agent alone",
          [type(b._ensemble[-1]).__name__, len(capture.take("already answers as a member", "WARNING"))], ["AgentForecaster", 1])

    fresh(dict(PRODUCTION))
    b = main.build_bot(False, 1)
    check("4. no Anthropic key: no agent member, as before", [getattr(m, "record_name", m.model) for m in b._ensemble], [SONNET])

    fresh({**PRODUCTION, **KEY, "AGENT_MEMBER_SPEC": CC_OPUS_AGENT})
    fake_cc()
    b = main.build_bot(False, 1)
    check("4. an agent on Claude Code already: no chain", [type(b._ensemble[-1]).__name__, b._ensemble[-1].model],
          ["ClaudeCodeForecaster", CC_OPUS_AGENT])


async def part_5() -> None:
    print("\n5. AGENT_MEMBER_SPEC_FALL: an agent of its own on the Fall tournament's questions")
    check("5. a Fall question", main._in_tournament(question(1, FALL), 33121), True)
    check("5. a MiniBench question", main._in_tournament(question(2), 33121), False)
    other = question(3)
    other.default_project_id = 99
    other.api_json["projects"]["tournament"] = [{"id": 33121, "slug": "fall-futureeval-2026"}]
    check("5. listed in the Fall tournament under another default project", main._in_tournament(other, 33121), True)
    check("5. by slug", main._in_tournament(question(4, FALL), "fall-futureeval-2026"), True)
    check("5. a question without projects", main._in_tournament(SimpleNamespace(), 33121), False)

    fresh({**PRODUCTION, **KEY})
    b = main.build_bot(False, 1)
    check("5. unset: one agent everywhere", type(b._ensemble[-1]).__name__, "_AgentChain")
    fresh({**PRODUCTION, **KEY, "AGENT_MEMBER_SPEC_FALL": API_AGENT})
    b = main.build_bot(False, 1)
    check("5. the same spec: one agent everywhere", type(b._ensemble[-1]).__name__, "_AgentChain")

    fresh({**PRODUCTION, **KEY, "AGENT_MEMBER_SPEC_FALL": OPUS_AGENT})
    mod = fake_cc()
    seen = []

    async def by_model(self, prompt):
        seen.append(self.model)
        return f"Resolution source: Example (opened: yes)\nanswer of {self.api_model}\nProbability: {20 if 'opus' in self.api_model else 25}%"

    saved = agent_forecaster.AgentForecaster.invoke
    agent_forecaster.AgentForecaster.invoke = by_model
    try:
        b = with_fakes(main.build_bot(False, 1))
        seat = agent_seat(b)
        check("5. the seat", [type(seat).__name__, seat.model, seat._chosen._stand_in.spec, seat._default._stand_in.spec],
              ["_SeatByTournament", "agent/claude-sonnet-5-5", CC_OPUS_AGENT, CC_SONNET_AGENT])
        check("5. the bot's log line names both", len(capture.take(f"{API_AGENT} ({OPUS_AGENT} on tournament 33121)")), 1)
        fall = await b._ask_models(question(701, FALL), "prompt 701", parse)
        mini = await b._ask_models(question(702), "prompt 702", parse)
    finally:
        agent_forecaster.AgentForecaster.invoke = saved
    check("5. Fall question: Opus", [n for n, _, _ in fall], [SONNET, OPUS_AGENT])
    check("5. MiniBench question: Sonnet", [n for n, _, _ in mini], [SONNET, API_AGENT])
    check("5. each API agent asked once", seen, ["agent/claude-opus-5-5", "agent/claude-sonnet-5-5"])
    check("5. records", [r for r in records() if r[1] == "member"], rows([
        [701, "member", SONNET, 0.4, "absent"], [701, "member", OPUS_AGENT, 0.2, True],
        [702, "member", SONNET, 0.4, "absent"], [702, "member", API_AGENT, 0.25, True]]))

    print("\n5b. The Fall agent refused for credit: its own stand-in, the same model on Claude Code")
    FakeAnthropic.requests = 0
    b = with_fakes(main.build_bot(False, 1))
    fall = await b._ask_models(question(711, FALL), "prompt 711", parse)
    mini = await b._ask_models(question(712), "prompt 712", parse)
    check("5b. Fall: Opus on Claude Code; MiniBench: Sonnet on Claude Code, without asking the API",
          [[n for n, _, _ in fall], [n for n, _, _ in mini], FakeAnthropic.requests],
          [[SONNET, CC_OPUS_AGENT], [SONNET, CC_SONNET_AGENT], 1])

    print("\n5c. A Fall agent that cannot run: the Fall questions get the other agent")
    fresh({**PRODUCTION, **KEY, "AGENT_MEMBER_SPEC_FALL": CC_OPUS_AGENT})
    fake_cc(available=(False, "Claude Code CLI not found"))
    b = main.build_bot(False, 1)
    check("5c. one agent, two warnings", [type(b._ensemble[-1]).__name__,
                                          len(capture.take("Claude Code agent member of the Fall tournament skipped")),
                                          len(capture.take("AGENT_MEMBER_SPEC_FALL", "WARNING"))], ["_AgentChain", 1, 1])

    print("\n5d. A Fall agent on Claude Code, and a Claude Code shadow of the same name")
    fresh({**PRODUCTION, **KEY, "AGENT_MEMBER_SPEC_FALL": CC_OPUS_AGENT, "SHADOW_MODELS": f"{CC_OPUS_AGENT},{CC_SONNET_AGENT}"})
    fake_cc()
    b = with_fakes(main.build_bot(False, 1))
    check("5d. the seated one is not run again as a shadow", [n for n, _ in b._cc_shadows], [CC_SONNET_AGENT])
    fall = await b._ask_models(question(721, FALL), "prompt 721", parse)
    check("5d. the Fall question gets the Claude Code agent", [n for n, _, _ in fall], [SONNET, CC_OPUS_AGENT])

    print("\n5e. No default agent (no key), a Fall agent on Claude Code: the seat is empty on MiniBench")
    fresh({**PRODUCTION, "AGENT_MEMBER_SPEC_FALL": CC_OPUS_AGENT})
    fake_cc()
    b = with_fakes(main.build_bot(False, 1))
    fall = await b._ask_models(question(731, FALL), "prompt 731", parse)
    mini = await b._ask_models(question(732), "prompt 732", parse)
    check("5e. Fall: the agent; MiniBench: the reserve joins", [[n for n, _, _ in fall], [n for n, _, _ in mini]],
          [[SONNET, CC_OPUS_AGENT], [SONNET, SOL]])


async def part_6() -> None:
    print("\n6. Claude-only runs (Market Pulse): a member refused for credit answers on Claude Code")
    env = {**PRODUCTION, **KEY, **CLAUDE_ONLY}
    fresh(env)
    mod = fake_cc()
    b = main.build_bot(False, 1)
    check("6. the members' stand-ins", [m._stand_in.spec for m in b._ensemble],
          ["claudecode/claude-sonnet-5-5@high", "claudecode/claude-opus-5-5@high"])
    direct, backup = [], []
    for member in b._ensemble:
        async def refuse(prompt, _m=member.model):
            direct.append(_m)
            raise litellm_credit_error()

        async def openrouter(prompt, _m=member.model):
            backup.append(_m)
            return "should never be asked\nProbability: 99%"

        member._direct.invoke, member._backup.invoke = refuse, openrouter
    first = await b._ask_models(question(801), "prompt 801", parse)
    second = await b._ask_models(question(802), "prompt 802", parse)
    names = ["claudecode/claude-sonnet-5-5@high", "claudecode/claude-opus-5-5@high"]
    check("6. answered by Claude Code, both questions", [[n for n, _, _ in first], [n for n, _, _ in second]], [names, names])
    # The first member refused latches the process, so the other one, asked
    # after it, already goes straight to Claude Code.
    check("6. the API asked once in the process, OpenRouter never", [len(direct), backup], [1, []])
    check("6. run deadline 720 s in these runs", mod.s["deadline"] == main._STARTED + 720, True)
    check("6. limit of a Claude Code member", [m._stand_in._forecaster.time_limit_s for m in b._ensemble], [230, 230])
    check("6. records name who answered, no source_opened", records(), rows([
        [801, "member", names[0], 0.3, "absent"], [801, "member", names[1], 0.3, "absent"],
        [802, "member", names[0], 0.3, "absent"], [802, "member", names[1], 0.3, "absent"]]))

    print("\n6b. Claude-only, Claude Code not available: the member fails, still without OpenRouter")
    fresh(env)
    fake_cc(available=(False, "Claude Code CLI not found"))
    b = main.build_bot(False, 1)
    backup = []
    for member in b._ensemble:
        async def refuse(prompt):
            raise litellm_credit_error()

        async def openrouter(prompt, _m=member.model):
            backup.append(_m)
            return "should never be asked\nProbability: 99%"

        member._direct.invoke, member._backup.invoke = refuse, openrouter
    try:
        await b._ask_models(question(811), "prompt 811", parse)
        outcome = "answered"
    except RuntimeError as exc:
        outcome = str(exc)
    check("6b. every member failed, OpenRouter never asked", [outcome, backup], ["every forecasting model failed on this question", []])
    check("6b. the failures carry the API's message", all(anthropic_credit.CREDIT_PHRASE in m for m in capture.take("(member) failed")), True)

    print("\n6c. Claude-only, CLAUDE_ONLY_FALLBACK=0, and a failure not for credit: as before")
    fresh({**env, "CLAUDE_ONLY_FALLBACK": "0"})
    b = main.build_bot(False, 1)
    check("6c. no stand-in", [m._stand_in for m in b._ensemble], [None, None])
    fresh(env)
    mod = fake_cc()
    b = main.build_bot(False, 1)
    for member in b._ensemble:
        async def overloaded(prompt):
            raise RuntimeError("overloaded_error")

        member._direct.invoke = overloaded
    try:
        await b._ask_models(question(821), "prompt 821", parse)
    except RuntimeError:
        pass
    check("6c. a failure not for credit fails the member, no Claude Code", [anthropic_credit.latched(), mod.s["calls"]], [None, []])

    print("\n6d. The parser and the research on the Anthropic API")
    fresh(env)
    b = main.build_bot(False, 1)
    structured = []

    async def refused_parser(*args, **kwargs):
        structured.append(1)
        raise litellm_credit_error()

    saved = bot_module.structure_output
    bot_module.structure_output = refused_parser
    try:
        value = await b._parse_binary("analysis\n**Probability: 37%**")
        check("6d. binary read by code when the parser is refused", [value, len(structured)], [0.37, 1])
        check("6d. the refusal is latched", anthropic_credit.CREDIT_PHRASE in (anthropic_credit.latched() or ""), True)
        value = await b._parse_binary("analysis\nProbability: 12%")
        check("6d. once latched, the parser is not asked", [value, len(structured)], [0.12, 1])
        try:
            await b._parse_binary("analysis without the line")
            outcome = "parsed"
        except anthropic_credit.CreditExhausted as exc:
            outcome = anthropic_credit.CREDIT_PHRASE in str(exc)
        check("6d. no probability line: the refusal is raised", outcome, True)
        fresh({**PRODUCTION, **KEY})
        b2 = main.build_bot(False, 1)
        try:
            await b2._parse_binary("analysis\nProbability: 37%")
            outcome = "parsed"
        except Exception as exc:  # noqa: BLE001
            outcome = type(exc).__name__
        check("6d. a parser on OpenRouter: read by code too, nothing latched",
              [outcome, anthropic_credit.latched()], ["parsed", None])
    finally:
        bot_module.structure_output = saved

    fresh({**env, "RESOLUTION_FETCH": "0", "MARKET_BASELINE": "0"})
    b = main.build_bot(False, 1)
    researcher = b.get_llm("researcher")
    asked = []

    async def refused_research(prompt):
        asked.append(1)
        raise litellm_credit_error()

    researcher.invoke = refused_research
    q = question(831)
    first = await b.run_research(q)
    second = await b.run_research(question(832))
    check("6d. research: asked once, then not again, and it still returns", [len(asked), first, second], [1, "", ""])
    failed = capture.take("Research provider Primary web research failed")
    check("6d. both failures logged with the API's message",
          [len(failed), all(anthropic_credit.CREDIT_PHRASE in m for m in failed)], [2, True])


# A stand-in for the Claude Code CLI, run by the real cc_forecaster.py (CLAUDE_BIN names a .py file): no model and no
# network. It answers --version and, for a prompt on standard input, plays the case the prompt names ("CASE ok").
FAKE_CLI = r'''
import json, sys, time
argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print("2.1.325 (Claude Code)")
    sys.exit(0)
text = sys.stdin.buffer.read().decode("utf-8")
def arg(name):
    return argv[argv.index(name) + 1] if name in argv else ""
model = arg("--model")
case = "limit" if "CASE limit" in text else "slow" if "CASE slow" in text else "ok"
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
emit({"type": "system", "subtype": "init", "apiKeySource": "none", "claude_code_version": "2.1.325", "model": model,
      "tools": sorted(t for t in arg("--tools").split(",") if t), "mcp_servers": [], "skills": [], "slash_commands": [],
      "agents": [], "permissionMode": json.loads(arg("--settings") or "{}").get("permissions", {}).get("defaultMode"),
      "plugins": [{"name": "cc-plugin-agents-md", "path": "builtin"}]})
if case == "limit":
    emit({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "rateLimitType": "seven_day",
                                                          "resetsAt": int(time.time()) + 86400, "isUsingOverage": False}})
    emit({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429, "num_turns": 1,
          "result": "You've hit your weekly limit, resets Nov 30, 10pm (UTC)", "usage": {}, "modelUsage": {}})
    sys.exit(1)
emit({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "rateLimitType": "seven_day", "utilization": 0.4,
                                                      "isUsingOverage": False}})
if case == "slow":
    time.sleep(30)
answer = ("Resolution source: Example page https://example.invalid (opened: yes), 41 on 2026-11-28\n"
          "No newer facts found.\nAnalysis.\nProbability: 31%\nA remark after the block.")
emit({"type": "assistant", "message": {"model": model, "role": "assistant", "content": [{"type": "text", "text": answer}]}})
emit({"type": "result", "subtype": "success", "is_error": False, "result": answer, "num_turns": 4, "stop_reason": "end_turn",
      "duration_ms": 100, "total_cost_usd": 0.01, "usage": {"input_tokens": 10, "output_tokens": 20},
      "modelUsage": {model: {"inputTokens": 10, "outputTokens": 20, "costUSD": 0.01}}})
'''
BINARY_PROMPT = 'Your interview question is:\nWill it happen? CASE {case}\n\nThe last thing you write is your final answer as: "Probability: ZZ%", 0-100'


async def part_8() -> None:
    print("\n8. The real cc_forecaster.py behind the agent's seat, with a stand-in CLI")
    cli = os.path.join(WORK, "fake_claude.py")
    with open(cli, "w", encoding="utf-8") as fh:
        fh.write(FAKE_CLI)
    base = {**PRODUCTION, **KEY, "CLAUDE_BIN": cli, "CLAUDE_CODE_OAUTH_TOKEN": "test-placeholder"}

    fresh(base)
    cc = real_cc()
    FakeAnthropic.requests = 0
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(901), BINARY_PROMPT.format(case="ok"), parse)
    seat = agent_seat(b)
    check("8. the agent on Claude Code answered, its text cut after the answer block",
          [[n for n, _, _ in answers], answers[1][2].endswith("Probability: 31%")], [[SONNET, CC_SONNET_AGENT], True])
    calls = read_records(os.environ["CC_CALL_LOG"])
    check("8. the CLI call ran with the stand-in's limit and the run's deadline",
          [seat._stand_in._forecaster.time_limit_s, calls[-1]["time_limit_s"] <= 410, calls[-1]["outcome"],
           cc._STATE["deadline"] == main._STARTED + main.RUN_DEADLINE_S], [410, True, "ok", True])
    check("8. source_opened from the real answer", [r for r in records() if r[2] == CC_SONNET_AGENT],
          [[901, "member", CC_SONNET_AGENT, 0.31, True]])

    print("\n8b. The real module at its usage limit: the reserve covers the seat, and the next question too")
    fresh(base)
    cc = real_cc()
    b = with_fakes(main.build_bot(False, 1))
    first = await b._ask_models(question(911), BINARY_PROMPT.format(case="limit"), parse)
    second = await b._ask_models(question(912), BINARY_PROMPT.format(case="ok"), parse)
    check("8b. the pools", [[n for n, _, _ in first], [n for n, _, _ in second]], [[SONNET, SOL], [SONNET, SOL]])
    check("8b. one CLI run, the limit latched by the module", [len([c for c in read_records(os.environ["CC_CALL_LOG"])
                                                                     if c.get("question", "").endswith("CASE limit")]),
                                                                bool(cc.limit_reached())], [1, True])
    issues = sorted(title for title, _ in alerts.find_alerts(capture.lines(), [], None, 40))
    check("8b. alerts.py opens both issues", issues, ["Anthropic credit exhausted", "Claude Code usage limit reached"])

    print("\n8c. Too little time before the run's deadline: the module skips the call, the reserve covers the seat")
    fresh({**base, "RUN_DEADLINE_S": str(round(time.time() - main._STARTED + 100))})
    real_cc()
    b = with_fakes(main.build_bot(False, 1))
    answers = await b._ask_models(question(921), BINARY_PROMPT.format(case="ok"), parse)
    check("8c. the pool", [n for n, _, _ in answers], [SONNET, SOL])
    check("8c. skipped for the deadline", len(capture.take("ClaudeCodeSkipped: ")), 1)

    print("\n8d. The CLI call too slow: stopped at its limit, the reserve covers the seat")
    fresh({**base, "AGENT_FALLBACK_TIME_LIMIT": "3"})
    real_cc()
    b = with_fakes(main.build_bot(False, 1))
    start = time.monotonic()
    answers = await b._ask_models(question(931), BINARY_PROMPT.format(case="slow"), parse)
    check("8d. the pool, well before the CLI's 30 s", [[n for n, _, _ in answers], time.monotonic() - start < 20],
          [[SONNET, SOL], True])
    check("8d. a timeout", len(capture.take(f"{API_AGENT} (member) failed: TimeoutError")), 1)


def part_7() -> None:
    print("\n7. source_opened, alerts and the workflow")
    cases = [
        ("Resolution source: CDC page https://example.invalid (opened: yes), 41 cases on 2026-11-28\nmore", True),
        ("\n\n**Resolution source:** CDC page **(opened: no, it returned 403)**\nmore", False),
        ("Resolution source: CDC page (Opened: YES)", True),
        ("Probability: 20%", None),
        ("The resolution source was opened: yes, see below\n(opened: yes)", None),
        ("", None),
    ]
    for text, want in cases:
        label = text.strip().splitlines()[0][:50] if text.strip() else "(empty)"
        check(f"7. first line {label!r}", bot_module._source_opened(text), want)
    check("7. only an agent member gets the field", [
        bot_module._agent_fields(API_AGENT, "member", "Resolution source: x (opened: yes)"),
        bot_module._agent_fields(CC_OPUS_AGENT, "member", "x"),
        bot_module._agent_fields(API_AGENT, "shadow", "Resolution source: x (opened: yes)"),
        bot_module._agent_fields(SONNET, "member", "Resolution source: x (opened: yes)"),
    ], [{"source_opened": True}, {"source_opened": None}, None, None])
    check("7. the phrase alerts.py reads is the one it read before", anthropic_credit.CREDIT_PHRASE, "credit balance is too low")
    check("7. no alert without the phrase", alerts.find_alerts(["12:00:00 | INFO | all good"], [], None, 40), [])
    check("7. probability lines", [bot_module._read_probability(t) for t in (
        "x\nProbability: 37%", "Probability: 10%\nlater\n- Probability: 64.5 %", "**Probability:** 5%", "no line",
        "Probability: 150%")], [0.37, 0.645, 0.05, None, None])
    check("7. refused() reads the billing error type", [anthropic_credit.refused("{'type': 'billing_error'}"),
                                                        anthropic_credit.refused("overloaded_error")], [True, False])
    with open(os.path.join(HERE, ".github", "workflows", "forecast.yml"), encoding="utf-8") as fh:
        workflow = fh.read()
    passed = [name for name in ("AGENT_MEMBER_SPEC_FALL", "AGENT_FALLBACK", "AGENT_FALLBACK_SPEC",
                                "AGENT_FALLBACK_TIME_LIMIT", "CLAUDE_ONLY_FALLBACK")
              if f"{name}: ${{{{ vars.{name} }}}}" in workflow]
    check("7. the workflow passes the new variables", len(passed), 5)
    with open(os.path.join(HERE, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    check("7. README rows for the new variables", [f"| `{n}` |" in readme for n in (
        "AGENT_MEMBER_SPEC_FALL", "AGENT_FALLBACK", "AGENT_FALLBACK_SPEC", "AGENT_FALLBACK_TIME_LIMIT", "CLAUDE_ONLY_FALLBACK")],
          [True] * 5)
    changed = ["main.py", "bot.py", "alerts.py", "anthropic_credit.py", "README.md", "test_agent_chain.py",
               os.path.join(".github", "workflows", "forecast.yml")]
    dashed = []
    for name in changed:
        with open(os.path.join(HERE, name), encoding="utf-8") as fh:
            if any(d in fh.read() for d in DASHES):
                dashed.append(name)
    check("7. no en or em dash in the changed files", dashed, [])


part_1()
asyncio.run(part_2())
asyncio.run(part_3())
asyncio.run(part_4())
asyncio.run(part_5())
asyncio.run(part_6())
asyncio.run(part_8())
part_7()
print(f"\n{'All checks passed' if not failures else f'{failures} check(s) FAILED'}")
sys.exit(1 if failures else 0)
