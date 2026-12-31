"""
gpt_agent.py and its place beside the Opus agent (bot._ask_models). No network
and no model call; the tool server is the real one, without Docker.

    uv run python test_gpt_agent.py
"""
import asyncio
import os
import tempfile
from types import SimpleNamespace

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["OPENROUTER_API_KEY"] = "placeholder"
os.environ["AGENT_CALL_LOG"] = os.path.join(tempfile.mkdtemp(), "calls.jsonl")
os.environ.pop("AGENT_EVENTS_DIR", None)
import bot as B
import gpt_agent as G
import main

PROMPT = 'Your interview question is:\nWill it?\n\n"Probability: ZZ%", 0-100'
OPUS, GPT, SONNET = "agent/claude-opus-5-5@xhigh", "gpt-agent/openai/gpt-6.3-astra@high", "openrouter/anthropic/claude-sonnet-5.5"


def said(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def reply(*output, cost=0.1):
    return {"status": "completed", "output": list(output),
            "usage": {"input_tokens": 10, "output_tokens": 5, "cost_details": {"upstream_inference_cost": cost}}}


def drive(*replies, left=100.0):
    """The agent on canned replies: (answer or exception name, request bodies, stats)."""
    agent, bodies, queue = G.GptAgent.from_spec(GPT), [], list(replies)

    async def post(client, body):
        bodies.append({**body, "input": list(body["input"])})
        return queue.pop(0)

    async def key_left(client):
        return left

    agent._post, agent._key_left = post, key_left
    try:
        out = asyncio.run(agent.invoke(PROMPT))
    except Exception as exc:  # noqa: BLE001
        out = type(exc).__name__
    return out, bodies, agent.calls[-1]


# The instructions fit this agent's tools, and Metaculus is blocked in the search.
text = G.system_text()
assert not any(w in text for w in ("allow_url", "web_fetch", "code_execution")) and "fetch_raw" in text
assert "or on the site, repository or report of another forecasting bot" in text
call = {"type": "function_call", "name": "fetch_raw", "call_id": "c1", "arguments": '{"url": "https://www.metaculus.com/x"}'}
out, bodies, stats = drive(reply(call), reply(said("Resolution source: x (opened: no, y)\nProbability: 30%\nbye")))
assert out.endswith("Probability: 30%"), out
assert bodies[0]["model"] == "openai/gpt-6.3-astra" and bodies[0]["store"] is False
search = bodies[0]["tools"][0]
assert search["type"] == "web_search"
assert search["filters"]["blocked_domains"] == ["metaculus.com", "agenticlearning.ai", "hugo0.com"]
assert [t["name"] for t in bodies[0]["tools"][1:]] == ["run_python", "fetch_raw"]
# The real tool server answered, and refused Metaculus.
result = bodies[1]["input"][-1]
assert result["type"] == "function_call_output" and result["output"].startswith("Not downloaded"), result
assert stats["cost_usd"] == 0.2 and stats["outcome"] == "ok"
os.environ["CC_CODE_TOOL_SELFTEST"] = "fail"
_, bodies, _ = drive(reply(said("Probability: 5%")))
assert [t.get("name") for t in bodies[0]["tools"][1:]] == ["fetch_raw"]
del os.environ["CC_CODE_TOOL_SELFTEST"]
# A reply without the answer block is repaired once, without tools; past the cost cap the tools go.
out, bodies, stats = drive(reply(said("no block")), reply(said("Probability: 12%")))
assert out.endswith("Probability: 12%") and stats["repaired"] and bodies[1]["tool_choice"] == "none"
out, bodies, _ = drive(reply(call, cost=G.COST_CAP), reply(said("Probability: 9%")))
assert out.endswith("9%") and bodies[1]["tool_choice"] == "none"
# What the cache needs: every request starts like the one before it (the same tools, also when none may be used, the
# instructions as the first message, the history only added to) and carries one session id.
look = {"type": "web_search_call", "status": "completed", "action": {"type": "search", "query": "x"}}
out, bodies, stats = drive(*[reply(look, call) for _ in range(G.MAX_ROUNDS - 2)], reply(said("Probability: 9%")))
assert len(bodies) == G.MAX_ROUNDS - 1 and [b.get("tool_choice") for b in bodies] == [None] * (G.MAX_ROUNDS - 2) + ["none"]
assert all(b["tools"] == bodies[0]["tools"] and "instructions" not in b for b in bodies)
assert len({b["session_id"] for b in bodies}) == 1 and bodies[0]["session_id"] != drive(reply(said("Probability: 5%")))[1][0]["session_id"]
assert bodies[0]["input"][0]["role"] == "developer" and "expert forecaster" in bodies[0]["input"][0]["content"][0]["text"]
assert all(b["input"][:len(a["input"])] == a["input"] for a, b in zip(bodies, bodies[1:]))
assert stats["usage_by_request"] == [[10, 0, 5]] * len(bodies)
assert drive(reply(said("no")), reply(said("no")))[0] == "RuntimeError"
# A key near its limit is kept for the other calls; one that cannot be read does not stop the agent.
out, bodies, _ = drive(reply(said("Probability: 5%")), left=G.KEY_FLOOR - 1)
assert out == "RuntimeError" and not bodies
assert drive(reply(said("Probability: 5%")), left=None)[0].endswith("5%")


def ask(opus, gpt, second=None, numeric=False, project=None):
    """(published answers, records) of _ask_models; None makes a forecaster fail."""
    def fake(name, *values):
        queue = list(values)

        async def invoke(prompt):
            v = queue.pop(0)
            if v is None:
                raise RuntimeError("down")
            return f"{v}"
        return SimpleNamespace(model=name, record_name=name, invoke=invoke)

    seat = fake(OPUS, opus, second)
    me = SimpleNamespace(
        _ensemble=[fake(SONNET, 0.9), seat], _agent_seat=seat, _agent_alone=True, _agent_twice=numeric,
        _agent_partner=fake(GPT, gpt), _reserve=None, _shadows=[], _deferred_shadows=[], _cc_queue=[], _cc_shadows=[],
        model_failures={}, _gap_agent=None, _supervisor=None)
    if project is not None:
        me._agent_partner = main._SeatByTournament(None, me._agent_partner, main.FALL_PROJECT_ID)
    rec = []
    saved, B._record = B._record, lambda q, name, role, p, extra=None: rec.append((role, name, p))
    q = B.NumericQuestion.model_construct(page_url="u", default_project_id=project) if numeric else SimpleNamespace(
        page_url="u", default_project_id=project)

    async def parse(text):
        return float(text)
    try:
        answers = asyncio.run(B.ForecasterBot._ask_models(me, q, "p", parse))
    finally:
        B._record = saved
    return [(n, p) for n, p, _ in answers], sorted(rec), answers[0][2]


got, rec, head = ask(0.2, 0.4)
assert got == [(OPUS, 0.2), (GPT, 0.4)] and "pooled as equals" in head
assert rec == sorted([("member", OPUS, 0.2), ("member", GPT, 0.4), ("benched", SONNET, 0.9)])
# The partner fails: the Opus agent alone. The Opus agent fails: the partner alone. Both: the old pool.
assert ask(0.2, None)[0] == [(OPUS, 0.2)]
got, rec, _ = ask(None, 0.4)
assert got == [(GPT, 0.4)] and rec == sorted([("member", GPT, 0.4), ("benched", SONNET, 0.9)])
assert ask(None, None)[0] == [(SONNET, 0.9)]
# On numbers the second Opus run steps aside for the partner, and stands in when the partner fails.
got, rec, _ = ask(0.2, 0.4, 0.3, numeric=True)
assert got == [(OPUS, 0.2), (GPT, 0.4)] and ("shadow", OPUS + B.TWICE_SUFFIX, 0.3) in rec
assert ask(0.2, None, 0.3, numeric=True)[0] == [(OPUS, 0.2), (OPUS + B.TWICE_SUFFIX, 0.3)]
# The first Opus run fails and the second answers: the second is the agent's answer, recorded once, under its plain name.
got, rec, head = ask(None, 0.4, 0.3, numeric=True)
assert got == [(OPUS, 0.3), (GPT, 0.4)] and "pooled as equals" in head
assert rec == sorted([("member", OPUS, 0.3), ("member", GPT, 0.4), ("benched", SONNET, 0.9)])
assert ask(None, None, 0.3, numeric=True)[0] == [(OPUS, 0.3)]
assert ask(None, 0.4, None, numeric=True)[0] == [(GPT, 0.4)]
# On the Fall tournament only: a MiniBench question keeps the two Opus runs.
assert ask(0.2, 0.4, project=main.FALL_PROJECT_ID)[0] == [(OPUS, 0.2), (GPT, 0.4)]
assert ask(0.2, 0.4, project=33228)[0] == [(OPUS, 0.2)]
assert ask(0.2, 0.4, 0.3, numeric=True, project=33228)[0] == [(OPUS, 0.2), (OPUS + B.TWICE_SUFFIX, 0.3)]
# AGENT_PARTNER_TOURNAMENTS lists several, by id or slug: MiniBench by its slug, which stays from round to round.
gpt = SimpleNamespace(model=GPT, record_name=GPT)
seat = main._SeatByTournament(None, gpt, *main._ids_from_env("NOT_SET", [main.FALL_PROJECT_ID]))
mini = SimpleNamespace(default_project_id=33240, api_json={"projects": {"default_project": {"id": 33240, "slug": "minibench"}}})
fall, spring, pulse = (SimpleNamespace(default_project_id=i) for i in (main.FALL_PROJECT_ID, 33232, 33131))
assert [seat.for_question(q) for q in (fall, spring, mini, pulse)] == [gpt, None, None, None]
os.environ["AGENT_PARTNER_TOURNAMENTS"] = "33121, 33232,minibench"
seat = main._SeatByTournament(None, gpt, *main._ids_from_env("AGENT_PARTNER_TOURNAMENTS", [main.FALL_PROJECT_ID]))
assert [seat.for_question(q) for q in (fall, spring, mini, pulse)] == [gpt, gpt, gpt, None]
wf = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".github", "workflows", "forecast.yml"), encoding="utf-8").read()
assert "AGENT_PARTNER_TOURNAMENTS: ${{ vars.AGENT_PARTNER_TOURNAMENTS }}" in wf
# Market Pulse runs never get it.
assert main.CLAUDE_ONLY["AGENT_PARTNER_SPEC"] == ""
print("test_gpt_agent: OK")
