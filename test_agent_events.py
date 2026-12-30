"""
Offline checks of AGENT_EVENTS_DIR in agent_forecaster: each call's response
blocks land in a file of their own, fetched page text kept, opaque bytes
(signatures, encrypted search content, base64 documents) dropped. No API call.

    uv run python test_agent_events.py
"""
import asyncio
import json
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

import agent_forecaster as af

WORK = tempfile.mkdtemp(prefix="agent_events_")
os.environ["AGENT_CALL_LOG"] = os.path.join(WORK, "agent_calls.jsonl")
os.environ["AGENT_EVENTS_DIR"] = os.path.join(WORK, "events")

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    failures += 0 if ok else 1


BLOCKS = [
    {"type": "thinking", "thinking": "plan", "signature": "x" * 500},
    {"type": "redacted_thinking", "data": "y" * 500},
    {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "cpi 2026"}},
    {"type": "web_search_tool_result", "tool_use_id": "s1", "content": [
        {"type": "web_search_result", "url": "https://a.example", "title": "A", "encrypted_content": "z" * 900}]},
    {"type": "server_tool_use", "id": "f1", "name": "web_fetch", "input": {"url": "https://a.example"}},
    {"type": "web_fetch_tool_result", "tool_use_id": "f1", "content": {
        "type": "web_fetch_result", "url": "https://a.example",
        "content": {"type": "document", "source": {"type": "text", "media_type": "text/plain",
                                                   "data": "CPI rose 3.217% in October"}}}},
    {"type": "web_fetch_tool_result", "tool_use_id": "f2", "content": {
        "type": "web_fetch_result", "url": "https://b.example/x.pdf",
        "content": {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                   "data": "JVBERi0" * 100}}}},
    {"type": "text", "text": "Final answer: 3.2"},
]

stripped = af._strip_opaque(BLOCKS)
dump = json.dumps(stripped)
check("1. signature dropped", "x" * 50 not in dump)
check("2. redacted thinking data dropped", "y" * 50 not in dump)
check("3. encrypted search content dropped", "z" * 50 not in dump)
check("4. base64 document dropped", "JVBERi0JVBERi0" not in dump)
check("5. fetched page text kept", "CPI rose 3.217% in October" in dump)
check("6. query, URLs and text kept", all(t in dump for t in ("cpi 2026", "https://a.example", "Final answer: 3.2")))
check("7. input left unchanged", BLOCKS[0].get("signature") == "x" * 500)

agent = af.AgentForecaster.__new__(af.AgentForecaster)
agent.calls = []
agent.api_model = "claude-test"
agent.effort = "high"
s = {"question": "Will CPI rise?", "kind": "numeric"}
agent._keep_events({"blocks": BLOCKS}, s)
folder = os.environ["AGENT_EVENTS_DIR"]
files = os.listdir(folder) if os.path.isdir(folder) else []
check("8. one file written, its name on the call record", len(files) == 1 and s.get("events_file") == (files or [None])[0], str(files))
if files:
    with open(os.path.join(folder, files[0]), encoding="utf-8") as fh:
        saved = json.load(fh)
    check("9. file holds question and stripped blocks",
          saved.get("question") == "Will CPI rise?" and saved.get("blocks") == stripped)

s2 = {"question": "q"}
agent._keep_events({}, s2)
check("10. no blocks, no file", len(os.listdir(folder)) == 1 and "events_file" not in s2)


# Claude Opus 5.6 refuses its earlier thinking blocks when the system prompt
# changed since: one forecast keeps one date, even across midnight UTC.
class _Stream:
    def __init__(self, kwargs):
        sent.append(kwargs)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def get_final_message(self):
        return SimpleNamespace(stop_reason="end_turn", content=[], usage=None)


sent, dates = [], iter(["2026-12-23", "2026-12-24", "2026-12-25"])
client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: _Stream(kw)))
dated = af.AgentForecaster(model="claude-opus-5-6", effort="xhigh")
dated._today = lambda: next(dates)
dated._add_usage = lambda *_: None
live = {}
for _ in range(2):
    asyncio.run(dated._request(client, [], [], {"requests": 0, "stop_reasons": []}, live))
check("11. one system prompt per forecast", sent[0]["system"] == sent[1]["system"] and "2026-12-23" in sent[0]["system"])
asyncio.run(dated._request(client, [], [], {"requests": 0, "stop_reasons": []}, {}))
check("12. the next forecast reads the new date", "2026-12-23" not in sent[2]["system"])
check("13. Opus 5.6 has a list price", "claude-opus-5-6" in af.PRICES)

# The code sandbox of one forecast stays the same over its requests; a new
# forecast gets its own; an expired one is replaced once, any other error rises.
import anthropic  # noqa: E402
import httpx  # noqa: E402


def refusal(message):
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.BadRequestError(message, response=response, body=None)


class _Boxed(_Stream):
    async def get_final_message(self):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(stop_reason="end_turn", content=[], usage=None, container=reply and SimpleNamespace(id=reply))


client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: _Boxed(kw)))
boxed = af.AgentForecaster(model="claude-opus-5-6", effort="xhigh")
boxed._add_usage = lambda *_: None


def requests(n):
    live, s = {}, {"requests": 0, "stop_reasons": []}
    del sent[:]
    for _ in range(n):
        asyncio.run(boxed._request(client, [], [], s, live))
    return [kw.get("container") for kw in sent], s


replies = ["c1", None, "c1"]
got = requests(3)[0]
check("14. later requests keep the sandbox, also after a reply without one", got == [None, "c1", "c1"], str(got))
replies = ["c2"]
check("15. the next forecast starts in a sandbox of its own", requests(1)[0] == [None])
replies = ["c1", refusal("Container c1 has expired"), "c3", "c3"]
got, s = requests(3)
check("16. an expired sandbox: the same request once more without it", got == [None, "c1", None, "c3"] and s["container_lost"], str(got))
replies = ["c1", refusal("messages: roles must alternate")]
try:
    requests(2)
    check("17. any other refusal is raised", False)
except anthropic.BadRequestError:
    check("17. any other refusal is raised", len(sent) == 2)
text = boxed.system.format(today="d", searches=6, fetches=6, minutes=8)
check("18. the instructions name the format of a search inside code",
      'await web_search({"query": q})' in text and "json.loads" in text and "{{" not in text)

os.environ["AGENT_EVENTS_DIR"] = ""
s3 = {"question": "q"}
agent._keep_events({"blocks": BLOCKS}, s3)
check("11. variable empty, nothing written", len(os.listdir(folder)) == 1 and "events_file" not in s3)

shutil.rmtree(WORK, ignore_errors=True)
print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
