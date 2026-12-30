"""
Offline checks of the research step's time limits (claude_search.py and the
AskNews calls of bot.py). No model call and no request: stand-in clients.

    uv run python test_claude_search.py

1. a normal reply: the text, the pages found, and the instructions sent
2. a paused turn is resumed, with the same instructions
3. a stream that never ends: at the deadline the text and pages so far
4. the same with nothing found: SearchTimeout
5. bot._provider: SearchTimeout is not retried on OpenRouter, another error is
6. AskNews that never answers is cut, on both of its paths
7. an outside cancellation is not taken for the deadline
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from types import SimpleNamespace

os.environ["ANTHROPIC_API_KEY"] = "test-placeholder"
os.environ.pop("DIRECT_ANTHROPIC", None)
os.environ.pop("ANTHROPIC_FALLBACK", None)

import claude_search as cs  # noqa: E402

failures = 0


def check(name: str, ok: bool, detail: object = "") -> None:
    global failures
    failures += not ok
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if not ok else ""), flush=True)


TEXT = {"type": "text", "text": "Status quo: 41 on 2026-12-30."}
FOUND = {"type": "web_search_tool_result", "content": [{"url": "https://a.example/x", "title": "Page A", "page_age": "1 day ago"}]}


class Stream:
    """One streamed message; `hang` never finishes after its blocks."""

    def __init__(self, blocks, stop="end_turn", hang=False, started=True):
        self.message = SimpleNamespace(content=blocks, stop_reason=stop)
        self.hang, self.started = hang, started

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def current_message_snapshot(self):
        assert self.started, "no message yet"
        return self.message

    async def get_final_message(self):
        if self.hang:
            await asyncio.sleep(60)
        return self.message


def client(*streams):
    sent, queue = [], list(streams)

    class Client:
        def __init__(self, **kwargs):
            self.messages = SimpleNamespace(stream=self.stream)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, **kwargs):
            sent.append(kwargs)
            return queue.pop(0)

    cs.anthropic = SimpleNamespace(AsyncAnthropic=Client)
    return sent


def run(coro):
    start = time.monotonic()
    try:
        out = asyncio.run(coro)
    except BaseException as exc:  # noqa: BLE001 - the checks look at its type
        out = exc
    return out, time.monotonic() - start


# 1
sent = client(Stream([FOUND, TEXT]))
out, _ = run(cs.research("question"))
check("1. text and pages found", isinstance(out, str) and out.startswith("Status quo") and "https://a.example/x" in out, out)
check("1. no notice about the time limit", "time limit" not in str(out), out)
system = sent[0]["system"]
check("1. the search count is in the instructions and matches the tool", "at most 6 searches" in system and sent[0]["tools"][0]["max_uses"] == 6, system[:120])
check("1. the instructions say what a result is and that a refusal is final",
      "json.loads" in system and "Never sleep, wait or retry" in system and '{"query": "..."}' in system, system)

# 2
sent = client(Stream([FOUND], stop="pause_turn"), Stream([TEXT]))
out, _ = run(cs.research("question"))
check("2. resumed after a pause", len(sent) == 2 and sent[1]["system"] == sent[0]["system"] and "Status quo" in str(out) and "Page A" in str(out), out)

# 3
client(Stream([FOUND, TEXT], hang=True))
out, took = run(cs.research("question", deadline=0.2))
check("3. cut at the deadline with what there was", took < 5 and isinstance(out, str) and "Status quo" in out and "Page A" in out and "time limit" in out, (took, out))
client(Stream([FOUND], stop="pause_turn"), Stream([], hang=True, started=False))
out, took = run(cs.research("question", deadline=0.2))
check("3. pages of an earlier turn kept when the next one never starts", took < 5 and isinstance(out, str) and "Page A" in out, (took, out))

# 4
client(Stream([], hang=True, started=False))
out, took = run(cs.research("question", deadline=0.2))
check("4. nothing found: SearchTimeout", took < 5 and isinstance(out, cs.SearchTimeout), (took, repr(out)))

# 5, 6
import forecasting_tools  # noqa: E402

import bot as bot_module  # noqa: E402

bot = object.__new__(bot_module.ForecasterBot)
asked = []


class Router:
    def __init__(self, **kwargs):
        asked.append(kwargs["model"])

    async def invoke(self, prompt):
        return "from OpenRouter"


bot_module.GeneralLlm = Router


def provider(name, slugs=()):
    question = SimpleNamespace(question_text="q", tournament_slugs=list(slugs))
    return run(bot._provider(name, question, "prompt"))


async def timed_out(prompt):
    raise cs.SearchTimeout("nothing found")


async def broken(prompt):
    raise RuntimeError("500")


cs.research = timed_out
out, _ = provider("anthropic-search")
check("5. a search out of time is not repeated on OpenRouter", isinstance(out, cs.SearchTimeout) and not asked, (repr(out), asked))
cs.research = broken
out, _ = provider("anthropic-search")
check("5. another failure still goes to OpenRouter", out == "from OpenRouter" and len(asked) == 1, (repr(out), asked))


class Searcher:
    async def get_formatted_news_async(self, query):
        await asyncio.sleep(60)


async def latest(searcher, query):
    await asyncio.sleep(60)


forecasting_tools.AskNewsSearcher = Searcher
bot_module._asknews_latest = latest
check("6. the limit leaves room for a normal answer", bot_module.ASKNEWS_LIMIT_S >= 60, bot_module.ASKNEWS_LIMIT_S)
bot_module.ASKNEWS_LIMIT_S = 0.2
for slugs in ((), ("minibench-1",)):
    out, took = provider("asknews", slugs)
    check(f"6. AskNews cut at its limit {slugs}", took < 5 and isinstance(out, TimeoutError), (took, repr(out)))


# 7
import importlib  # noqa: E402

importlib.reload(cs)


async def cancelled():
    client(Stream([FOUND, TEXT], hang=True))
    task = asyncio.create_task(cs.research("question", deadline=30))
    await asyncio.sleep(0.1)
    task.cancel()
    await task


out, took = run(cancelled())
check("7. a cancellation goes through", took < 5 and isinstance(out, asyncio.CancelledError), (took, repr(out)))

for path in ("claude_search.py", "test_claude_search.py"):
    text = open(path, encoding="utf-8").read()
    check(f"no en or em dash in {path}", chr(0x2013) not in text and chr(0x2014) not in text)

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
