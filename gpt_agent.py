"""
The agentic forecaster on a GPT model: agent_forecaster.py's instructions,
limits and answer check, with OpenAI's web search through the OpenRouter key
and cc_code_tool.py's fetch_raw and run_python as local tools.

Why it exists: on 109 resolved Fall 2026 questions the average of Metaculus's
own Opus and GPT-6 Astra agents scored 3.3 points per question above its Opus
agent alone (90% interval +0.9 to +5.9), while the average of its two Claude
agents gained 0.3. The gain comes from mixing model families, so this agent is
pooled with the Opus one (AGENT_PARTNER_SPEC, bot._ask_models).

- web_search is OpenAI's hosted tool (search, open a page, find in it), run by
  the API inside a request. Metaculus is blocked in it.
- fetch_raw and run_python are cc_code_tool.py's MCP server, started per call
  as a child process with a bare environment (it refuses to work when it can
  see a secret). Without Docker run_python answers that it is not available.

Only OPENROUTER_API_KEY is used, so the Claude-only tournaments (Market Pulse)
never get this agent (main.CLAUDE_ONLY).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import uuid
from typing import Any

import httpx

import agent_forecaster as af
import cc_code_tool

logger = logging.getLogger(__name__)

URL = "https://openrouter.ai/api/v1/responses"
KEY_URL = "https://openrouter.ai/api/v1/key"
# Metaculus, and a competing bot's site that publishes its forecasts (it came
# up in a test search on 2026-12-23).
BLOCKED_DOMAINS = [*af.BLOCKED_DOMAINS, "agenticlearning.ai"]
MAX_OUTPUT_TOKENS = 32000
MAX_ROUNDS = 14  # requests per call; the last ones may not use the tools
# Upstream USD after which no tool may be used and the answer is asked for. The
# search budget is only asked for in the instructions: this and MAX_ROUNDS end
# a call that ignores it.
COST_CAP = 2.0
# USD the sponsored key must still have for a call to start: the parser, the
# reserve and the rest of the season's questions live on the same key, and a
# call cost 1.25 on average in the first run on the runner (2026-12-23).
KEY_FLOOR = 25.0
_KEEP_ENV = ("PATH", "HOME", "SYSTEMROOT", "TEMP", "TMP", "DOCKER_HOST")

# What differs from agent_forecaster._SYSTEM: the tools. Each passage has to be
# there (test_gpt_agent.py), so an edit of that text cannot leave this one stale.
_TOOL_TEXT = (
    (
        "web_search, web_fetch, a Python code_execution sandbox (call web_search and web_fetch from inside your "
        "code when that helps you filter or compute) and allow_url. Inside the code, "
        '`await web_search({{"query": q}})` and `await web_fetch({{"url": u}})` return a JSON string, so parse it '
        "with json.loads: it holds a list, for a search one item per result with \"title\", \"url\", \"page_age\" "
        "and \"content\", for a fetch one item with \"content\" (the page's text), and an item with \"error_code\" "
        "when the call failed. Variables and files stay in the sandbox for the whole task, also after allow_url, so "
        "never fetch the same page twice.",
        "web_search (it also opens pages and finds text in them), fetch_raw (downloads one public URL as it is: a "
        "CSV, JSON, API response or page, saved for run_python in data/) and run_python (Python 3.12, standard "
        "library only, no network).",
    ),
    ("download the CSV, JSON or table with web_fetch and sum, count or extrapolate",
     "download the CSV, JSON or table with fetch_raw and sum, count or extrapolate with run_python"),
    (
        "web_fetch can only open URLs that already appear in the conversation. To open a URL you built yourself (an "
        "API query, a CSV export, a filtered data view), pass it to allow_url first, then fetch it. ",
        "fetch_raw opens any public URL, including one you build yourself (an API query, a CSV export, a filtered "
        "data view). ",
    ),
    ("do not look for other forecasters' predictions or comments on this question.",
     "do not look for other forecasters' or forecasting bots' predictions or comments on this question, on any site."),
)


def system_text() -> str:
    text = af._SYSTEM
    for old, new in _TOOL_TEXT:
        if old not in text:
            raise RuntimeError(f"agent_forecaster._SYSTEM no longer has: {old[:60]}")
        text = text.replace(old, new)
    return text


class _Tools:
    """cc_code_tool.py's server for one call: JSON-RPC, one message per line."""

    def __init__(self) -> None:
        self.proc: asyncio.subprocess.Process | None = None
        self.specs: list[dict] = []
        self._id = 0

    async def __aenter__(self) -> "_Tools":
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", os.path.abspath(cc_code_tool.__file__), *cc_code_tool.server_args(),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            env={k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV}, limit=8_000_000,
        )
        await self._ask("initialize", {"protocolVersion": cc_code_tool.PROTOCOL_VERSIONS[0]})
        self.specs = [
            {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
            for t in (await self._ask("tools/list", {}))["tools"]
            # The workflow's check of the sandbox's isolation failed: no code runs.
            if not (t["name"] == cc_code_tool.TOOL_NAME and os.getenv("CC_CODE_TOOL_SELFTEST") == "fail")
        ]
        return self

    async def _ask(self, method: str, params: dict) -> dict:
        self._id += 1
        self.proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}) + "\n").encode())
        await self.proc.stdin.drain()
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                raise RuntimeError("the tool server stopped")
            msg = json.loads(line)
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(msg["error"].get("message", "tool error"))
                return msg["result"]

    async def call(self, name: str, arguments: str) -> str:
        """One tool call. A bad call or a dead server is told to the model, which can go on without it."""
        try:
            result = await self._ask("tools/call", {"name": name, "arguments": json.loads(arguments or "{}")})
            return "\n".join(c.get("text", "") for c in result.get("content", []))
        except (ValueError, RuntimeError, OSError) as exc:
            return f"The tool failed: {str(exc)[:200]}. Continue without it."

    async def __aexit__(self, *exc: Any) -> None:
        if self.proc is not None and self.proc.returncode is None:
            # SIGTERM: the server stops its containers before it exits.
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except (asyncio.TimeoutError, TimeoutError):
                self.proc.kill()


class GptAgent(af.AgentForecaster):
    """`model` is an OpenRouter id ("openai/gpt-6.3-astra"); recorded as "gpt-agent/<model>@<effort>"."""

    PREFIX = "gpt-agent/"

    def __init__(self, model: str, effort: str = "high", max_tool_uses: int = 16, time_limit_s: int = 450) -> None:
        self._openrouter_id = model
        self.api_model = model.split("/")[-1]  # names the event files
        self.effort = effort
        self.max_tool_uses, self.time_limit_s = int(max_tool_uses), int(time_limit_s)
        self.search_cap = self.fetch_cap = self.max_tool_uses // 2
        self.system = system_text()
        self.model = f"{self.PREFIX}{model}"
        self.record_name = f"{self.model}@{effort}"
        self.calls: list[dict] = []

    @classmethod
    def from_spec(cls, spec: str) -> "GptAgent":
        model, _, effort = spec.strip().removeprefix(cls.PREFIX).partition("@")
        effort = effort.strip() or "high"
        if effort not in af.EFFORTS or not model.startswith("openai/"):
            raise ValueError(f"expected {cls.PREFIX}openai/<model>@<effort>, not {spec!r}")
        return cls(model, effort, time_limit_s=int((os.getenv("AGENT_TIME_LIMIT") or "").strip() or 450))

    def _cost(self, s: dict) -> float | None:
        return round(s.get("upstream_cost", 0.0), 4)

    async def _key_left(self, client: httpx.AsyncClient) -> float | None:
        """USD left on the key; None when it has no limit or cannot be read (the call then goes on)."""
        try:
            r = await client.get(KEY_URL, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, timeout=20)
            left = (r.json().get("data") or {}).get("limit_remaining")
            return None if left is None else float(left)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not read the OpenRouter balance: {type(exc).__name__}")
            return None

    async def _post(self, client: httpx.AsyncClient, body: dict) -> dict:
        for attempt in range(3):
            r = await client.post(URL, json=body, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
            try:
                data = r.json()
            except ValueError:
                data = {"error": {"message": f"HTTP {r.status_code}, not JSON"}}
            if r.status_code < 400 and not data.get("error"):
                return data
            if attempt < 2 and r.status_code in (408, 429, 500, 502, 503, 504):
                await asyncio.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {str(data.get('error'))[:300]}")
        raise AssertionError("unreachable")

    async def _turn(self, client: httpx.AsyncClient, items: list[dict], tools: list[dict], s: dict, live: dict,
                    no_tools: bool = False) -> list[dict]:
        """
        One request; its output is added to `items` and returned. `tools` is
        the same list on every request of a call, also when no tool may be
        used any more (no_tools): the list is the start of the cached prefix,
        and taking tools out of it charged the whole history again (about 0.70
        of the 1.80 USD of a call that reached its caps, 2026-12-28).
        session_id keeps the requests of a call on one provider's cache.
        """
        body = {
            "model": self._openrouter_id, "input": items, "tools": tools,
            "reasoning": {"effort": self.effort}, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False, "include": ["reasoning.encrypted_content"],
            "session_id": live.setdefault("session_id", uuid.uuid4().hex),
        }
        if no_tools:
            body["tool_choice"] = "none"
        data = await self._post(client, body)
        output, usage = data.get("output") or [], data.get("usage") or {}
        s["requests"] += 1
        s["stop_reasons"].append(data.get("status"))
        cached = (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
        s["input_tokens"] += (usage.get("input_tokens") or 0) - cached
        s["cache_read_tokens"] += cached
        s["output_tokens"] += usage.get("output_tokens") or 0
        # Per request [input, of it from the cache, output], to see a lost cache.
        s.setdefault("usage_by_request", []).append([usage.get("input_tokens") or 0, cached, usage.get("output_tokens") or 0])
        s["upstream_cost"] = s.get("upstream_cost", 0.0) + (
            (usage.get("cost_details") or {}).get("upstream_inference_cost") or usage.get("cost") or 0.0)
        for item in output:
            action = item.get("action") or {}
            if item.get("type") != "web_search_call":
                continue
            if action.get("type") == "search":
                s["web_search_requests"] += 1
                s["queries"].append(str(action.get("query") or action.get("queries") or "")[:200])
            elif action.get("url"):
                s["web_fetch_requests"] += 1
                s["fetches"].append({"url": str(action["url"])[:300], "ok": item.get("status") == "completed"})
        items.extend(output)
        live.setdefault("blocks", []).extend(output)
        return output

    @staticmethod
    def _text(output: list[dict]) -> str:
        return "".join(
            c.get("text", "") for item in output if item.get("type") == "message"
            for c in item.get("content") or [] if c.get("type") == "output_text"
        ).strip()

    async def _run(self, prompt: str, s: dict, live: dict) -> str:
        if not os.getenv("OPENROUTER_API_KEY", "").strip():
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        # The instructions as the first message, not in `instructions`: since
        # GPT-6.2 that field goes after the history and is never cached.
        system = self.system.format(today=self._today(), searches=self.search_cap, fetches=self.fetch_cap,
                                    minutes=max(1, round(self.time_limit_s / 60)))
        items: list[dict] = [
            {"type": "message", "role": role, "content": [{"type": "input_text", "text": body}]}
            for role, body in (("developer", system), ("user", prompt))
        ]
        search = {"type": "web_search", "filters": {"blocked_domains": BLOCKED_DOMAINS}}
        text = ""
        async with httpx.AsyncClient(timeout=float(self.time_limit_s)) as client, _Tools() as local:
            left = await self._key_left(client)
            if left is not None and left < KEY_FLOOR:
                raise RuntimeError(f"the key has ${left:.2f} left, below the ${KEY_FLOOR:.0f} kept for the other calls")
            tools = [search, *local.specs]
            for number in range(MAX_ROUNDS):
                spent = number >= MAX_ROUNDS - 2 or s.get("upstream_cost", 0.0) >= COST_CAP
                if spent and items[-1].get("role") != "user":
                    items.append({"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "The research budget is used up. Write your final answer now."}]})
                output = await self._turn(client, items, tools, s, live, no_tools=spent)
                calls = [i for i in output if i.get("type") == "function_call"]
                if not calls:
                    text = self._text(output)
                    break
                results = [await local.call(c["name"], c.get("arguments", "")) for c in calls]
                for call, result in zip(calls, results):
                    if call["name"] == cc_code_tool.TOOL_NAME:
                        s["code_runs"] += 1
                    else:
                        s["web_fetch_requests"] += 1
                        s["fetches"].append({"url": str(call.get("arguments"))[:300], "ok": result.startswith("Saved")})
                    reply = {"type": "function_call_output", "call_id": call["call_id"], "output": result}
                    items.append(reply)
                    live["blocks"].append(reply)
            answer = af.finish_answer(text, prompt)
            if answer is None:
                s["repaired"] = True
                fmt = af._FORMATS.get(af._kind(prompt) or "", "the answer format the task specified")
                items.append({"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": af._REPAIR.format(fmt=fmt)}]})
                answer = af.finish_answer(text + "\n\n" + self._text(
                    await self._turn(client, items, tools, s, live, no_tools=True)), prompt)
        if answer is None:
            raise RuntimeError(f"no {af._kind(prompt) or 'final'} answer block in the reply (stops: {s['stop_reasons']})")
        return answer
