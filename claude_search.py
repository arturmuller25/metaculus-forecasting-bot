"""
Claude web research through the Anthropic API, with the server-side web
search tool, for the "anthropic-search" research provider.

The same search engine OpenRouter uses for Claude's ":online" models, but paid
by the bot maker's own Anthropic credit instead of the tournament key: that
provider cost about $0.25 of the key per question (tokens plus search fees),
the largest single item after the GPT research. The reply keeps Claude's text
and appends the sources it cited, so the forecasters can see where each
claim came from.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

MAX_TOKENS = 8000
MAX_CONTINUATIONS = 3
# Seconds for the whole search. The client's own timeout only covers silence
# on the stream, and the stream is never silent: with its searches used up,
# Claude took the refusal for a passing rate limit and slept and retried in the
# code sandbox (34 of 116 production passes from 2026-12-10 to 12-30 carry
# that message; two rehearsals waited 15 and 20 minutes).
DEADLINE = 240.0

# Claude calls web_search from code (dynamic filtering). Left to guess the
# result's shape, its first cells failed and spent searches.
_SYSTEM = """\
web_search answers at most {searches} searches in this whole task, the ones \
you call from code included, so plan them before the first call.

Inside code, `await web_search({{"query": "..."}})` works at the top level of \
the cell (never asyncio.run) and returns a STRING of JSON, not a list: \
`items = json.loads(result)` gives one item per result with "title", "url", \
"page_age" and "content". A failed call gives an "error_code" instead.

An error such as max_uses_exceeded or too_many_requests is final here: the \
searches are used up and will not come back. Never sleep, wait or retry; \
write the rundown at once from what you have and name what you could not \
check."""


class SearchTimeout(RuntimeError):
    """The search reached its deadline with nothing worth keeping."""


def _blocks(message: Any) -> list[dict]:
    return [b.model_dump() if hasattr(b, "model_dump") else dict(b) for b in message.content]


async def research(prompt: str, model: str = "claude-sonnet-5", effort: str = "low",
                   max_searches: int = 6, timeout: float = 180.0, deadline: float | None = None) -> str:
    """
    Claude's research text followed by the list of cited sources. At the
    deadline it returns what was written and found so far, and raises
    SearchTimeout when that is nothing.
    """
    if not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": max_searches}]
    messages: list[dict] = [{"role": "user", "content": prompt}]
    written: list[dict] = []
    limit = DEADLINE if deadline is None else deadline
    stopped, stop_reason = False, None
    async with anthropic.AsyncAnthropic(max_retries=1, timeout=timeout) as client:
        live = None  # the stream being read, for what it holds at the deadline
        try:
            async with asyncio.timeout(limit):
                for _ in range(MAX_CONTINUATIONS + 1):
                    async with client.messages.stream(
                        model=model, max_tokens=MAX_TOKENS, messages=messages, tools=tools,
                        system=_SYSTEM.format(searches=max_searches),
                        thinking={"type": "adaptive"}, output_config={"effort": effort},
                    ) as live:
                        msg = await live.get_final_message()
                    live = None
                    stop_reason = msg.stop_reason
                    blocks = _blocks(msg)
                    written.extend(blocks)
                    if stop_reason != "pause_turn":
                        break
                    # A long search turn pauses; resending continues it.
                    if messages[-1]["role"] == "assistant":
                        messages[-1]["content"].extend(blocks)
                    else:
                        messages.append({"role": "assistant", "content": list(blocks)})
        except TimeoutError:
            stopped = True
            try:
                written.extend(_blocks(live.current_message_snapshot) if live is not None else [])
            except Exception:  # noqa: BLE001 - no message had started
                pass
            logger.warning(f"Claude search stopped at its {limit:.0f}s deadline")

    text = "".join(b.get("text", "") for b in written if b.get("type") == "text").strip()
    # Citations when the reply has them; with this tool version Claude often
    # filters results in code and cites nothing, so the pages it searched are
    # listed from the search results instead.
    cited: dict[str, str] = {}
    for b in written:
        for c in b.get("citations") or []:
            if c.get("url") and c["url"] not in cited:
                cited[c["url"]] = c.get("title") or ""
    searched: dict[str, str] = {}
    for b in written:
        if b.get("type") == "web_search_tool_result" and isinstance(b.get("content"), list):
            for item in b["content"]:
                url = item.get("url")
                if url and url not in searched and url not in cited:
                    searched[url] = " ".join(x for x in (item.get("title") or "", f"({item['page_age']})" if item.get("page_age") else "") if x)
    if stopped:
        if not (text or cited or searched):
            raise SearchTimeout(f"nothing found in {limit:.0f}s")
        text = (text + "\n\n(This search was stopped at its time limit, so the rundown above is "
                "missing or unfinished; the pages below are leads that nobody read for you.)").strip()
    if not text:
        raise RuntimeError(f"no text in the reply (stop reason {stop_reason})")
    if cited:
        text += "\n\nSources cited:\n" + "\n".join(f"- {t}: {u}" if t else f"- {u}" for u, t in cited.items())
    if searched:
        text += "\n\nPages found by the searches:\n" + "\n".join(f"- {t}: {u}" if t else f"- {u}" for u, t in list(searched.items())[:15])
    return text
