"""
The parser model failing (OpenAI account without credit, 2026-12-19, question
47044): the second parser is asked, and a binary answer is read with code when
both fail. No network and no model call.

    uv run python test_parser_fallback.py
"""
import asyncio
import os
from types import SimpleNamespace

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import anthropic_credit
import bot as B

OPENAI, CLAUDE = "openrouter/openai/gpt-4o-mini", "anthropic/claude-haiku-4-5"


def run(primary, broken, text):
    """(value or exception name, models asked) of _parse_binary with the `broken` models failing."""
    asked = []

    async def fake(text, output_type, model, num_validation_samples, **kwargs):
        asked.append(model.model)
        if model.model in broken:
            raise RuntimeError("credit_balance_exhausted")
        return SimpleNamespace(prediction_in_decimal=0.41)

    me = SimpleNamespace(get_llm=lambda *a: SimpleNamespace(model=primary), _structure_output_validation_samples=2)
    me._structure = lambda *a, **k: B.ForecasterBot._structure(me, *a, **k)
    saved, B.structure_output = B.structure_output, fake
    try:
        value = asyncio.run(B.ForecasterBot._parse_binary(me, text))
    except Exception as exc:  # noqa: BLE001
        value = type(exc).__name__
    finally:
        B.structure_output = saved
    return value, asked


LINE = "analysis\nProbability: 37%"
FB = B.PARSER_FALLBACK
assert anthropic_credit.latched() is None
assert run(OPENAI, (), LINE) == (0.41, [OPENAI])
assert run(OPENAI, (OPENAI,), LINE) == (0.41, [OPENAI, FB])
assert run(OPENAI, (OPENAI, FB), LINE) == (0.37, [OPENAI, FB])
assert run(OPENAI, (OPENAI, FB), "no line") == ("RuntimeError", [OPENAI, FB])
# Claude-only runs (Market Pulse) never reach the OpenRouter key.
assert run(CLAUDE, (CLAUDE,), LINE) == (0.37, [CLAUDE])
print("test_parser_fallback: OK")
