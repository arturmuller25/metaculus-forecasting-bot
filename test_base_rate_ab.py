"""
The binary prompt's base-rate lines (bot.BASE_RATE_OLD and BASE_RATE_COUNTED)
and the split that measures them (bot.binary_base_rate_arm). Offline: the
prompt is captured where _ask_models would send it to the models.
"""

import asyncio
import os
import sys
from types import SimpleNamespace

import bot


def arm_with(mode, post_id):
    old = os.environ.get("BINARY_BASE_RATE_AB")
    try:
        if mode is None:
            os.environ.pop("BINARY_BASE_RATE_AB", None)
        else:
            os.environ["BINARY_BASE_RATE_AB"] = mode
        return bot.binary_base_rate_arm(post_id)
    finally:
        if old is None:
            os.environ.pop("BINARY_BASE_RATE_AB", None)
        else:
            os.environ["BINARY_BASE_RATE_AB"] = old


def test_arms():
    # The default splits by parity: odd posts counted, even ones old.
    assert arm_with(None, 46001) == "counted" and arm_with(None, 46002) == "old"
    assert arm_with("1", 7) == "counted" and arm_with(" ", 7) == "counted"
    assert arm_with("0", 7) == "old" and arm_with("all", 8) == "counted" and arm_with("ALL", 8) == "counted"
    assert arm_with(None, None) == "old"


def prompt_for(post_id):
    captured = {}

    async def ask(question, prompt, parse, research):
        captured["prompt"] = prompt
        return [("m", 0.3, "Probability: 30%")]

    fake = SimpleNamespace(_ask_models=ask, _parse_binary=None)
    question = SimpleNamespace(question_text="Will X happen by 2027-01-01?", background_info="bg",
                               resolution_criteria="rc", fine_print="fp", id_of_post=post_id,
                               page_url="https://example.org/q")
    os.environ.pop("BINARY_BASE_RATE_AB", None)
    os.environ["PROMPT_V3_AB"] = "0"  # this A/B alone; the v3 lines have their own test
    try:
        asyncio.run(bot.ForecasterBot._run_forecast_on_binary(fake, question, "research"))
    finally:
        os.environ.pop("PROMPT_V3_AB", None)
    return captured["prompt"]


def test_prompt_carries_the_arm():
    counted, old = prompt_for(46001), prompt_for(46002)
    assert "{base_rate}" not in counted and "{base_rate}" not in old
    assert '"N of D"' in counted and "38%, and questions" in counted and "35%" not in counted
    assert "overconfident" not in counted and "overconfident" in old
    assert "only about 35% of" in old and '"N of D"' not in old
    # The lines sit at the prompt's own margin, and the rest is the same.
    assert "\nYou also remember that most things" in counted and "\nYou also remember that most things" in old
    assert counted.replace(bot.BASE_RATE_COUNTED, "X") == old.replace(bot.BASE_RATE_OLD, "X")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
