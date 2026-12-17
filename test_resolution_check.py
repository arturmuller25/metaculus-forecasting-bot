"""
The resolution-mechanics lines (bot.with_resolution_check): put just before
the final-answer line on every prompt, once, on both arms of the prompt A/Bs,
and off with RESOLUTION_CHECK=0.

    uv run python test_resolution_check.py
"""
import os

import bot

PROMPT = "Question text.\n\nSome instructions.\n\nThe last thing you write is your final answer as: \"Probability: ZZ%\", 0-100"


def with_env(value, fn):
    old = os.environ.get("RESOLUTION_CHECK")
    try:
        if value is None:
            os.environ.pop("RESOLUTION_CHECK", None)
        else:
            os.environ["RESOLUTION_CHECK"] = value
        return fn()
    finally:
        if old is None:
            os.environ.pop("RESOLUTION_CHECK", None)
        else:
            os.environ["RESOLUTION_CHECK"] = old


def main() -> None:
    on = with_env(None, lambda: bot.with_resolution_check(PROMPT))
    assert bot._RESOLUTION_CHECK in on, "on by default"
    assert on.count(bot._RESOLUTION_CHECK) == 1
    assert on.index(bot._RESOLUTION_CHECK) < on.index(bot._FINAL_ANSWER), "before the final-answer line"
    assert on.rstrip().endswith('0-100'), "the final-answer line stays last"
    assert on.replace("\n\n" + bot._RESOLUTION_CHECK, "") == PROMPT, "nothing else changes"

    off = with_env("0", lambda: bot.with_resolution_check(PROMPT))
    assert off == PROMPT, "RESOLUTION_CHECK=0 leaves the prompt alone"

    no_final = "A prompt without the final-answer line."
    assert with_env(None, lambda: bot.with_resolution_check(no_final)) == no_final

    # Both v3 arms get it, after the v3 blocks.
    for post_id in (2, 4):  # second bit set: v3; not set: old
        p = bot.with_v3(PROMPT, post_id, bot._V3_DEADLINE, bot._V3_RECORDS)
        p = with_env(None, lambda: bot.with_resolution_check(p))
        assert p.count(bot._RESOLUTION_CHECK) == 1
        if bot.prompt_v3_arm(post_id) == "v3":
            assert p.index(bot._V3_RECORDS) < p.index(bot._RESOLUTION_CHECK)

    for ch in ("\u2014", "\u2013"):
        assert ch not in bot._RESOLUTION_CHECK
    print("test_resolution_check: all passed")


if __name__ == "__main__":
    main()
