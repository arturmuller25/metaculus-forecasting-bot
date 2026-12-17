"""
The v3 prompt lines (bot.prompt_v3_arm, bot.with_v3): the split by the post
id's second bit, which blocks each question type gets, and the old arm left
byte for byte as it was. Offline: each forecast method runs with a stand-in
bot whose _ask_models records the prompt and stops.

    uv run python test_prompt_v3_ab.py
"""

import asyncio
import os
import sys
from types import SimpleNamespace

import bot


class _Stop(Exception):
    pass


def arm_with(mode, post_id):
    old = os.environ.get("PROMPT_V3_AB")
    try:
        if mode is None:
            os.environ.pop("PROMPT_V3_AB", None)
        else:
            os.environ["PROMPT_V3_AB"] = mode
        return bot.prompt_v3_arm(post_id)
    finally:
        if old is None:
            os.environ.pop("PROMPT_V3_AB", None)
        else:
            os.environ["PROMPT_V3_AB"] = old


def prompt_for(kind, post_id, mode=None):
    captured = {}

    async def ask(question, prompt, parse, research=""):
        captured["prompt"] = prompt
        raise _Stop

    async def nothing(*args, **kwargs):
        return None

    fake = SimpleNamespace(_ask_models=ask, _bound_messages=lambda q: ("upper msg", "lower msg"),
                           _record_implied_vol=nothing, _parse_binary=None, _cdf_method="pchip", _cdf_widen=1.15)
    question = SimpleNamespace(question_text="How many X by 2027-01-01?", background_info="bg",
                               resolution_criteria="rc", fine_print="fp", id_of_post=post_id,
                               unit_of_measure="cases", page_url="https://example.org/q",
                               options=["A", "B"], lower_bound=0, upper_bound=100,
                               open_lower_bound=False, open_upper_bound=True)
    method = {"binary": bot.ForecasterBot._run_forecast_on_binary,
              "numeric": bot.ForecasterBot._run_forecast_on_numeric,
              "multiple_choice": bot.ForecasterBot._run_forecast_on_multiple_choice}[kind]
    saved = os.environ.get("PROMPT_V3_AB")
    if mode is None:
        os.environ.pop("PROMPT_V3_AB", None)
    else:
        os.environ["PROMPT_V3_AB"] = mode
    try:
        asyncio.run(method(fake, question, "research"))
    except _Stop:
        pass
    finally:
        if saved is None:
            os.environ.pop("PROMPT_V3_AB", None)
        else:
            os.environ["PROMPT_V3_AB"] = saved
    return captured["prompt"]


def test_arms():
    # The default: the second bit of the post id. 46002 and 46003 are v3, 46000 and 46001 old.
    assert [arm_with(None, p) for p in (46000, 46001, 46002, 46003)] == ["old", "old", "v3", "v3"]
    assert arm_with("all", 46000) == "v3" and arm_with("0", 46003) == "old" and arm_with(None, None) == "old"
    # Independent of the parity the other two A/Bs split on: each parity holds both v3 arms.
    for parity in (0, 1):
        arms = {arm_with(None, p) for p in range(46000, 46040) if p % 2 == parity}
        assert arms == {"old", "v3"}


BLOCKS = {"binary": ("Deadline check.", "Primary records settle"),
          "numeric": ("Build the number from its parts", "Primary records settle"),
          "multiple_choice": ("If the options are counts or dates", "Primary records settle")}
ABSENT = {"binary": ("Build the number from its parts", "If the options are counts or dates"),
          "numeric": ("Deadline check.", "If the options are counts or dates"),
          "multiple_choice": ("Deadline check.", "Build the number from its parts")}


def test_blocks_by_type():
    for kind in BLOCKS:
        v3, old = prompt_for(kind, 46002), prompt_for(kind, 46000)
        for text in BLOCKS[kind]:
            assert text in v3, (kind, text)
            assert text not in old, (kind, text)
        for text in ABSENT[kind]:
            assert text not in v3, (kind, text)
        # The blocks sit just before the resolution-mechanics lines (common to
        # both arms, bot.with_resolution_check), then the final-answer line.
        tail = v3.split("The last thing you write")[0].rstrip()
        assert tail.endswith(bot._RESOLUTION_CHECK), kind
        assert tail[: -len(bot._RESOLUTION_CHECK)].rstrip().endswith("and say which."), kind
        assert "start from the betting market" in v3 and "betting market" not in old, kind


def test_old_arm_unchanged():
    # The old arm equals the prompt with PROMPT_V3_AB=0, for posts of the same parity.
    for kind in BLOCKS:
        for post in (46000, 46001):
            assert prompt_for(kind, post) == prompt_for(kind, post, mode="0"), (kind, post)
        # And on the v3 arm, removing the blocks gives back the old prompt.
        v3, plain = prompt_for(kind, 46002), prompt_for(kind, 46002, mode="0")
        inserted = "\n\n" + "\n\n".join(
            {"binary": (bot._V3_DEADLINE, bot._V3_RECORDS), "numeric": (bot._V3_PARTS, bot._V3_RECORDS),
             "multiple_choice": (bot._V3_COUNTS, bot._V3_RECORDS)}[kind])
        assert v3.replace(inserted, "", 1) == plain, kind


def test_no_dashes():
    for text in (bot._V3_RECORDS, bot._V3_DEADLINE, bot._V3_PARTS, bot._V3_COUNTS):
        assert chr(0x2013) not in text and chr(0x2014) not in text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed} tests passed" if not failed else f"{failed} tests FAILED")
    sys.exit(1 if failed else 0)
