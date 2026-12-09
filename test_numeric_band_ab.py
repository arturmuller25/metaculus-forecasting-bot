"""
The numeric prompt's width lines (bot._NUMERIC_WIDTH_OLD and _NUMERIC_WIDTH_BAND)
and the split that measures them (bot.numeric_band_arm). Offline: the prompt is
captured at its first clean_indents call, then the forecast is stopped.
"""

import asyncio
import os
import sys
from types import SimpleNamespace

import bot


def arm_with(mode, post_id):
    old = os.environ.get("NUMERIC_BAND_AB")
    try:
        if mode is None:
            os.environ.pop("NUMERIC_BAND_AB", None)
        else:
            os.environ["NUMERIC_BAND_AB"] = mode
        return bot.numeric_band_arm(post_id)
    finally:
        if old is None:
            os.environ.pop("NUMERIC_BAND_AB", None)
        else:
            os.environ["NUMERIC_BAND_AB"] = old


def test_arms():
    # The default splits by parity: odd posts band, even ones old.
    assert arm_with(None, 46001) == "band" and arm_with(None, 46002) == "old"
    assert arm_with("1", 7) == "band" and arm_with(" ", 7) == "band"
    assert arm_with("0", 7) == "old" and arm_with("all", 8) == "band" and arm_with("ALL", 8) == "band"
    assert arm_with(None, None) == "old"


class _Stop(Exception):
    pass


def prompt_for(post_id):
    captured = {}
    real = bot.clean_indents

    def capture(text):
        captured["prompt"] = real(text)
        raise _Stop

    fake = SimpleNamespace(_bound_messages=lambda q: ("upper msg", "lower msg"))
    question = SimpleNamespace(question_text="How many X by 2027-01-01?", background_info="bg",
                               resolution_criteria="rc", fine_print="fp", id_of_post=post_id,
                               unit_of_measure="cases", page_url="https://example.org/q")
    os.environ.pop("NUMERIC_BAND_AB", None)
    bot.clean_indents = capture
    try:
        asyncio.run(bot.ForecasterBot._run_forecast_on_numeric(fake, question, "research"))
    except _Stop:
        pass
    finally:
        bot.clean_indents = real
    return captured["prompt"]


def test_prompt_carries_the_arm():
    band, old = prompt_for(46001), prompt_for(46002)
    assert "{width_lines}" not in band and "{width_lines}" not in old
    assert "(g) The spread history gives" in band and "(g)" not in old
    assert "humble" in old and "humble" not in band
    assert "wide 90/10" in band  # the fallback without a history
    # The lines sit at the prompt's own margin, the items before and the answer after are intact.
    assert "\n(g) The spread history gives" in band and "\nYou remind yourself" in old
    assert "\nSet your 10th to 90th percentile range" in band
    for p in (band, old):
        assert "\n(f) A brief description" in p and "\nThe last thing you write is your final answer as:" in p
        assert "\nPercentile 99: XX (highest number value)" in p
    # The old arm is the prompt as it was before the split, blank lines included,
    # with the floor paragraph (2026-12-09) added to both arms before the answer.
    floor = ("If the outcome is a running total that can only rise (a cumulative\ncount or sum to date) and you found "
             "its latest official figure,\nwrite that figure on its own line before your final answer, as\n"
             "\"Floor: XX\", in the same units as your percentiles.\n\nThe last thing you write")
    assert ("results in a high outcome.\n\nYou remind yourself that good forecasters are humble and set wide 90/10\n"
            "confidence intervals to account for unknown unknowns.\n\n" + floor) in old
    assert "results in a high outcome.\n(g) The spread" in band and "unknown unknowns.\n\n" + floor in band
    assert old.lstrip().startswith("You are a professional") and band.lstrip().startswith("You are a professional")
    head_band = band.split("(f) A brief description")[0]
    head_old = old.split("(f) A brief description")[0]
    assert head_band == head_old
    assert band.split("The last thing you write")[1] == old.split("The last thing you write")[1]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, f in tests:
        f()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
